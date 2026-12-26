"""How cards show withheld analysis, against the approved v0.5.1 examples and across real exports."""

import html
import json
import re
from pathlib import Path
from typing import Any

import pytest
from nominal_cards_test import ALL_ON, BASE, BY_FIELD, generate, notes, write_deck
from verb_parsing_test import claims, cli

from latinitas_cards.cards import TEMPLATE_REGISTRY
from latinitas_cards.html_text import generated_html_to_text
from latinitas_cards.nominal_cards import NOMINAL_REGISTRY
from latinitas_cards.profile import DeckProfile

CONTRACT = Path(__file__).resolve().parents[2] / "docs/examples/v0.5.1-contracts"
CASES: list[dict[str, Any]] = json.loads((CONTRACT / "presentation-cases.json").read_text())["withheld_analysis"]
MODES = ("placeholders", "neutral", "hide")
APPROVE = ("--approve-scope", "--approve-fresh-nominal-import")
FORMS_FIELDS = ("Principal Parts", "Dictionary Form")
REGISTRIES = {"verbs.csv": TEMPLATE_REGISTRY, "verbs.nominal.csv": NOMINAL_REGISTRY}
ROLE_LABELS = {
    "present_infinitive": "Infinitiv",
    "present_1s": "Präsens, 1. Person Singular",
    "perfect_1s": "Perfekt, 1. Person Singular",
    "perfect_passive_participle": "Partizip Perfekt Passiv (PPP)",
}


def save(saved: Path, mode: str, language: str = "de") -> None:
    parts = {**BASE["principal_parts"], **ALL_ON}
    presentation = {"version": 1, "withheld_analysis": mode}
    changes = {"language_tag": language, "nominal": BY_FIELD, "presentation": presentation}
    DeckProfile.from_mapping({**BASE, "principal_parts": parts, **changes}).save(saved)


def decide(source: Path, saved: Path, *decisions: tuple[str, str, str, str | None]) -> None:
    """Record decisions named by form and kind; a value makes it an authored correction."""
    listed = {(claim["form"], claim["kind"]): claim["fingerprint"] for claim in claims(source, saved)}
    evidence = [{"source": "Grammar", "version": "1", "reference": "section 1", "text": "Checked"}]
    batch = source.with_name("batch.json")
    batch.write_text(
        json.dumps(
            [
                {"fingerprint": listed[form, kind], "status": status, "reviewer": "R", "reason": "x"}
                | ({} if value is None else {"value": value, "evidence": evidence})
                for form, kind, status, value in decisions
            ]
        )
    )
    cli("claims", "record", source, "--profile", saved, "--batch", batch)


def visible(field: str) -> list[str]:
    return generated_html_to_text(re.sub(r"<span hidden.*?</span>", "", field)).split("\n")


def review_data(field: str) -> dict[str, Any]:
    match = re.search(r'<span hidden class="principal-part-review">(.*?)</span>', field)
    assert match is not None
    data: dict[str, Any] = json.loads(html.unescape(match[1]))
    return data


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_contract_cases_match_in_every_mode(tmp_path: Path, case: dict[str, Any]) -> None:
    fourth = case["roles"][3]["form"] or "-"
    source, saved = write_deck(tmp_path, [(f"dare, dō, dedī, {fourth}", "Verb")])
    save(saved, "placeholders")
    generate(source, saved, "--approve-scope")
    split = [(role["form"], "segmentation", "accepted", "d | ō") for role in case["roles"] if role["segmentation"]]
    if split:
        decide(source, saved, *split)
    for mode in MODES:
        save(saved, mode)
        reported = f"Withheld analysis on answers: {mode}; source: saved profile\n" in generate(source, saved)
        assert reported is (mode != "placeholders")
        (row,) = notes(tmp_path / "verbs.csv").values()
        answer, *panel = generated_html_to_text(row["CompletionPresentAnswer"]).split("\n")
        assert answer == "dō"
        assert [x for x in panel if x and x not in ("Lemma: dare", "Stammformen vergleichen")] == case["panel"][mode]
        field = row["Principal Parts"]
        shown = {line.partition(":")[0] for line in visible(field)}
        assert shown == {ROLE_LABELS[role] for role in case["principal_parts_field"][mode]}
        stored = review_data(field)["roles"]
        for role, expected in zip(stored, case["roles"], strict=True):
            kept = mode == "placeholders" or expected["status"] == "absent"
            wanted = expected | {"reason": expected["reason"] if kept else ""}
            assert {key: role[key] for key in expected} == wanted


ROWS = [
    ("dare, dō, dedī, datum", "Verb"),
    ("amāre, amō, amāvī, -", "Verb"),
    ("pars, partis f. (Gen. Pl. partium)", "Substantiv"),
    ("urbs, urbis f. (Gen. Pl. urbium)", "Substantiv"),
    ("īnsula, īnsulae f.", "Substantiv"),
    ("castra, castrōrum n. (Pl.)", "Substantiv"),
    ("locus, loca m.", "Substantiv"),
    ("mōs, mōrēs m.", "Substantiv"),
    ("ācer, ācris, ācre", "Adjektiv"),
    ("fēlīx, fēlīcis", "Adjektiv"),
]
REJECTED = ("partis", "urbium", "īnsula", "n.", "loca", "mōs", "ācris")
WITHOUT_BLOCKED = {
    "pars": "pars f. (Gen. Pl. partium)",
    "urbs": "urbs, urbis f.",
    "īnsula": "īnsulae f.",
    "castra": "castra, castrōrum (Pl.)",
    "locus": "locus m.",
    "mōs": "mōrēs m.",
    "ācer": "ācer, ācre",
    "fēlīx": "fēlīx, fēlīcis",
}
WITHHELD_TEXT = re.compile(
    "zurückgehalten|withheld|gesonderte Prüfung|separate review|Prüfung erforderlich|review req", re.I
)
NEUTRAL_LINE = {
    "de": "Analyse zurückgehalten; einzelne Belege prüfen.",
    "en": "Analysis withheld; check the individual evidence.",
}


@pytest.mark.parametrize("language", ["de", "en"])
def test_the_mode_changes_only_what_answers_and_forms_say(tmp_path: Path, language: str) -> None:
    source, saved = write_deck(tmp_path, ROWS)
    save(saved, "placeholders", language)
    generate(source, saved, *APPROVE)
    rejections = [(form, "label", "withheld", None) for form in REJECTED]
    decide(source, saved, ("dō", "segmentation", "accepted", "d | ō"), *rejections)
    cards_state = [Path(f"{source}{suffix}") for suffix in (".latinitas-cards.json", ".latinitas-nominal-cards.json")]
    claims_file = Path(f"{source}.claims.json")
    # A rejected role of an exported note withholds the note, so this deck is exported afresh.
    for state in cards_state:
        state.unlink()
    generate(source, saved, "--approve-fresh-import", "--approve-fresh-nominal-import")

    exports: dict[str, dict[str, dict[str, dict[str, str]]]] = {}
    unchanged = {}
    for mode in MODES:
        save(saved, mode, language)
        generate(source, saved)
        exports[mode] = {name: notes(tmp_path / name) for name in REGISTRIES}
        checkpoints = [json.loads(state.read_text()) for state in cards_state]
        for checkpoint in checkpoints:
            del checkpoint["export_fingerprint"]
        unchanged[mode] = (claims_file.read_bytes(), checkpoints)
        for name in REGISTRIES:
            inspect = ("claims", "inspect", source, "--profile", saved, "--artifact", tmp_path / name)
            cli(*inspect, "--check", exit_code=0)
    assert unchanged["placeholders"] == unchanged["neutral"] == unchanged["hide"]

    for name, registry in REGISTRIES.items():
        default = exports["placeholders"][name]
        assert len(default) == (2 if name == "verbs.csv" else 8)
        if name == "verbs.nominal.csv":
            marked = {lemma for lemma, row in default.items() if "(Pl.)" in " ".join(visible(row["Dictionary Form"]))}
            assert marked == {"castra"}
        for mode in ("neutral", "hide"):
            assert exports[mode][name].keys() == default.keys()
            for lemma, row in exports[mode][name].items():
                before = default[lemma]
                forms_field = next(field for field in FORMS_FIELDS if field in row)
                answers = [slot.answer_field for slot in registry if row[slot.enabled_field]]
                changed = {field for field in row if row[field] != before[field]}
                assert changed == {forms_field, "Profile", *answers}, lemma
                # Only the reason texts leave the stored data.
                kept, stored = review_data(before[forms_field]), review_data(row[forms_field])
                for role in kept["roles"]:
                    role["reason"] = role["reason"] if role["status"] == "absent" else ""
                assert stored == kept
                forms = " ".join(visible(row[forms_field]))
                assert not WITHHELD_TEXT.search(forms)
                if name == "verbs.nominal.csv":
                    assert forms == WITHOUT_BLOCKED[lemma]
                blocked = [role["form"] for role in kept["roles"] if role["status"] == "withheld"]
                for field in answers:
                    lines = generated_html_to_text(row[field]).split("\n")
                    notices = [line for line in lines if WITHHELD_TEXT.search(line)]
                    assert notices == ([NEUTRAL_LINE[language]] if mode == "neutral" else [])
                    # Besides the lemma, no line shows a blocked form.
                    shown = [word for line in lines if not line.startswith("Lemma:") for word in re.split("[: ]", line)]
                    assert not set(blocked) & set(shown), (field, blocked)

    dare = exports["hide"]["verbs.csv"]["dare"]
    assert "d | ō" in generated_html_to_text(dare["CompletionPresentAnswer"])
    marker = {"de": "— (sprachliche Prüfung erforderlich)", "en": "— (linguistic review required)"}[language]
    assert marker in dare["CompletionPresentPrompt"] and "datum" not in dare["CompletionPresentPrompt"]


def test_an_unresolved_form_without_a_card_is_left_out_too(tmp_path: Path) -> None:
    # The comparison has no row for a role outside the four principal parts, so only the form says that it is open.
    roles = ["present_infinitive", "present_1s", "perfect_1s", "future_participle"]
    parts = {**BASE["principal_parts"], "roles": roles, "pipe_alternatives": True}
    source, saved = write_deck(tmp_path, [("esse, sum, fuī, futūrus|futurus", "Verb")])
    for mode, marked in (("placeholders", 1), ("neutral", 0), ("hide", 0)):
        presentation = {"version": 1, "withheld_analysis": mode}
        DeckProfile.from_mapping({**BASE, "principal_parts": parts, "presentation": presentation}).save(saved)
        generate(source, saved, "--approve-scope")
        (row,) = notes(tmp_path / "verbs.csv").values()
        shown = visible(row["Principal Parts"])
        assert len([line for line in shown if "futūrus" in line and "Quellbeleg ungeklärt" in line]) == marked
        assert len(shown) == 3 + marked


@pytest.mark.parametrize(
    ("fourth", "accepted", "dropped"),
    [
        ("datum", {"dō": "segmentation", "dare": "segmentation", "dedī": "segmentation"}, "the blocked row"),
        ("-", {"dō": "segmentation", "dedī": "segmentation"}, "the reason after an open form"),
        ("-", {"dō": "segmentation", "dare": "explanation", "dedī": "explanation"}, "the line for other stems"),
    ],
    ids=lambda value: value.replace(" ", "-") if isinstance(value, str) else "",
)
def test_neutral_says_so_whichever_single_text_it_drops(
    tmp_path: Path, fourth: str, accepted: dict[str, str], dropped: str
) -> None:
    source, saved = write_deck(tmp_path, [(f"dare, dō, dedī, {fourth}", "Verb")])
    save(saved, "neutral")
    generate(source, saved, "--approve-scope")
    decide(source, saved, *((form, kind, "accepted", "d | ō") for form, kind in accepted.items()))
    generate(source, saved)
    (row,) = notes(tmp_path / "verbs.csv").values()
    lines = generated_html_to_text(row["CompletionPresentAnswer"]).split("\n")
    assert [line for line in lines if WITHHELD_TEXT.search(line)] == [NEUTRAL_LINE["de"]], dropped
