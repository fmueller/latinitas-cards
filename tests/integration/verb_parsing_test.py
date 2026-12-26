"""Confirmed verb parsing against the approved v0.5.1 examples, from the parser to exported cards.

The eight required rows are reconstructed, not the learner's originals, which are unavailable.
"""

import csv
import html
import json
import re
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from latinitas_cards.cli import app
from latinitas_cards.generation import LearningObjectGenerationResult, generate_learning_object_notes
from latinitas_cards.html_text import generated_html_to_text
from latinitas_cards.parsing_setup import detect_parsing
from latinitas_cards.preview_export import CHECKPOINT_SUFFIX
from latinitas_cards.principal_parts import (
    PrincipalPartParseFailure,
    PrincipalPartParseSuccess,
    parse_principal_part_value,
)
from latinitas_cards.profile import DeckProfile
from latinitas_cards.sources import read_source_records

CONTRACT = Path(__file__).resolve().parents[2] / "docs/examples/v0.5.1-contracts"
BASE: dict[str, Any] = json.loads((CONTRACT / "profile-settings.json").read_text())["base"]
CASES: dict[str, Any] = json.loads((CONTRACT / "parsing-cases.json").read_text())
KEPT: list[dict[str, Any]] = json.loads((CONTRACT / "presentation-cases.json").read_text())["kept_parentheses"]
ALL_ON = {"usage_notes": "usage-notes/1", "compound_pipes": True, "deponent_layouts": True}
SLOT_ROLES = {
    "Infinitive": "present_infinitive",
    "Present": "present_1s",
    "Perfect": "perfect_1s",
    "PPP": "perfect_passive_participle",
}
FIELDS = ("ID", "Latein", "Konstruktion_Hinweise", "Deutsch")


def profile(settings: dict[str, Any] = ALL_ON, **changes: Any) -> DeckProfile:
    return DeckProfile.from_mapping({**BASE, "principal_parts": {**BASE["principal_parts"], **settings}, **changes})


def parse(lexical: str, parts: str, settings: dict[str, Any] = ALL_ON) -> Any:
    return parse_principal_part_value(parts, profile(settings).principal_parts, lexical_entry=lexical)


def generate(tmp_path: Path, lexical: str, parts: str, deck: DeckProfile) -> LearningObjectGenerationResult:
    source = tmp_path / "source.csv"
    with source.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows([FIELDS, ("n1", lexical, parts, "Bedeutung")])
    return generate_learning_object_notes(read_source_records(source, source_id_field="ID"), deck, source_scope="test")


def names(cases: list[dict[str, Any]]) -> pytest.MarkDecorator:
    return pytest.mark.parametrize("case", cases, ids=lambda case: case["name"])


@names([case for group in ("required", "inline", "deponents", "controls") for case in CASES[group]])
def test_contract_rows_parse_exactly(case: dict[str, Any]) -> None:
    result = parse(case["lexical"], case["principal_parts"])
    assert isinstance(result, PrincipalPartParseSuccess), result
    value, expected = result.value, case["expect"]
    assert (value.lexical_entry, value.lexical_entry_comparison) == (expected["lemma"], expected["comparison"])
    assert value.verb_class == expected["verb_class"]
    assert [(p.role, list(p.forms), list(p.alternatives)) for p in value.parts] == [
        (p["role"], p["forms"], p.get("alternatives", [])) for p in expected["parts"]
    ]
    assert not any(part.unresolved for part in value.parts)
    evidence = value.evidence
    assert evidence is not None and evidence.raw == case["principal_parts"]
    separated = [rule.partition(":")[2] for rule in evidence.rules if rule.startswith("usage-notes/1:")]
    assert [
        {"position": hint.position, "rule": rule, "text": hint.text}
        for hint, rule in zip(evidence.hints, separated, strict=True)
    ] == expected["fragments"]


@names(CASES["refused"])
def test_contract_refusals_name_the_fragment(case: dict[str, Any], tmp_path: Path) -> None:
    expected = case["expect"]
    failure = parse(case["lexical"], case["principal_parts"])
    assert isinstance(failure, PrincipalPartParseFailure)
    assert (failure.code, failure.fragment, failure.field) == (
        expected["parser_code"],
        expected["fragment"],
        expected["field"],
    )
    result = generate(tmp_path, case["lexical"], case["principal_parts"], profile())
    assert not result.notes
    assert [(skip.code, skip.fragment) for skip in result.skips] == [(expected["note_code"], expected["fragment"])]


@names(KEPT)
def test_kept_parentheses_stay_on_the_back(case: dict[str, Any], tmp_path: Path) -> None:
    parsed = parse(case["lexical"], case["principal_parts"]).value
    assert [[p.role, list(p.forms), list(p.alternatives), list(p.notes)] for p in parsed.parts] == [
        [p["role"], p["forms"], p["alternatives"], p["notes"]] for p in case["parts"]
    ]
    source, saved = write_deck(tmp_path, [(case["lexical"], case["principal_parts"])], ALL_ON)
    cards(source, saved, "--approve-scope")
    record(source, saved, {case["parts"][3]["forms"][0]: "accepted"})
    (deck,) = cards(source, saved).values()
    kept = [note for part in case["parts"] for note in (*part["alternatives"], *part["notes"])]
    fronts = {}
    for slot, (prompt, answer) in deck.items():
        recipe, name = re.fullmatch("(Completion|Recognition)(.+)", slot).groups()  # type: ignore[union-attr]
        fronts[f"{recipe.lower()}:{SLOT_ROLES[name]}"] = [line for line in prompt.split("\n") if line != "Bedeutung"]
        assert case["back"][0] in answer and all(f"({text})" in answer for text in kept)
    assert fronts == case["fronts"]
    note = generate(tmp_path, case["lexical"], case["principal_parts"], profile()).notes[0]
    visible = generated_html_to_text(re.sub(r"<span hidden.*?</span>", "", note.content.principal_parts))
    shown = [f"Lemma: {html.unescape(note.content.lemma)}", *visible.split("\n")]
    assert [line.partition(" (sprachliche")[0] for line in shown] == case["back"]


def write_deck(folder: Path, rows: list[tuple[str, str]], settings: dict[str, Any]) -> tuple[Path, Path]:
    source, saved = folder / "source.csv", folder / "profile.json"
    with source.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows([FIELDS, *((f"n{i}", *row, "Bedeutung") for i, row in enumerate(rows))])
    profile(settings).save(saved)
    return source, saved


def cli(*arguments: object, exit_code: int = 0) -> str:
    result = CliRunner().invoke(app, [str(argument) for argument in arguments])
    assert result.exit_code == exit_code, result.output
    return result.output


def cards(source: Path, saved: Path, *options: str) -> dict[str, dict[str, tuple[str, str]]]:
    """Prompt and answer of every exported card, by lemma and template."""
    output = source.with_name("cards.csv")
    cli("generate", "--input", source, "--profile", saved, "--output", output, *options)
    lines = output.read_text(encoding="utf-8").splitlines()
    columns = next(line for line in lines if line.startswith("#columns:")).partition(":")[2].split(",")
    exported: dict[str, dict[str, tuple[str, str]]] = {}
    for row in csv.DictReader((line for line in lines if not line.startswith("#")), columns):
        slots = [name.removesuffix("Enabled") for name, value in row.items() if name.endswith("Enabled") and value]
        shown = {
            slot: (generated_html_to_text(row[f"{slot}Prompt"]), generated_html_to_text(row[f"{slot}Answer"]))
            for slot in slots
        }
        exported[html.unescape(row["Lemma"])] = shown
    return exported


def claims(source: Path, saved: Path) -> list[dict[str, Any]]:
    listed: list[dict[str, Any]] = json.loads(cli("claims", "list", source, "--profile", saved, "--json"))["claims"]
    return listed


def label(source: Path, saved: Path, form: str) -> dict[str, Any]:
    (found,) = [item for item in claims(source, saved) if item["kind"] == "label" and item["form"] == form]
    return found


def record(source: Path, saved: Path, decisions: dict[str, str], exit_code: int = 0) -> str:
    batch = source.with_name("batch.json")
    batch.write_text(
        json.dumps(
            [
                {
                    "fingerprint": label(source, saved, form)["fingerprint"],
                    "status": status,
                    "reviewer": "R",
                    "reason": "x",
                }
                for form, status in decisions.items()
            ]
        )
    )
    return cli("claims", "record", source, "--profile", saved, "--batch", batch, "--json", exit_code=exit_code)


def reconfigure(source: Path, saved: Path, *options: str, exit_code: int = 0) -> str:
    arguments = ("--reconfigure", "--non-interactive", "--confirm", *options)
    return cli("setup", "--input", source, "--profile", saved, *arguments, exit_code=exit_code)


SETTINGS_ON = ("--usage-notes", "--compound-pipes", "--deponent-layouts")
SETTINGS_OFF = ("--no-usage-notes", "--no-compound-pipes", "--no-deponent-layouts")


def test_every_required_row_makes_its_cards_after_setup_and_review(tmp_path: Path) -> None:
    rows = [case for group in ("required", "deponents") for case in CASES[group]]
    source, saved = write_deck(tmp_path, [(case["lexical"], case["principal_parts"]) for case in rows], {})
    before = source.read_bytes()
    reconfigure(source, saved, *SETTINGS_ON)
    assert DeckProfile.from_json(saved.read_text()) == profile()

    unreviewed = cards(source, saved, "--approve-scope")
    # Parsing attests nothing: no participle and no deponent has a card yet.
    assert set(unreviewed) == {case["expect"]["lemma"] for case in CASES["required"]}
    assert all(len(shown) == 6 and "CompletionPPP" not in shown for shown in unreviewed.values())

    deponents = {", ".join(form for form in displayed(case)): case for case in CASES["deponents"]}
    participles = {case["expect"]["parts"][3]["forms"][0] for case in CASES["required"] if displayed(case)[3:]}
    record(source, saved, dict.fromkeys([*participles, *deponents], "accepted"))
    reviewed = cards(source, saved)
    for case in rows:
        roles = len(displayed(case))
        assert len(reviewed[case["expect"]["lemma"]]) == 2 * roles, case["name"]
    assert reviewed["dīcere"]["RecognitionPPP"][0].startswith("dictum\ndīcere")
    assert reviewed["iubēre"]["CompletionInfinitive"][1].startswith("iubēre\n")
    assert reviewed["ab|sūmere"]["CompletionPresent"][1].startswith("ab|sūmō\n")
    assert reviewed["placēre"]["CompletionPerfect"][1].startswith("placuī / placitus sum\n")
    # Separated text is on neither side.
    assert not re.search(r"Dat\.|AcI|Abl\.|est - sunt", json.dumps(reviewed, ensure_ascii=False))
    assert not any(line.endswith(": -") for deck in reviewed.values() for card in deck.values() for line in card)
    assert source.read_bytes() == before


def displayed(case: dict[str, Any]) -> list[str]:
    return [" / ".join(part["forms"]) for part in case["expect"]["parts"] if part["forms"]]


@pytest.mark.parametrize(
    "entry,proposed,infinitive,present",
    [
        ("loquī, loquor, locūtus sum", "deponent", "(Deponens)", "(Deponens, passive Form)"),
        ("audēre, audeō, ausus sum", "semi_deponent", "(Semideponens)", "(Semideponens)"),
    ],
)
def test_an_accepted_class_labels_the_roles_on_both_sides(
    tmp_path: Path, entry: str, proposed: str, infinitive: str, present: str
) -> None:
    source, saved = write_deck(tmp_path, [(entry.split(",")[0], entry)], ALL_ON)
    assert cards(source, saved, "--approve-scope") == {}
    claim = label(source, saved, entry)
    assert (claim["feature"], claim["value"]) == ("verb_class", proposed)
    assert f"proposed: {proposed}" in cli("preview", "--input", source, "--profile", saved)
    record(source, saved, {entry: "withheld"})
    assert cards(source, saved) == {}

    evidence = tmp_path / "evidence.json"
    evidence.write_text(json.dumps([{"source": "a", "reference": "b", "version": "1", "text": "c"}]))
    decision = ("--status", "accepted", "--reviewer", "R", "--reason", "x", "--evidence", evidence)
    accept = ("claims", "record", source, "--profile", saved, "--fingerprint", claim["fingerprint"], *decision)
    assert "verb class must be one of" in cli(*accept, "--value", "active", exit_code=1)
    cli(*accept, "--value", proposed)
    (deck,) = cards(source, saved).values()
    assert set(deck) == {f"{recipe}{role}" for recipe in ("Completion", "Recognition") for role in ROLE_NAMES}
    front = deck["CompletionPerfect"][0].split("\n")
    forms = entry.split(", ")
    assert front[:3] == [
        f"Infinitiv {infinitive}: {forms[0]}",
        f"Präsens, 1. Person Singular {present}: {forms[1]}",
        "Perfekt, 1. Person Singular (zusammengesetzt mit sum): ____",
    ]
    # The answers of this profile use Latin terms.
    latin = "deponens" if proposed == "deponent" else "semideponens"
    assert deck["RecognitionPresent"][1].startswith(f"Praesens, persona prima singularis ({latin})\n")
    assert "Perfectum, persona prima singularis (cum sum): " + forms[2] in deck["RecognitionPresent"][1]


ROLE_NAMES = ("Infinitive", "Present", "Perfect")


def test_turning_settings_on_and_off_keeps_every_rejection(tmp_path: Path) -> None:
    rows = [
        ("dīcere", "dīcere, dīcō, dīxī, dictum<br>+ Dat."),
        ("iubēre", "iubēre + AcI, iubeō, iussī, iussum"),
        ("sūmere", "sūmere, sūmō, sūmpsī, ab|sūmptum"),
        ("esse", "esse, sum, fuī, -"),
    ]
    source, saved = write_deck(tmp_path, rows, {})
    cards(source, saved, "--approve-scope")
    stored = {
        "dīcere": "accepted",
        "dīcō": "withheld",
        "iubēre + AcI": "withheld",
        "iussum": "accepted",
        "ab|sūmptum": "withheld",
        "-": "withheld",
    }
    record(source, saved, stored)
    decisions = source.with_name("source.csv.claims.json")
    before = decisions.read_bytes()

    reconfigure(source, saved, *SETTINGS_ON)
    states = {form: label(source, saved, form)["review_status"] for form in ("dīcere", "dīcō", "iubēre", "iussum")}
    earlier = "rejected_before_separation"
    assert states == {"dīcere": "accepted", "dīcō": "withheld", "iubēre": earlier, "iussum": "accepted"}
    assert label(source, saved, "iubēre")["reason"] == "x"
    sheet = source.with_name("sheet.csv")
    cli("claims", "export-review", source, "--profile", saved, "--out", sheet)
    assert sheet.read_text(encoding="utf-8").count(f",{earlier},") == 2
    preview = cli("preview", "--input", source, "--profile", saved)
    assert "Rejected before separation: 2" in preview and "Stale" not in preview
    source.with_name(f"source.csv{CHECKPOINT_SUFFIX}").unlink()
    exported = cards(source, saved, "--approve-fresh-import")
    assert not {"CompletionInfinitive", "RecognitionInfinitive"} & set(exported["iubēre"])
    assert "CompletionPresent" not in exported["dīcere"] and "CompletionInfinitive" in exported["dīcere"]
    assert decisions.read_bytes() == before

    # A decision on the new form replaces the effect, not the entry.
    record(source, saved, {"iubēre": "accepted", "ab|sūmptum": "accepted"})
    exported = cards(source, saved)
    assert "CompletionInfinitive" in exported["iubēre"] and "RecognitionPPP" in exported["sūmere"]
    reconfigure(source, saved, *SETTINGS_OFF)
    assert label(source, saved, "iubēre + AcI")["review_status"] == "withheld"
    assert label(source, saved, "ab|sūmptum")["review_status"] == "withheld"


def test_setup_warns_before_a_rejection_of_a_separated_form_stops_counting(tmp_path: Path) -> None:
    source, saved = write_deck(
        tmp_path, [("iubēre", "iubēre + AcI, iubeō, iussī, iussum")], {"usage_notes": "usage-notes/1"}
    )
    cards(source, saved, "--approve-scope")
    # The lost rejection is not the first entry of the file.
    record(source, saved, {"iubeō": "withheld", "iubēre": "withheld"})
    output = reconfigure(source, saved, "--no-usage-notes")
    assert "Warning: 1 recorded rejection(s) stop counting with these settings and may no longer withhold" in output
    (stale,) = json.loads(cli("claims", "archive-stale", source, "--profile", saved, "--json"))["entries"]
    assert f"iubēre (present_infinitive, label) (entry {stale['entry_sha256']})" in output and "iubeō (" not in output
    assert "Stale rejections: 1" in cli("preview", "--input", source, "--profile", saved)
    assert "Warning" not in reconfigure(source, saved, "--usage-notes")
    assert label(source, saved, "iubēre")["review_status"] == "withheld"


@pytest.mark.parametrize("settings", [{}, {"usage_notes": "usage-notes/1"}], ids=["unchanged", "usage-notes"])
def test_a_lone_dash_is_never_a_form(tmp_path: Path, settings: dict[str, Any]) -> None:
    """A participle ``-`` that v0.5.0 let a reviewer accept, with a profile without and one with the new parsing."""
    source, saved = write_deck(tmp_path, [("esse", "esse, sum, fuī, -")], {})
    cards(source, saved, "--approve-scope")
    fingerprint = label(source, saved, "-")["fingerprint"]
    assert "never a form" in record(source, saved, {"-": "accepted"}, exit_code=1)
    decisions = source.with_name("source.csv.claims.json")
    decision = {"claim_fingerprint": fingerprint, "status": "accepted", "reviewer": "R", "reason": "x"}
    decisions.write_text(
        json.dumps({"version": 1, "decisions": [{"base_fingerprint": fingerprint, "decision": decision}]})
    )
    profile(settings).save(saved)

    preview = cli("preview", "--input", source, "--profile", saved)
    if settings:
        assert "explicitly omits" in preview and "linguistic_review_required" not in preview
    else:
        assert "linguistic_review_required" in preview
    assert 'Stored acceptance of "-" ignored' in preview and "Stale" not in preview
    record(source, saved, {"sum": "accepted"})  # It does not block other decisions either.
    (deck,) = cards(source, saved).values()
    assert len(deck) == 6 and not any("PPP" in slot for slot in deck)
    lines = [line for card in deck.values() for side in card for line in side.split("\n")]
    assert not any(line == "-" or line.endswith(": -") for line in lines)


def test_setup_lists_newly_skipped_notes_before_it_saves(tmp_path: Path) -> None:
    rows = [("legere", "legere, legō, lēgī, lēctum (selten)"), ("amāre", "amāre, amō, amāvī, amātum")]
    source, saved = write_deck(tmp_path, rows, {})
    before = saved.read_bytes()
    arguments = ("--input", source, "--profile", saved, "--reconfigure", "--non-interactive", "--usage-notes")
    unsaved = cli("setup", *arguments)
    assert saved.read_bytes() == before and "cancelled" in unsaved
    assert "Newly skipped notes: 1" in unsaved
    assert "row 2: legere: ambiguous_annotation; refused text: (selten)" in unsaved
    report = json.loads(cli("setup", *arguments, "--confirm", "--json"))["parsing_check"]
    assert [(note["lexical_entry"], note["code"], note["refused_text"]) for note in report["newly_skipped"]] == [
        ("legere", "ambiguous_annotation", "(selten)")
    ]
    # The comparison used a temporary scope: no identity file exists.
    assert {path.name for path in tmp_path.iterdir()} == {"source.csv", "profile.json"}


def test_setup_asks_only_about_what_the_source_contains(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("latinitas_cards.interaction._is_interactive", lambda: True)
    rows = [("ab|sūmere", "ab|sūmere, ab|sūmō, ab|sūmpsī, -"), ("gaudēre", "gaudēre, gaudeō, gāvīsus sum + Abl.")]
    source, saved = write_deck(tmp_path, rows, {})

    def answer(*answers: str) -> str:
        lines = [*[""] * 6, *answers, *[""] * 8, "y", ""]
        arguments = ["setup", "--input", str(source), "--profile", str(saved), "--reconfigure"]
        result = CliRunner().invoke(app, arguments, input="\n".join(lines))
        assert result.exit_code == 0, result.output
        return result.output

    before = saved.read_bytes()
    unanswered = answer("", "")  # Detection alone turns nothing on; without usage notes no deponent fits.
    assert "Found: gaudēre, gaudeō, gāvīsus sum + Abl." in unanswered and "deponents?" not in unanswered
    assert "poet. line" not in unanswered and saved.read_bytes() == before
    answer("y", "compound", "y")
    assert DeckProfile.from_json(saved.read_text()) == profile()
    answer("n", "alternatives")
    assert DeckProfile.from_json(saved.read_text()) == profile({"pipe_alternatives": True, "deponent_layouts": True})


def test_setup_asks_about_a_poet_line_before_a_separator(tmp_path: Path) -> None:
    source, _ = write_deck(tmp_path, [("monēre", "monēre, moneō, mōnī<br>poet., monitum")], {})
    records = read_source_records(source, source_id_field="ID")
    assert detect_parsing(records, profile({})).poet_hints == ("monēre, moneō, mōnī\\npoet., monitum",)


def test_setup_reports_an_invalid_separator_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("latinitas_cards.interaction._is_interactive", lambda: True)
    source, saved = write_deck(tmp_path, [("dare", "dare, dō, dedī, datum + Dat.")], {"usage_notes": "usage-notes/1"})
    arguments = ["setup", "--input", str(source), "--profile", str(saved), "--reconfigure"]
    result = CliRunner().invoke(app, arguments, input="\n".join([*[""] * 5, '[""]', *[""] * 9]))
    assert result.exit_code == 2 and "separators must not be empty" in result.output


def test_a_rejection_on_a_note_that_a_setting_refuses_is_kept(tmp_path: Path) -> None:
    rows = [
        ("legere", "legere, legō, lēgī, lēctum (selten)"),
        ("loquī", "loquī, loquor, locūtus sum (selten)"),
        ("ab|sūmere", "absūmere, absūmō, absūmpsī, absūmptum"),
        ("dīcere", "dīcere, dīcō, dīxī, dictum"),
    ]
    own = {"compound_pipes": True, "deponent_layouts": True}
    source, saved = write_deck(tmp_path, rows, own)
    cards(source, saved, "--approve-scope")
    record(source, saved, {"legō": "withheld", "loquor": "withheld", "absūmō": "withheld"})
    output = reconfigure(source, saved, "--usage-notes")
    assert "legere: ambiguous_annotation" in output and "Warning" not in output
    assert "Stale" not in cli("preview", "--input", source, "--profile", saved)
    record(source, saved, {"dictum": "accepted"})  # It blocks no other decision.
    assert "Warning" not in reconfigure(source, saved, *SETTINGS_OFF)
    record(source, saved, {"dīcō": "accepted"})
    profile(own).save(saved)
    assert {label(source, saved, form)["review_status"] for form in ("legō", "loquor", "absūmō")} == {"withheld"}


@pytest.mark.parametrize(
    "settings,cut_open,code",
    [
        ({"separators": ["; "], "deponent_layouts": True}, "amāre; amō&nbsp;(Präs.)", "unmarked_omission"),
        ({"separators": ["; "] * 3}, "amāre; amō&nbsp;(Präs.); -", "extra_separator"),
    ],
    ids=["deponents", "position-specific"],
)
def test_a_separator_that_cuts_a_note_open_skips_only_that_entry(
    tmp_path: Path, settings: dict[str, Any], cut_open: str, code: str
) -> None:
    """The space of ``; `` also matches the parenthesis after ``&nbsp;``."""
    source, saved = write_deck(tmp_path, [("dare", "dare; dō; dedī; datum"), ("amāre", cut_open)], settings)
    assert set(cards(source, saved, "--approve-scope")) == {"dare"}
    preview = cli("preview", "--input", source, "--profile", saved)
    assert code in preview and f"Raw extraction evidence: {cut_open}" in preview
    assert "Saved confirmed profile" in reconfigure(source, saved)


def test_a_separator_inside_a_character_reference_never_gives_cut_off_forms() -> None:
    """These parentheses are balanced in the piece, but ``&nbsp`` and the markup after it are cut apart."""
    alone = {"separators": ["; "], "deponent_layouts": True}
    assert parse("ūtī", "ūtī (Inf.)&nbsp;<i>ūtor</i>; ūsus sum", alone).code == "unmarked_omission"
    for separators, parts in (
        (["; "] * 3, "dare; dō (Präs.)&nbsp;<i>dedī</i>; datum"),
        ([", ", "; ", ", "], "dare, dō (Präs.), dedī&nbsp; dedī, datum"),
    ):
        assert parse("dare", parts, {"separators": separators}).code == "extra_separator"


@pytest.mark.parametrize("settings", [{"deponent_layouts": True}, ALL_ON], ids=["alone", "all-on"])
def test_a_deponent_perfect_starts_with_a_word(settings: dict[str, Any]) -> None:
    for perfect in ("- sum", "– sum", "1 sum", "locūtus- sum", "-locūtus sum"):
        assert parse("loquī", f"loquī, loquor, {perfect}", settings).code == "unmarked_omission", perfect
        assert parse("audēre", f"audēre, audeō, {perfect}", settings).code == "unmarked_omission", perfect
    assert parse("loquī", "loquī, loquor, locu\u0304tus sum", settings).value.verb_class == "deponent"


@pytest.mark.parametrize("option", ["--no-usage-notes", "--compound-pipes", "--pipe-alternatives", "--usage-notes"])
def test_a_new_profile_warns_about_stored_rejections_that_do_not_count(tmp_path: Path, option: str) -> None:
    source, saved = write_deck(
        tmp_path, [("iubēre", "iubēre + AcI, iubeō, iussī, iussum")], {"usage_notes": "usage-notes/1"}
    )
    # Decisions bind the source note type, and a new profile for a CSV file gets this one.
    profile({"usage_notes": "usage-notes/1"}, note_type="CSV source").save(saved)
    new = tmp_path / "new.json"
    arguments = ("--input", source, "--profile", new, "--non-interactive", "--lexical-field", "Latein", option)
    unreviewed = cli("setup", *arguments)
    assert "Warning" not in unreviewed and ("Newly skipped" in unreviewed) == (option in SETTINGS_ON)
    cards(source, saved, "--approve-scope")
    record(source, saved, {"iussum": "accepted", "iubeō": "withheld", "iubēre": "withheld"})

    text, report = cli("setup", *arguments), json.loads(cli("setup", *arguments, "--json"))["parsing_check"]
    assert not new.exists() and report["rejections_unchecked"] is None
    if option == "--usage-notes":  # The same reading: every rejection counts.
        assert "Warning" not in text and report["lost_rejections"] == []
        return
    assert "Warning: 1 recorded rejection(s) do not count with this profile and may no longer withhold cards" in text
    (lost,) = report["lost_rejections"]
    entry = lost.pop("entry_sha256")
    assert lost == {"reason": "x", "form": None, "feature": None, "kind": None}
    cli("setup", *arguments, "--confirm")
    # The warning names the entry as `claims archive-stale` does.
    listing = json.loads(cli("claims", "archive-stale", source, "--profile", new, "--json"))
    assert [item["entry_sha256"] for item in listing["entries"] if item["status"] == "withheld"] == [entry]
    assert f"x (entry {entry})" in text
    assert "Stale rejections: 1" in cli("preview", "--input", source, "--profile", new)

    source.with_name("source.csv.claims.json").write_text("{")
    assert "Warning: could not check whether recorded rejections still count" in cli(
        "setup", "--input", source, "--profile", tmp_path / "other.json", *arguments[4:]
    )


def test_setup_names_both_settings_of_a_conflict(tmp_path: Path) -> None:
    source, saved = write_deck(tmp_path, [("amāre", "amāre, amō, amāvī, amātum")], {"pipe_alternatives": True})
    before = saved.read_bytes()
    output = reconfigure(source, saved, "--compound-pipes", exit_code=2)
    assert "pipe_policy_conflict" in output and "compound_pipes" in output and "pipe_alternatives" in output
    assert saved.read_bytes() == before
    reconfigure(source, saved, "--compound-pipes", "--no-pipe-alternatives")
    assert DeckProfile.from_json(saved.read_text()) == profile({"compound_pipes": True})


def test_only_confirmed_forms_reach_the_pipeline() -> None:
    def confirmed(parts: str, settings: dict[str, Any]) -> list[str | None]:
        return [
            parse("x", parts, settings).value.confirmed_form(part["role"])
            for part in CASES["required"][0]["expect"]["parts"]
        ]

    assert confirmed("dare, dō, dedī, datum", {}) == ["dare", "dō", "dedī", "datum"]
    assert confirmed("esse, sum, fuī, -", {}) == ["esse", "sum", "fuī", None]
    assert confirmed("loquī, loquor, locūtus sum", ALL_ON) == [None] * 4


def test_each_setting_works_alone(tmp_path: Path) -> None:
    pipes, deponents = {"compound_pipes": True}, {"deponent_layouts": True}
    noted = "ab|sūmere, ab|sūmō (selten), ab|sūmpsī, ab|sūmptum + Dat."
    value = parse("ab|sūmere (selten)", noted, pipes).value
    # Annotations are read as in v0.5.0: parentheses are ignored and a marker is part of the form.
    assert [part.display for part in value.parts] == ["ab|sūmere", "ab|sūmō", "ab|sūmpsī", "ab|sūmptum + Dat."]
    assert value.lexical_entry == "ab|sūmere (selten)" and not any(part.unresolved for part in value.parts)
    assert parse("ab | sūmere", noted, pipes).code == parse("x", "a, b, c |, d", pipes).code == "ambiguous_pipe"
    assert parse("x", "loquī, loquor, locūtus sum", deponents).value.verb_class == "deponent"
    assert parse("x", "loquī, loquor, locūtus sum", pipes).code == "unmarked_omission"
    assert parse("x", "loquī; loquor; locūtus sum", deponents).code == "separator_mismatch"
    mixed = {**ALL_ON, "separators": [", ", "; ", " / "]}
    assert parse("x", "vehī, vehor; vectus sum", mixed).value.verb_class == "deponent"
    assert parse("x", "vehī; vehī, vehor; vectus sum", mixed).code == "unmarked_omission"
    assert parse("x", "loquī, loquor; locūtus sum = y, z", mixed).fragment == "locūtus sum = y, z"
    alone = {**deponents, "separators": [", ", " / ", "; "]}
    assert parse("x", "vehī, vehor / vectus sum", alone).value.verb_class == "deponent"
    assert parse("x", "vehī; vehī, vehor / vectus sum", alone).code == "separator_mismatch"
    ordered = {
        **deponents,
        "separators": [";", ",", ","],
        "roles": [BASE["principal_parts"]["roles"][i] for i in (1, 0, 2, 3)],
    }
    for extra in ({}, {"usage_notes": "usage-notes/1"}):
        assert parse("x", "loquor; loquī, locūtus sum", ordered | extra).value.verb_class == "deponent"


@pytest.mark.parametrize(
    "parts,forms,raw",
    [
        ("dare, dō, dedī, <b>datum</b> <i>mit&nbsp;Dat.</i>", ["dare", "dō", "dedī", "datum"], ["mit&nbsp;Dat."]),
        (
            "dare, dō, dedī, datum<div>datum, dō = gegeben</div>",
            ["dare", "dō", "dedī", "datum"],
            ["datum, dō = gegeben"],
        ),
        ("dare, dō&#44; x, dedī, datum", ["dare", "dō, x", "dedī", "datum"], []),
        ("dare, dō, tulī<br>+ Dat.<br>poet., datum", ["dare", "dō", "tulī", "datum"], ["+ Dat.", "poet."]),
    ],
)
def test_separated_text_keeps_its_raw_source(parts: str, forms: list[str], raw: list[str]) -> None:
    value = parse("dare", parts, {**ALL_ON, "trailing_poet_hint": True}).value
    assert [part.display for part in value.parts] == forms
    assert [hint.raw for hint in value.evidence.hints] == raw
    # Only a poet. line leaves its role unresolved.
    assert [part.unresolved for part in value.parts] == [False, False, "poet." in raw, False]


@pytest.mark.parametrize(
    "parts,code,fragment",
    [
        (
            "dare, dō, dedī, datum (offen<br>x = y",
            "unbalanced_parenthetical_note",
            "dare, dō, dedī, datum (offen\nx = y",
        ),
        ("dare, dō, dedī, datum<br>poet.", "ambiguous_annotation", "poet."),
        ("dare, dō, dedī, datum mit Freude", "ambiguous_annotation", "datum mit Freude"),
        ("dare, dō, dedī, datum+ Dat.", "ambiguous_annotation", "datum+ Dat."),
        ("dare, dō, dedī, datum (= gegeben)", "ambiguous_annotation", "(= gegeben)"),
    ],
)
def test_text_that_no_rule_covers_refuses_the_note(parts: str, code: str, fragment: str) -> None:
    failure = parse("dare", parts, {**ALL_ON, "trailing_poet_hint": True})
    assert (failure.code, failure.fragment) == (code, fragment)


@pytest.mark.parametrize(
    "parts,fragment",
    [
        ("- / esse, sum, fuī, -", "- / esse"),
        ("esse, sum / -, fuī, -", "sum / -"),
        ("esse, sum, -&nbsp;/ fuī (Perf.), -", "- / fuī"),
        ("esse, sum, fuī, <i>futūrum</i> / <b>-</b><br>+ Dat.", "futūrum / -"),
        ("esse, sum, fuī / - / fuit, -", "fuī / - / fuit"),
        ("loquī, loquor, - / locūtus sum", "- / locūtus sum"),
        ("esse, -, - / fuī, -", "- / fuī"),
        ("ab | esse, sum, - / fuī, -", "- / fuī"),
    ],
)
def test_a_dash_beside_a_form_refuses_the_note_only_with_usage_notes(parts: str, fragment: str) -> None:
    failure = parse("esse", parts)
    assert (failure.code, failure.fragment, failure.field) == ("ambiguous_annotation", fragment, "principal_parts")
    if parts.count(",") == 3 and "|" not in parts:
        assert fragment in [(part.display or "").split("\n")[0] for part in parse("esse", parts, {}).value.parts]


@pytest.mark.parametrize(
    "separators,parts",
    [
        (["; "], "amāre;<b>amō</b>; amāvī; amātum"),
        (["; "], "amāre;<!-- x -->amō; amāvī; amātum"),
        (["; "], "amāre;&lt;b&gt;amō&lt;/b&gt;; amāvī; amātum"),
        (["; "], "amāre; amō; amāvī&nbsp; amātum"),
        (["; "], "amāre;<b>amō</b>; amāvī; amātum &amp;cetera"),  # Read only on closing.
        ([" — "], "<b>amāre </b>— amō —<i>amāvī</i> — amātum"),  # Only the second cut changes the text.
        ([" — "], "amāre —<title>amō</title>— amāvī — amātum"),
        ([";"], "amāre;am&#333;amāvī;amātum"),
        ([", ", "; ", ", "], "amāre, amō;<i>amāvī</i>, amātum"),
    ],
)
def test_a_cut_that_changes_the_visible_text_refuses_the_note(separators: list[str], parts: str) -> None:
    for settings in ({}, {"trailing_poet_hint": True, "pipe_alternatives": True}, {"compound_pipes": True}, ALL_ON):
        assert isinstance(parse("amāre", parts, {**settings, "separators": separators}), PrincipalPartParseFailure)


@pytest.mark.parametrize(
    "separators,cut,whole",
    [
        # The sign stands outside the tag, but a space of the separator does not.
        ([" — "], "<b>amāre </b>— amō — amāvī — amātum", "<b>amāre </b> — amō — amāvī — amātum"),
        ([" — "], "amāre — amō — amāvī<br>— amātum", "amāre — amō — amāvī<br> — amātum"),
        ([" / "], "amāre / amō<div>/ amāvī / amātum</div>", "amāre / amō<div> / amāvī / amātum</div>"),
        ([" - "], "<i>amāre </i>- amō - amāvī - amātum", "<i>amāre </i> - amō - amāvī - amātum"),
        ([", ", " / ", "; "], "amāre, <b>amō </b>/ amāvī; amātum", "amāre, <b>amō </b> / amāvī; amātum"),
        ([" — "], "<title>amāre </title>— amō<!-- x -->— amāvī — amātum", "amāre — amō — amāvī — amātum"),
    ],
)
def test_a_cut_that_leaves_the_visible_text_intact_keeps_the_note(
    tmp_path: Path, separators: list[str], cut: str, whole: str
) -> None:
    settings = {"separators": separators}
    exported = []
    for text in (cut, whole):
        parts = parse("amāre", text, settings).value.parts
        assert [part.display for part in parts] == ["amāre", "amō", "amāvī", "amātum"]
        source, saved = write_deck(tmp_path, [("amāre", text)], settings)
        exported.append(cards(source, saved, "--approve-scope"))
    assert exported[0] == exported[1] and len(exported[0]["amāre"]) == 6


@pytest.mark.parametrize(
    "separator,cut,corrected",
    [
        ("; ", "amāre;<b>amō</b>; amāvī; amātum", "amāre; <b>amō</b>; amāvī; amātum"),
        ("; ", "amāre; amō; amāvī&nbsp; amātum", "amāre; amō; amāvī; amātum"),
        (";", "amāre;am&#333;amāvī;amātum", "amāre;amō;amāvī;amātum"),
        (" — ", "amāre — amō —<br>amāvī — amātum", "amāre — amō — <br>amāvī — amātum"),
    ],
)
def test_following_the_advice_makes_the_note_readable(separator: str, cut: str, corrected: str) -> None:
    settings = {"separators": [separator]}
    failure = parse("amāre", cut, settings)
    assert failure.code == "separator_mismatch"
    assert "Replace such a reference" in failure.message and "whole separator" in failure.message
    parts = parse("amāre", corrected, settings).value.parts
    assert [part.display for part in parts] == ["amāre", "amō", "amāvī", "amātum"]


def test_the_message_names_the_cut_and_uncut_markup_stays_valid() -> None:
    settings = {"separators": ["; "]}
    failure = parse("amāre", "amāre;<b>amō</b>; amāvī; amātum", settings)
    assert failure.code == "separator_mismatch" and "cut a tag" in failure.message
    # Only the match shows this cut: the open <title> makes ``<div>`` visible in the note, but not in the part.
    hidden = parse("amāre", "amāre - amō - <title>amāvī&#32;- amātum<title><div>", {"separators": [" - "]})
    assert isinstance(hidden, PrincipalPartParseFailure) and hidden.code == "separator_mismatch"
    deponent = parse("loquī", "loquī;<b>loquor</b>; locūtus sum", {**settings, "deponent_layouts": True})
    assert isinstance(deponent, PrincipalPartParseFailure)
    for parts in (
        "amāre; <b>amō</b>; amāvī; amātum",
        "<b>amāre; amō</b>; amāvī; amātum",
        '<b title="; ">amāre</b>; amō; am&#257;vī; amātum&nbsp;',
        "amāre; amō; amāvī; <title>amātum",  # The parser reads the end of an open element only on closing.
    ):
        assert [part.display for part in parse("amāre", parts, settings).value.parts] == [
            "amāre",
            "amō",
            "amāvī",
            "amātum",
        ]
    # HTML ends this reference after ``&nbsp``, so the next ``;`` or ``.`` belongs to the separator.
    for separator in ("; ", ". "):
        parts = separator.join(("esse", "&nbspsum", "fuī", "futūrum"))
        short = parse("esse", parts, {"separators": [separator]}).value
        assert [part.display for part in short.parts] == ["esse", "sum", "fuī", "futūrum"]
    # The separator contains the whole reference.
    whole = parse("amāre", "amāre&nbsp;amō&nbsp;amāvī&nbsp;amātum", {"separators": ["&nbsp;"]})
    assert isinstance(whole, PrincipalPartParseSuccess)


def test_a_break_inside_parentheses_skips_only_its_own_note(tmp_path: Path) -> None:
    rows = [
        ("dare", "dare, dō, dedī (selten<br>Perf.)<div>poet.</div>, datum"),
        ("amāre", "amāre, amō, amāvī (selten)<br>poet., amātum"),
    ]
    source, saved = write_deck(tmp_path, rows, {"trailing_poet_hint": True})
    exported = cards(source, saved, "--approve-scope")
    assert set(exported) == {"amāre"} and "CompletionPerfect" not in exported["amāre"]
    preview = cli("preview", "--input", source, "--profile", saved)
    assert "unconfirmed_source_evidence" in preview and "dedī (selten<br>Perf.)" in preview
    assert {claim["form"] for claim in claims(source, saved)} == {"amāre", "amō", "amāvī", "amātum"}
    assert "Saved confirmed profile" in reconfigure(source, saved, "--usage-notes")
