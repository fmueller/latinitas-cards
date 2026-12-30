"""Noun and adjective cards against the approved v0.5.1 examples, from routing to exported and reviewed cards."""

import csv
import hashlib
import json
import os
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from skip_report_test import Note, package, preview
from typer.testing import CliRunner
from verb_parsing_test import cli, record

from latinitas_cards import claim_review, nominal_forms
from latinitas_cards.checkpoint import PriorExportCheckpoint
from latinitas_cards.cli import app
from latinitas_cards.generation import generate_learning_object_notes
from latinitas_cards.html_text import generated_html_to_text
from latinitas_cards.nominal_cards import (
    NOMINAL_FIELDS,
    NOMINAL_OBJECT_KEY,
    NOMINAL_REGISTRY,
    NOMINAL_REGISTRY_DIGEST,
)
from latinitas_cards.nominal_forms import RefusedEntry, read_nominal_entry
from latinitas_cards.profile import DeckProfile
from latinitas_cards.reference_templates import NOMINAL_BACK_VARIANTS, NOMINAL_CARD_TEMPLATES, nominal_setup_markdown
from latinitas_cards.sources import read_source_records

CONTRACT = Path(__file__).resolve().parents[2] / "docs/examples/v0.5.1-contracts"
PROFILES: dict[str, Any] = json.loads((CONTRACT / "profile-settings.json").read_text())
LAYOUT: dict[str, Any] = json.loads((CONTRACT / "nominal-layout.json").read_text())
FRONTS: list[dict[str, Any]] = json.loads((CONTRACT / "presentation-cases.json").read_text())["nominal_fronts"]
BASE, NOMINAL = PROFILES["base"], PROFILES["all_new_settings"]["nominal"]
ALL_ON = {"usage_notes": "usage-notes/1", "compound_pipes": True, "deponent_layouts": True}
# A CSV file has no source tags, so these decks name the word class in a field.
BY_FIELD: dict[str, Any] = {
    **NOMINAL,
    "class_source": {
        "kind": "field",
        "field": "Wortart",
        "noun": ["Substantiv"],
        "adjective": ["Adjektiv"],
        "verb": ["Verb"],
    },
}
STATE = (".latinitas.json", ".latinitas-cards.json", ".latinitas-nominal-cards.json")
SAVE = ("--reconfigure", "--non-interactive", "--confirm")
AMARE = ("amāre, amō, amāvī, amātum", "Verb")
NOUNS = [
    ("īnsula, īnsulae f.", "Substantiv"),
    ("pars, partis f. (Gen. Pl. partium)", "Substantiv"),
    ("castra, castrōrum n. (Pl.)", "Substantiv"),
    ("nāvis, nāvis f.", "Substantiv"),
]
ADJECTIVES = [
    ("aliēnus, aliēna, aliēnum", "Adjektiv"),
    ("ācer, ācris, ācre", "Adjektiv"),
    ("fortis, forte", "Adjektiv"),
    ("fēlīx, fēlīcis", "Adjektiv"),
]


def profile(
    nominal: dict[str, Any] | None = BY_FIELD, settings: dict[str, Any] = ALL_ON, **changes: Any
) -> DeckProfile:
    parts = {**BASE["principal_parts"], **settings}
    return DeckProfile.from_mapping({**BASE, "principal_parts": parts, "nominal": nominal, **changes})


def write_deck(folder: Path, rows: Sequence[tuple[str, str]], deck: DeckProfile | None = None) -> tuple[Path, Path]:
    source, saved = folder / "source.csv", folder / "profile.json"
    header = ("ID", "Latein", "Konstruktion_Hinweise", "Deutsch", "Wortart")
    with source.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows(
            [header, *((f"n{i}", re.split("[, ]", parts)[0], parts, "Teil", c) for i, (parts, c) in enumerate(rows))]
        )
    (deck or profile()).save(saved)
    return source, saved


def generate(source: Path, saved: Path, *options: object, exit_code: int = 0) -> str:
    output = source.with_name("verbs.csv")
    return cli("generate", "--input", source, "--profile", saved, "--output", output, *options, exit_code=exit_code)


def setup(source: Path, saved: Path, *options: object, exit_code: int = 0) -> str:
    return cli("setup", "--input", source, "--profile", saved, *options, exit_code=exit_code)


def notes(path: Path) -> dict[str, dict[str, str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    columns = next(line for line in lines if line.startswith("#columns:")).partition(":")[2].split(",")
    return {row["Lemma"]: row for row in csv.DictReader((x for x in lines if not x.startswith("#")), columns)}


def cards(source: Path) -> dict[str, dict[str, tuple[list[str], str]]]:
    """The front lines and the first back line of every exported nominal card, by lemma and slot."""
    return {
        lemma: {
            slot.semantic_key: (
                generated_html_to_text(row[slot.prompt_field]).split("\n"),
                generated_html_to_text(row[slot.answer_field]).split("\n")[0],
            )
            for slot in NOMINAL_REGISTRY
            if row[slot.enabled_field]
        }
        for lemma, row in notes(source.with_name("verbs.nominal.csv")).items()
    }


def listed_claims(source: Path, saved: Path) -> tuple[dict[str, str], int]:
    """The status of every label claim by form, and the number of stale rejections."""
    data = json.loads(cli("claims", "list", source, "--profile", saved, "--json"))
    labels = {c["form"]: c["review_status"] for c in data["claims"] if c["kind"] == "label"}
    return labels, data["stale_rejections"]


def digests(folder: Path) -> dict[str, str]:
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in folder.iterdir()}


def test_the_layout_is_the_approved_one() -> None:
    assert LAYOUT["registry_digest"] == NOMINAL_REGISTRY_DIGEST
    assert LAYOUT["fields"] == list(NOMINAL_FIELDS)
    assert LAYOUT["object_key"] == NOMINAL_OBJECT_KEY
    keys = ("semantic_key", "recipe", "role", "template_name", "ordinal", "enabled_field", "prompt_field")
    for slot, template, expected in zip(NOMINAL_REGISTRY, NOMINAL_CARD_TEMPLATES, LAYOUT["slots"], strict=True):
        assert {key: getattr(slot, key) for key in (*keys, "answer_field")} == expected
        names = {"ENABLED": slot.enabled_field, "PROMPT": slot.prompt_field, "ANSWER": slot.answer_field}
        for text, pattern in (
            (template.front, LAYOUT["templates"]["front"]),
            (template.back, LAYOUT["templates"]["back"]),
        ):
            for name, field in names.items():
                pattern = pattern.replace(name, field)
            assert text == pattern


@pytest.mark.parametrize("case", [*LAYOUT["valid"], *LAYOUT["withheld"]], ids=lambda c: f"{c['text']}|{c['tags']}")
def test_contract_entries_are_read_or_refused_exactly(tmp_path: Path, case: dict[str, Any]) -> None:
    deck = profile(NOMINAL, source_identity={"strategy": "note_guid"}, tags=["latinitas"])
    source, _ = package(tmp_path, [("n1", " ".join(case["tags"]), "x", case["text"])], deck)
    result = generate_learning_object_notes(read_source_records(source), deck)
    if "breaks" in case:
        assert ([skip.code for skip in result.skips], result.all_notes) == ([case["breaks"]], ())
        return
    (note,), (comparison,) = result.nominal_notes, result.nominal_comparisons
    assert {role.role: role.form for role in comparison.roles} == case["roles"]
    assert note.content.word_class == case["class"]
    assert note.content.tags == (*case["tags"], "latinitas")
    recognized = [card.slot.role for card in note.cards if card.eligible and card.slot.recipe == "nominal_recognition"]
    assert set(recognized) == set(case.get("recognition", case["roles"].keys() - {"gender"}))


@pytest.mark.parametrize("settings", [{}, ALL_ON], ids=["off", "all"])
def test_only_a_blank_field_counts_as_missing(tmp_path: Path, settings: dict[str, Any]) -> None:
    texts = ("", "  ", "<br>", "&nbsp;", "<b></b>")
    deck = profile(NOMINAL, settings, source_identity={"strategy": "note_guid"})
    deck_notes: list[Note] = [
        (f"{tag}{number}", tag, "x", text) for tag in ("Substantiv", "Adjektiv") for number, text in enumerate(texts)
    ]
    source, saved = package(tmp_path, deck_notes, deck)
    rows = json.loads(preview(source, saved, "--json"))["notes"]
    codes = [row["primary_code"] for row in rows]
    assert codes == [*["missing_principal_parts"] * 2, *["nominal_form_mismatch"] * 3] * 2


@pytest.mark.parametrize("case", LAYOUT["note_scope"], ids=lambda case: case["name"])
def test_routing_comes_before_the_verb_filter(tmp_path: Path, case: dict[str, Any]) -> None:
    changes = {"source_identity": {"strategy": "note_guid"}, "include_source_tag": case["include_source_tag"]}
    deck = DeckProfile.from_mapping({**BASE, **changes, "nominal": NOMINAL if case["nominal"] else None})
    note: Note = ("n1", " ".join(case["tags"]), "amāre", AMARE[0] if "Verb" in case["tags"] else NOUNS[0][0])
    source, saved = package(tmp_path, [note], deck)
    (row,) = json.loads(preview(source, saved, "--json"))["notes"]
    expected = case["expect"]
    if expected in ("noun", "verb"):
        assert row["word_class"]["value"] == expected
    else:
        assert expected in (row["outcome"], row["primary_code"])


@pytest.mark.parametrize(
    "entry",
    [
        "pars, partis<br>f.",
        "<div>pars, partis</div><div>f.</div>",
        "pars, partis <br> f.",
        "pars, partis<br>(Gen. Pl. partium) f.",
    ],
)
@pytest.mark.parametrize("settings", [{}, {"usage_notes": "usage-notes/1"}, ALL_ON], ids=["off", "usage", "all"])
def test_a_gender_on_its_own_line_is_refused_under_every_setting(entry: str, settings: dict[str, Any]) -> None:
    with pytest.raises(RefusedEntry):
        read_nominal_entry(entry, "noun", profile(settings=settings).principal_parts)


@pytest.mark.parametrize(
    ("entry", "code"),
    [
        ("pars, partis f. (+ Gen.)", "nominal_form_mismatch"),
        ("in|sula, in|sulae f.", "nominal_form_mismatch"),
        ("īnsula īnsulae f.", "nominal_form_mismatch"),
        ("pars, partis f. (Gen. Pl. partis)", "nominal_form_mismatch"),
        ("īnsula, īnsulae f. (Pl.) (Gen. Pl. īnsulārum)", "nominal_form_mismatch"),
    ],
)
def test_without_the_new_parsing_nothing_is_separated_or_guessed(entry: str, code: str) -> None:
    with pytest.raises(RefusedEntry) as refused:
        read_nominal_entry(entry, "noun", profile(settings={}).principal_parts)
    assert refused.value.code == code


@pytest.mark.parametrize(
    ("entry", "roles"),
    [
        ("manus, manūs f.", ("nominative_singular", "genitive_singular", "gender")),
        ("īnsula, īnsulæ f.", ("nominative_singular", "genitive_singular", "gender")),
        ("æs, æris n.", ("nominative_singular", "genitive_singular", "gender")),
        ("ǣstās, aestātis f.", ("nominative_singular", "genitive_singular", "gender")),
        ("mare, maria n.", ("nominative_singular", "nominative_plural", "gender")),
        ("ars, artēs f.", ("nominative_singular", "nominative_plural", "gender")),
        ("cīvis, cīvēs c.", ("nominative_singular", "nominative_plural", "gender")),
        (
            "locus, loca m. (Gen. Pl. locōrum)",
            ("nominative_singular", "nominative_plural", "gender", "genitive_plural"),
        ),
        # Without a long vowel, only the shared stem shows that the second form is no genitive.
        ("līberī, līberis m.", None),
        ("Athenae, Athenis f.", None),
        # A second form that is spelled like the first one shows no plural.
        ("aedēs, aedēs f.", None),
        ("turris, turrīs f.", None),
        ("Samnīs, Samnītīs m.", None),
        # A decomposed macron is the same long vowel.
        ("locus, loci\u0304s m.", None),
        ("lampas, lampada f.", None),
        ("locus, locōs m.", None),
    ],
)
def test_the_second_form_of_a_noun_is_named_only_if_its_ending_shows_it(
    entry: str, roles: tuple[str, ...] | None
) -> None:
    layout = profile().principal_parts
    if roles is None:
        with pytest.raises(RefusedEntry, match="nominal_form_mismatch"):
            read_nominal_entry(entry, "noun", layout)
    else:
        assert tuple(read_nominal_entry(entry, "noun", layout).by_role) == roles


@pytest.mark.parametrize(
    "entry",
    [
        # Each pair or triple has accepted endings, but not of one word in one number.
        "locuplēs, locuplēta",
        "fortior, formōsius",
        "fortior, fortunātiōris",
        "fortis, fortissime",
        "fortius, fortis",
        "bonus, bona, bonitātum",
        "pulcher, pulchra, pulcherum",
        "ācer, ācris, ācrius",
        # These second forms are plurals.
        "pauci, paucis",
        "fēlīx, fēlīcīs",
        "facile, facilīs",
        "omnēs, omnīs",
    ],
)
def test_adjective_forms_that_do_not_belong_together_are_refused(entry: str) -> None:
    with pytest.raises(RefusedEntry, match="ambiguous_termination"):
        read_nominal_entry(entry, "adjective", profile().principal_parts)


def test_every_form_makes_its_cards_with_labels_that_never_claim_a_singular(tmp_path: Path) -> None:
    source, saved = write_deck(tmp_path, [AMARE, *NOUNS, *ADJECTIVES])
    output = generate(source, saved, "--approve-scope", "--approve-fresh-nominal-import")
    exported = cards(source)
    assert {lemma: len(shown) for lemma, shown in exported.items()} == {
        **{"īnsula": 5, "pars": 7, "castra": 5, "nāvis": 3},
        **{"aliēnus": 6, "ācer": 6, "fortis": 4, "fēlīx": 4},
    }
    assert set(exported["castra"]) == {
        *(f"nominal_completion:{role}" for role in ("nominative_plural", "genitive_plural", "gender")),
        *(f"nominal_recognition:{role}" for role in ("nominative_plural", "genitive_plural")),
    }
    assert exported["castra"]["nominal_completion:genitive_plural"] == (
        ["Nominativ Plural: castra", "Genitiv Plural: ____", "Genus: n.", "Teil"],
        "castrōrum",
    )
    assert exported["castra"]["nominal_completion:gender"][1] == "n. · neutrum"
    assert exported["fortis"]["nominal_recognition:masculine_feminine"] == (
        ["fortis", "fortis", "Teil"],
        "masculinum/femininum",
    )
    assert exported["fēlīx"]["nominal_completion:genitive_singular"][0][0] == "alle Genera: fēlīx"
    content = notes(source.with_name("verbs.nominal.csv"))
    visible = {lemma: re.sub(r"<span hidden.*?</span>", "", row["Dictionary Form"]) for lemma, row in content.items()}
    assert visible["pars"] == "pars, partis f. (Gen. Pl. partium)"
    assert visible["castra"] == "castra, castrōrum n. (Pl.)" and visible["fortis"] == "fortis, forte"
    assert {row["Note Schema"] for row in content.values()} == {"nominal-v1"}
    # Each blank hides its form from the whole front, unless another role of the note has the same form.
    for lemma, shown in exported.items():
        for key, (front, answer) in shown.items():
            words = re.findall(r"[^\W\d_]+\.?", " ".join(front))
            assert lemma == "nāvis" or key.startswith("nominal_recognition") or answer.split(" ·")[0] not in words
            assert "Gen. Pl." not in " ".join(front) and "(Pl.)" not in " ".join(front)
    assert "Verb entries: 1; 1 eligible with 6 cards, 0 withheld, 0 skipped" in output
    assert "Nominal entries: 8; 8 eligible with 40 cards, 0 withheld, 0 skipped" in output


@pytest.mark.parametrize("case", FRONTS, ids=lambda case: case["name"])
def test_fronts_match_the_contract_and_a_rejected_role_is_not_asked(tmp_path: Path, case: dict[str, Any]) -> None:
    source, saved = write_deck(tmp_path, [NOUNS[1]])
    approved = generate(source, saved, "--approve-scope", "--approve-fresh-nominal-import")
    assert "Nominal output:" in approved
    if case["blocked"]:
        record(source, saved, {case["roles"][role]: "withheld" for role in case["blocked"]})
    source.with_name("source.csv.latinitas-nominal-cards.json").unlink()
    front = "show" if case["meaning"] else "hide"
    generate(source, saved, "--approve-fresh-nominal-import", "--meaning-front", front)
    shown = cards(source)["pars"]
    asked = shown.get(f"nominal_completion:{case['asked']}")
    assert case["breaks"] == "no_card" if asked is None else asked[0] == case["front"]
    assert not any(role in key for key in shown for role in case["blocked"])
    entry = notes(source.with_name("verbs.nominal.csv"))["pars"]["Dictionary Form"]
    visible = re.sub(r"<span hidden.*?</span>", "", entry)
    for role in case["blocked"]:
        assert f"{case['roles'][role]} <em>(sprachliche Prüfung erforderlich" in visible


def test_a_rejected_first_form_stays_the_lemma_of_recognition_fronts(tmp_path: Path) -> None:
    source, saved = write_deck(tmp_path, [ADJECTIVES[0]])
    generate(source, saved, "--approve-scope")
    record(source, saved, {"aliēnus": "withheld"})
    generate(source, saved, "--approve-fresh-nominal-import")
    shown = cards(source)["aliēnus"]
    assert shown["nominal_recognition:feminine"][0] == ["aliēna", "aliēnus", "Teil"]
    assert not any("masculine" in key for key in shown)
    assert not any("aliēnus" in line for key in shown if "completion" in key for line in shown[key][0])


@pytest.mark.parametrize(
    ("card_language", "terminology", "genitive", "gender", "all_genders", "panel"),
    [
        ("de", "user", "Genitiv Singular", "f. · Femininum", "alle Genera", "Formen vergleichen"),
        ("en", "user", "Genitive singular", "f. · Feminine", "all genders", "Compare forms"),
        ("en", "latin", "Genetivus singularis", "f. · femininum", "omnia genera", "Compare forms"),
    ],
)
def test_answers_follow_the_terminology_and_fronts_the_card_language(
    tmp_path: Path, card_language: str, terminology: str, genitive: str, gender: str, all_genders: str, panel: str
) -> None:
    morphology = {**BASE["morphology"], "terminology": {"version": 1, "language": terminology}}
    deck = profile(language_tag=card_language, morphology=morphology)
    source, saved = write_deck(tmp_path, [NOUNS[0], ADJECTIVES[3], ("canis, canis c.", "Substantiv")], deck)
    generate(source, saved, "--approve-scope", "--approve-fresh-nominal-import")
    shown = cards(source)
    common = {
        "f. · Femininum": "c. · Genus commune (m./f.)",
        "f. · Feminine": "c. · Common gender (m./f.)",
        "f. · femininum": "c. · genus commune",
    }
    assert shown["canis"]["nominal_completion:gender"][1] == common[gender]
    assert shown["īnsula"]["nominal_recognition:genitive_singular"][1] == genitive
    assert shown["īnsula"]["nominal_completion:gender"][1] == gender
    assert shown["fēlīx"]["nominal_recognition:all_genders"][1] == all_genders
    german = card_language == "de"
    front = shown["īnsula"]["nominal_completion:genitive_singular"][0]
    assert front[0] == ("Nominativ Singular: īnsula" if german else "Nominative singular: īnsula")
    assert panel in notes(source.with_name("verbs.nominal.csv"))["īnsula"]["NominalCompletionGenSgAnswer"]


def test_saved_terminology_exports_the_same_bytes_as_the_option_and_keeps_decisions(tmp_path: Path) -> None:
    rows = [AMARE, ("laudāre, laudō, laudāvī, laudātum", "Verb"), NOUNS[0], ADJECTIVES[0]]
    source, saved = write_deck(tmp_path, rows)
    generate(source, saved, "--approve-scope", "--approve-fresh-nominal-import")
    record(source, saved, {"laudātum": "accepted", "amō": "withheld"})
    exported = [source.with_name(name) for name in ("verbs.csv", "verbs.nominal.csv")]
    exported += [Path(f"{source}{end}") for end in STATE]
    decisions = source.with_name("source.csv.claims.json").read_bytes()

    def export(*options: str) -> tuple[list[bytes], str]:
        output = generate(source, saved, *options)
        [line] = [line for line in output.splitlines() if line.startswith("Effective terminology")]
        return [path.read_bytes() for path in exported], line.partition("v1: ")[2]

    latin_profile = saved.read_bytes()
    latin, shown = export()
    assert shown == "latin (la); source: profile"
    assert export("--terminology", "latin") == (latin, "latin (la); source: override")
    user, shown = export("--terminology", "user")
    assert shown == "user (de); source: override"
    # German names also stand on the fronts of the Latin export, so only the Latin ones tell the two apart.
    for number, label in enumerate((b"Praesens, persona prima", b"Genetivus singularis")):
        assert label in latin[number] and label not in user[number]
    assert saved.read_bytes() == latin_profile

    setup(source, saved, *SAVE, "--terminology", "user")
    assert export() == (user, "user (de); source: profile")
    assert export("--terminology", "user") == (user, "user (de); source: override")
    assert export("--terminology", "latin") == (latin, "latin (la); source: override")
    states, _ = listed_claims(source, saved)
    assert (states["laudātum"], states["amō"]) == ("accepted", "withheld")
    assert source.with_name("source.csv.claims.json").read_bytes() == decisions
    setup(source, saved, *SAVE, "--terminology", "latin")
    assert saved.read_bytes() == latin_profile


def test_turning_nominal_cards_on_keeps_the_verb_deck_and_its_decisions(tmp_path: Path) -> None:
    rows = [AMARE, ("dīcere, dīcō, dīxī, dictum", ""), NOUNS[0]]
    source, saved = write_deck(tmp_path, rows, profile(nominal=None))
    generate(source, saved, "--approve-scope")
    record(source, saved, {"amātum": "accepted", "amō": "withheld"})
    state = [Path(f"{source}{end}") for end in STATE]
    state[1].unlink()
    generate(source, saved, "--approve-fresh-import")
    verbs, decisions = source.with_name("verbs.csv"), source.with_name("source.csv.claims.json")
    before, stored = notes(verbs), decisions.read_bytes()

    # The note without class evidence leaves the verb deck, so its exported card keys need an approval.
    profile().save(saved)
    checkpoint = state[1].read_bytes()
    output = generate(source, saved)
    assert "word_class_missing" in output and "Nominal output: withheld" in output
    assert notes(verbs) == {lemma: row for lemma, row in before.items() if lemma == "amāre"}
    assert not state[2].exists() and not source.with_name("verbs.nominal.csv").exists()
    assert decisions.read_bytes() == stored
    states, _ = listed_claims(source, saved)
    assert (states["amātum"], states["amō"]) == ("accepted", "withheld")

    # Without a note that changes its route, the verb files stay the same bytes.
    source.write_text(source.read_text().replace("Teil,\n", "Teil,Verb\n"))
    state[1].write_bytes(checkpoint)
    generate(source, saved, "--approve-fresh-nominal-import")
    assert notes(verbs) == before and state[1].read_bytes() == checkpoint
    assert set(cards(source)) == {"īnsula"} and state[2].exists()
    verb_bytes = verbs.read_bytes()
    profile(nominal=None).save(saved)
    generate(source, saved)
    assert verbs.read_bytes() == verb_bytes


@pytest.mark.parametrize("damage", ["missing", "unreadable", "verb"])
def test_a_missing_or_foreign_nominal_checkpoint_withholds_only_the_nominal_csv(tmp_path: Path, damage: str) -> None:
    source, saved = write_deck(tmp_path, [AMARE, NOUNS[0]])
    generate(source, saved, "--approve-scope", "--approve-fresh-nominal-import")
    nominal, checkpoint = source.with_name("verbs.nominal.csv"), Path(f"{source}{STATE[2]}")
    verbs = source.with_name("verbs.csv")
    wanted = verbs.read_bytes(), nominal.read_bytes(), checkpoint.read_bytes()
    assert PriorExportCheckpoint.load(checkpoint).objects[0][1][0].startswith("nominal_completion:")
    assert json.loads(wanted[2])["note_family"] == "latinitas-nominal-family-v1"
    if damage == "missing":
        checkpoint.unlink()
    else:
        checkpoint.write_bytes(b"{" if damage == "unreadable" else Path(f"{source}{STATE[1]}").read_bytes())
    nominal.unlink()
    verbs.unlink()
    damaged = digests(tmp_path)
    output = generate(source, saved)
    assert "Nominal output: withheld" in output and "--approve-fresh-nominal-import" in output
    assert "1 eligible with 5 cards, 0 withheld, 0 skipped; the nominal CSV waits for its checkpoint" in output
    # The totals count only what the run writes, and the preview names the way out.
    assert "Notes: 1\n" in output and "Cards: 6\n" in output
    preview = cli("preview", "--input", source, "--profile", saved)
    assert "--approve-fresh-nominal-import" in preview.partition("Card eligibility reviews:")[2]
    assert verbs.read_bytes() == wanted[0]
    assert {name: value for name, value in digests(tmp_path).items() if name != verbs.name} == damaged
    # The approval for verbs does not release the nominal cards.
    assert "Nominal output: withheld" in generate(source, saved, "--approve-fresh-import")
    generate(source, saved, "--approve-fresh-nominal-import")
    assert (verbs.read_bytes(), nominal.read_bytes(), checkpoint.read_bytes()) == wanted


@pytest.mark.parametrize(
    "damage",
    [
        lambda valid: b"[" * 100_000,
        lambda valid: b'{"objects": ' + b"9" * 5000 + b"}",
        # Python reads this escape, but cannot write the text again.
        lambda valid: valid.replace(b'"card_keys": [', rb'"card_keys": ["\ud800",'),
    ],
    ids=["nested", "digits", "surrogate"],
)
def test_no_unreadable_nominal_checkpoint_stops_the_verb_csv(tmp_path: Path, damage: Callable[[bytes], bytes]) -> None:
    source, saved = write_deck(tmp_path, [AMARE, NOUNS[0]])
    generate(source, saved, "--approve-scope", "--approve-fresh-nominal-import")
    wanted, checkpoint = digests(tmp_path), Path(f"{source}{STATE[2]}")
    checkpoint.write_bytes(damage(checkpoint.read_bytes()))
    damaged = digests(tmp_path)
    source.with_name("verbs.csv").unlink()
    output = generate(source, saved)
    assert "Nominal output: withheld" in output and "--approve-fresh-nominal-import" in output
    assert digests(tmp_path) == damaged != wanted
    generate(source, saved, "--approve-fresh-nominal-import")
    assert digests(tmp_path) == wanted


def test_a_directory_as_nominal_checkpoint_stops_only_a_run_that_would_replace_it(tmp_path: Path) -> None:
    source, saved = write_deck(tmp_path, [AMARE, NOUNS[0]])
    generate(source, saved, "--approve-scope", "--approve-fresh-nominal-import")
    verbs, checkpoint = source.with_name("verbs.csv"), Path(f"{source}{STATE[2]}")
    wanted = verbs.read_bytes()
    checkpoint.unlink()
    checkpoint.mkdir()
    verbs.unlink()
    refused = generate(source, saved, "--approve-fresh-nominal-import", exit_code=2)
    assert "nominal checkpoint output path must be a regular file" in refused
    assert checkpoint.is_dir() and not verbs.exists()
    assert "Nominal output: withheld" in generate(source, saved)
    assert checkpoint.is_dir() and verbs.read_bytes() == wanted


def test_a_lost_nominal_card_withholds_its_note_and_no_verb(tmp_path: Path) -> None:
    rows = [AMARE, NOUNS[0], NOUNS[2], ("bonus, -a, -um", "Adjektiv"), ("et, et", "")]
    source, saved = write_deck(tmp_path, rows)
    generate(source, saved, "--approve-scope", "--approve-fresh-nominal-import")
    verbs = source.with_name("verbs.csv").read_bytes()
    record(source, saved, {"īnsulae": "withheld"})
    # The checkpoint keeps the evidence of the lost card, so a second run withholds the note as well.
    for _ in range(2):
        output = generate(source, saved)
        assert "nominal_completion:genitive_singular" in output
        assert set(cards(source)) == {"castra"} and source.with_name("verbs.csv").read_bytes() == verbs
        assert "Nominal entries: 3; 1 eligible with 5 cards, 1 withheld, 1 skipped" in output
        assert "Entries withheld without a clear word class: 1" in output


def test_many_nominal_reviews_hide_no_verb_review(tmp_path: Path) -> None:
    letters = "bcdfglmnprstv"
    stems = [f"{a}a{b}" for a in letters for b in letters][:52]
    rows = [AMARE, *((f"{stem}a, {stem}ae f.", "Substantiv") for stem in stems)]
    source, saved = write_deck(tmp_path, rows)
    generate(source, saved, "--approve-scope", "--approve-fresh-nominal-import")
    record(source, saved, {"amō": "withheld"})
    options = ("preview", "--input", source, "--profile", saved, "--nominal-recipe", "nominal_completion")
    assert "principal_part_completion:present_1s" in cli(*options).partition("Card eligibility reviews:")[2]
    # A missing checkpoint of either kind comes first, because it stops or withholds a whole file.
    Path(f"{source}{STATE[2]}").unlink()
    reviews = cli(*options).partition("Card eligibility reviews:")[2]
    assert 0 < reviews.index("checkpoint_confirmation: ") < reviews.index("principal_part_completion:present_1s")
    Path(f"{source}{STATE[1]}").unlink()
    assert cli(*options).count("checkpoint_confirmation: ") == 2


@pytest.mark.parametrize("failing", ["verbs.csv", "verbs.nominal.csv", *(f"source.csv{end}" for end in STATE)])
def test_an_interrupted_run_leaves_all_files_of_the_earlier_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    source, saved = write_deck(tmp_path, [AMARE, NOUNS[0]])
    generate(source, saved, "--approve-scope", "--approve-fresh-nominal-import")
    with source.open("a", encoding="utf-8") as stream:
        stream.write('n7,pars,"pars, partis f.",Teil,Substantiv\nn8,dare,"dare, dō, dedī, datum",geben,Verb\n')
    before = digests(tmp_path)
    replace = os.replace

    def interrupted(origin: str | Path, target: str | Path) -> None:
        if Path(target).name == failing and ".backup." not in str(origin):
            raise KeyboardInterrupt
        replace(origin, target)

    monkeypatch.setattr("latinitas_cards.preview_export.os.replace", interrupted)
    arguments = ["generate", "--input", str(source), "--profile", str(saved), "--output", str(tmp_path / "verbs.csv")]
    assert CliRunner().invoke(app, arguments).exit_code != 0
    assert digests(tmp_path) == before
    monkeypatch.undo()
    generate(source, saved)
    after = digests(tmp_path)
    assert {name for name in after if after[name] != before[name]} >= {"verbs.csv", "verbs.nominal.csv"}


def test_no_output_replaces_a_file_of_the_source(tmp_path: Path) -> None:
    source, saved = write_deck(tmp_path, [AMARE, NOUNS[0]])
    generate(source, saved, "--approve-scope", "--approve-fresh-nominal-import")
    record(source, saved, {"amātum": "accepted"})
    before = digests(tmp_path)
    protected = [saved, source, *(Path(f"{source}{end}") for end in STATE), Path(f"{source}.claims.json")]
    for path in protected:
        assert "must not overwrite" in generate(source, saved, "--nominal-output", path, exit_code=2)
        options = ("--output", path, "--nominal-output", tmp_path / "other.csv")
        assert "must not overwrite" in cli("generate", "--input", source, "--profile", saved, *options, exit_code=2)
        cli("preview", "--input", source, "--profile", saved, "--report-csv", path, exit_code=2)
    # On a file system that ignores case, the last two names are one file.
    for name in ("verbs.csv", "VERBS.csv"):
        assert "must not overwrite" in generate(source, saved, "--nominal-output", tmp_path / name, exit_code=2)
    # The nominal checkpoint is also safe from a profile without nominal cards.
    profile(nominal=None).save(saved)
    before["profile.json"] = digests(tmp_path)["profile.json"]
    cli("generate", "--input", source, "--profile", saved, "--output", protected[4], exit_code=2)
    assert "needs a profile with nominal cards" in generate(source, saved, "--nominal-output", "x.csv", exit_code=2)
    assert digests(tmp_path) == before


def test_a_run_option_limits_nominal_cards_only(tmp_path: Path) -> None:
    source, saved = write_deck(tmp_path, [AMARE, NOUNS[0]])
    options = ("--nominal-recipe", "nominal_recognition", "--nominal-output", tmp_path / "own.csv")
    generate(source, saved, "--approve-scope", "--approve-fresh-nominal-import", *options)
    enabled = {
        name for name, value in notes(tmp_path / "own.csv")["īnsula"].items() if name.endswith("Enabled") and value
    }
    assert enabled == {"NominalRecognitionNomSgEnabled", "NominalRecognitionGenSgEnabled"}
    (verb,) = notes(tmp_path / "verbs.csv").values()
    assert verb["CompletionPresentEnabled"] and verb["RecognitionPresentEnabled"]
    assert not (tmp_path / "verbs.nominal.csv").exists()


def test_nominal_rejections_survive_parsing_settings_and_block_nothing(tmp_path: Path) -> None:
    rows = [
        ("pars, partis f.", "Substantiv"),
        ("īnsula, īnsulae f. (vielleicht)", "Substantiv"),
        ("cupidus, cupida, cupidum", "Adjektiv"),
    ]
    source, saved = write_deck(tmp_path, rows, profile(settings={}))
    generate(source, saved, "--approve-scope", "--approve-fresh-nominal-import")
    record(source, saved, {"partis": "withheld", "cupida": "accepted"})
    for settings in (ALL_ON, {}):
        profile(settings=settings).save(saved)
        states, _ = listed_claims(source, saved)
        assert (states["partis"], states["cupida"]) == ("withheld", "accepted")
        assert "Stale" not in cli("preview", "--input", source, "--profile", saved)


def test_nominal_rejections_survive_new_class_evidence_but_not_another_class(tmp_path: Path) -> None:
    deck = profile(NOMINAL, source_identity={"strategy": "note_guid"})
    deck_notes: list[Note] = [("n1", "Substantiv Nomen", "x", "pars, partis f."), ("n2", "Verb", "amāre", AMARE[0])]
    source, saved = package(tmp_path, deck_notes, deck)
    record(source, saved, {"partis": "withheld"})
    generate(source, saved, "--approve-fresh-import", "--approve-fresh-nominal-import")
    setup(source, saved, *SAVE, "--noun-tag", "Substantiv", "--noun-tag", "Nomen")
    generate(source, saved)
    assert set(cards(source)["pars"]) == {
        "nominal_completion:nominative_singular",
        "nominal_completion:gender",
        "nominal_recognition:nominative_singular",
    }
    record(source, saved, {"amātum": "accepted"})
    states, stale = listed_claims(source, saved)
    assert (states["partis"], states["amātum"], stale) == ("withheld", "accepted", 0)

    (tmp_path / "field").mkdir()
    source, saved = write_deck(tmp_path / "field", [("pars, partis f.", "Substantiv")])
    generate(source, saved, "--approve-scope")
    record(source, saved, {"partis": "withheld"})
    source.write_text(source.read_text().replace("Wortart", "Klasse"))
    setup(source, saved, *SAVE, "--word-class-field", "Klasse")
    states, stale = listed_claims(source, saved)
    assert (states["partis"], stale) == ("withheld", 0)
    source.write_text(source.read_text().replace("Substantiv", "Adjektiv").replace("partis f.", "partis"))
    assert listed_claims(source, saved)[1] == 1


def test_a_decision_for_an_old_label_never_counts_for_the_new_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, saved = write_deck(tmp_path, [("locus, loca m.", "Substantiv"), NOUNS[0]])
    with monkeypatch.context() as earlier:
        # An earlier version read every second form as a genitive.
        earlier.setattr(nominal_forms, "_noun_roles", lambda *_: ("nominative_singular", "genitive_singular"))
        generate(source, saved, "--approve-scope", "--approve-fresh-nominal-import")
        record(source, saved, {"loca": "accepted", "īnsulae": "accepted"})
        assert listed_claims(source, saved)[0]["loca"] == "accepted"
    claim_review._nominal_reading.cache_clear()
    states, _ = listed_claims(source, saved)
    assert (states["loca"], states["īnsulae"]) == ("open", "accepted")
    # The exported card with the old label is lost, so the note waits.
    assert "nominal_completion:genitive_singular" in generate(source, saved)
    assert set(cards(source)) == {"īnsula"}


def test_a_stale_rejection_names_the_note_that_another_version_reads_differently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Usage notes keep the second entry from being read without them, so its claims rest on their own role only.
    rows = [("locus, loca m.", "Substantiv"), ("mare, maria n. + Gen.", "Substantiv"), NOUNS[0]]
    rows.append(("major, majōris", "Adjektiv"))
    # Own tags are not part of a stored fingerprint.
    source, saved = write_deck(tmp_path, rows, profile(tags=["own"]))
    with monkeypatch.context() as earlier:
        earlier.setattr(nominal_forms, "_noun_roles", lambda *_: ("nominative_singular", "genitive_singular"))
        earlier.setattr(nominal_forms, "_adjective_roles", lambda *_: ("all_genders", "genitive_singular"))
        generate(source, saved, "--approve-scope")
        record(source, saved, {"loca": "withheld", "m.": "withheld", "maria": "accepted", "īnsulae": "withheld"})
        listed = json.loads(cli("claims", "list", source, "--profile", saved, "--json"))["claims"]
        (split,) = [c["fingerprint"] for c in listed if c["form"] == "major" and c["kind"] == "segmentation"]
        decision = ("--status", "withheld", "--reviewer", "R", "--reason", "x")
        cli("claims", "record", source, "--profile", saved, "--fingerprint", split, *decision)
        generate(source, saved, "--approve-fresh-nominal-import")
        assert set(cards(source)["locus"]) == {"nominal_recognition:nominative_singular"}
    claim_review._nominal_reading.cache_clear()
    output = generate(source, saved)
    assert "Stale rejections: 3;" in output and "If a newer version reads the entry differently" in output
    assert "lists them, except those about notes that only the source-tag filter, the word classes or" in output
    named = [line.partition("): ")[2] for line in output.splitlines() if line.startswith("Stale or unmatched")]
    other = "This version labels that note differently, so check its open claims"
    assert named == [
        f'it rejected "loca" (genitive_singular, label) of row 2. {other}: locus, loca m.',
        f'it rejected "m." (gender, label) of row 2. {other}: locus, loca m.',
        f'it accepted "maria" (genitive_singular, label) of row 3. {other}: mare, maria n. + Gen.',
        f'it rejected "major" (all_genders, segmentation) of row 5. {other}: major, majōris',
    ]
    # Rejecting the new claims withholds the cards again.
    record(source, saved, {"loca": "withheld", "m.": "withheld"})
    states, stale = listed_claims(source, saved)
    assert (states["loca"], states["m."], states["īnsulae"], stale) == ("withheld", "withheld", "withheld", 3)


def test_the_class_evidence_stored_in_a_label_claim_is_only_the_class(tmp_path: Path) -> None:
    # The text is part of each label fingerprint, so another text would make recorded decisions stale.
    source, saved = write_deck(tmp_path, [NOUNS[0], ADJECTIVES[0]])
    generate(source, saved, "--approve-scope")
    listed = json.loads(cli("claims", "list", source, "--profile", saved, "--json"))["claims"]
    texts = {e["text"] for claim in listed for e in claim["evidence"] if e["source"] == "word-class"}
    assert texts == {"noun", "adjective"}


def test_setup_lists_a_noun_that_usage_notes_would_skip(tmp_path: Path) -> None:
    source, saved = write_deck(tmp_path, [AMARE, ("mit, mitis f.", "Substantiv")], profile(settings={}))
    assert "Newly skipped notes: 1" in setup(source, saved, *SAVE, "--usage-notes")


def test_setup_warns_before_a_nominal_rejection_stops_counting(tmp_path: Path) -> None:
    source, saved = write_deck(tmp_path, [("in|sula, in|sulae f.", "Substantiv"), NOUNS[1]])
    generate(source, saved, "--approve-scope", "--approve-fresh-nominal-import")
    record(source, saved, {"in|sulae": "withheld"})
    output = setup(source, saved, *SAVE, "--no-compound-pipes")
    assert "Warning: 1 recorded rejection(s)" in output and "in|sulae (genitive_singular, label)" in output
    assert "Stale rejections: 1" in cli("preview", "--input", source, "--profile", saved)
    assert "Warning" not in setup(source, saved, *SAVE, "--compound-pipes")
    generate(source, saved, "--approve-fresh-nominal-import")
    assert "Stale" not in cli("preview", "--input", source, "--profile", saved)


def test_reviewed_analysis_appears_on_nominal_backs_and_artifacts_are_inspected(tmp_path: Path) -> None:
    source, saved = write_deck(tmp_path, [AMARE, NOUNS[0]])
    # The export escapes these source IDs, which is no drift.
    source.write_text(
        source.read_text(encoding="utf-8").replace("n0,", "a&<0>,").replace("n1,", "n&amp;1,"), encoding="utf-8"
    )
    generate(source, saved, "--approve-scope", "--approve-fresh-nominal-import")
    listed = json.loads(cli("claims", "list", source, "--profile", saved, "--json"))["claims"]
    (claim,) = [c for c in listed if c["form"] == "īnsulae" and c["kind"] == "segmentation"]
    evidence = tmp_path / "evidence.json"
    evidence.write_text(json.dumps([{"source": "a", "reference": "b", "version": "1", "text": "c"}]))
    decision = ("--status", "accepted", "--reviewer", "R", "--reason", "x", "--evidence", evidence)
    record_one = ("claims", "record", source, "--profile", saved, "--fingerprint", claim["fingerprint"], *decision)
    cli(*record_one, "--value", "īnsul|ae")
    (label,) = [c for c in listed if c["form"] == "īnsulae" and c["kind"] == "label"]
    wrong = ("claims", "record", source, "--profile", saved, "--fingerprint", label["fingerprint"], *decision)
    cli(*wrong, "--value", "nominative_singular", exit_code=1)
    generate(source, saved)
    assert notes(source.with_name("verbs.csv"))["amāre"]["Source ID"] == "a&amp;&lt;0&gt;"
    nominal = notes(source.with_name("verbs.nominal.csv"))["īnsula"]
    assert nominal["Source ID"] == "n&amp;amp;1"
    answer = nominal["NominalCompletionGenSgAnswer"]
    assert "īnsul" in generated_html_to_text(answer) and "morphology-ending" in answer
    for name in ("verbs.csv", "verbs.nominal.csv"):
        inspected = json.loads(
            cli("claims", "inspect", source, "--profile", saved, "--artifact", tmp_path / name, "--check", "--json")
        )
        assert inspected["cards"] and not inspected["diagnostics"], name


@pytest.mark.parametrize("variant", sorted(NOMINAL_BACK_VARIANTS))
def test_each_nominal_back_shows_the_meaning_once(variant: str) -> None:
    label = {"inline-1": None, "disclosure-de-1": "Bedeutung", "disclosure-en-1": "Meaning"}[variant]
    for slot, back in zip(NOMINAL_REGISTRY, NOMINAL_BACK_VARIANTS[variant], strict=True):
        assert back.count("{{Meaning}}") == 1 and slot.answer_field in back and "{{Dictionary Form}}" in back
        assert (f">{label}</summary>" in back) if label else "<details" not in back


def test_the_guide_publishes_the_generated_setup_and_its_other_backs_are_complete() -> None:
    guide = (CONTRACT.parents[1] / "nominal-cards.md").read_text(encoding="utf-8")
    published = guide.partition("<!-- latinitas-nominal-setup begin -->\n")[2].partition("\n<!-- latinitas-")[0]
    assert published == nominal_setup_markdown()
    inline, german, english = (block.partition("\n```")[0] for block in published.split("```html\n")[-3:])
    for name, lines in (("disclosure-de-1", german), ("disclosure-en-1", english)):
        replaced = tuple(back.replace(inline, lines) for back in NOMINAL_BACK_VARIANTS["inline-1"])
        assert replaced == NOMINAL_BACK_VARIANTS[name]


def test_setup_options_turn_nominal_cards_on_change_and_remove_them(tmp_path: Path) -> None:
    source, saved = write_deck(tmp_path, [AMARE, *NOUNS], profile(nominal=None))
    off = saved.read_bytes()
    classes = ("--noun-tag", "Substantiv", "--adjective-tag", "Adjektiv", "--verb-tag", "Verb")
    assert "nominal_class_evidence" in setup(source, saved, *SAVE, "--noun-tag", "Substantiv", exit_code=2)
    # Tags would leave a CSV file without a single verb.
    assert "--word-class-field" in setup(source, saved, *SAVE, *classes, exit_code=2)
    assert saved.read_bytes() == off
    output = setup(source, saved, *SAVE, "--word-class-field", "Wortart", *classes)
    assert DeckProfile.from_json(saved.read_text()) == profile()
    assert "Read as noun by field Wortart: Substantiv" in output
    changes = ("--nominal-recipe", "nominal_completion", "--nominal-note-type", "Nomina")
    assert 'nominal.recipes: saved ["nominal_completion", "nominal_recognition"]' in setup(
        source, saved, *SAVE, *changes
    )
    nominal = DeckProfile.from_json(saved.read_text()).nominal
    assert nominal is not None and (nominal.recipes, nominal.generated_note_type) == (("nominal_completion",), "Nomina")

    # An unrelated change keeps the settings, and a class field that is gone stops it.
    setup(source, saved, *SAVE, "--target-deck", "Latin::New")
    assert DeckProfile.from_json(saved.read_text()).nominal == nominal
    source.write_text(source.read_text().replace("Wortart", "Klasse"))
    assert "--word-class-field" in setup(source, saved, *SAVE, exit_code=2)
    setup(source, saved, *SAVE, "--no-nominal", *classes, exit_code=2)
    setup(source, saved, *SAVE, "--no-nominal", "--target-deck", BASE["target_deck"])
    assert saved.read_bytes() == off


def test_setup_returns_from_a_class_field_to_tags_and_prints_no_control_characters(tmp_path: Path) -> None:
    field = "Wort\u202eart"
    by_field = {**BY_FIELD, "class_source": {**BY_FIELD["class_source"], "field": field}}
    source, saved = write_deck(tmp_path, [NOUNS[0], ("et", "")], profile(by_field))
    source.write_text(source.read_text().replace("Wortart", field))
    output = setup(source, saved, *SAVE)
    assert "Read as noun by field" in output and "\u202e" not in output

    (tmp_path / "package").mkdir()
    own = {"generated_note_type": "Nomina", "recipes": ["nominal_completion"]}
    by_field = {**BY_FIELD, **own, "class_source": {**BY_FIELD["class_source"], "field": "Deutsch"}}
    deck = profile(by_field, source_identity={"strategy": "note_guid"})
    source, saved = package(tmp_path / "package", [("a", "Verb", "amāre", AMARE[0])], deck)
    setup(source, saved, *SAVE, "--word-class-field", "-")
    nominal = json.loads(saved.read_text())["nominal"]
    assert nominal["class_source"]["kind"] == "tags" and "field" not in nominal["class_source"]
    assert {name: nominal[name] for name in own} == own


def test_setup_shows_control_characters_of_the_word_class_field_as_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("latinitas_cards.interaction._is_interactive", lambda: True)
    by_field = {**BY_FIELD, "class_source": {**BY_FIELD["class_source"], "field": "Wortart\x07"}}
    source, saved = write_deck(tmp_path, [(AMARE[0], "Verb")], profile(by_field))
    source.write_text(source.read_text(encoding="utf-8").replace("Wortart", "Wortart\x07"), encoding="utf-8")
    before = saved.read_bytes()
    arguments = ["setup", "--input", str(source), "--profile", str(saved), "--reconfigure"]
    result = CliRunner().invoke(app, arguments, input="\n" * 22 + "y\n")
    assert result.exit_code == 0, result.output
    assert "names the word class (- for source tags) [Wortart\\x07]: " in result.output and "\x07" not in result.output
    assert saved.read_bytes() == before


def test_setup_asks_about_typical_tags_and_turns_nothing_on_by_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("latinitas_cards.interaction._is_interactive", lambda: True)
    deck_notes: list[Note] = [
        ("a", "Verba", "amāre", AMARE[0]),
        ("b", "Substantiv", "īnsula", NOUNS[0][0]),
        ("c", "Adjektiv", "fortis", ADJECTIVES[2][0]),
    ]
    deck = profile(None, {}, source_identity={"strategy": "note_guid"}, include_source_tag="Verba")
    source, saved = package(tmp_path, deck_notes, deck)

    def answer(*answers: str) -> str:
        lines = [*[""] * 11, *answers, *[""] * 4, "y", ""]
        arguments = ["setup", "--input", str(source), "--profile", str(saved), "--reconfigure"]
        result = CliRunner().invoke(app, arguments, input="\n".join(lines))
        assert result.exit_code == 0, result.output
        return result.output

    before = saved.read_bytes()
    output = answer("")
    assert "Found: tag Substantiv (1 notes, noun)" in output and "Notes without that evidence" in output
    assert saved.read_bytes() == before
    # The saved verb filter is the proposed evidence for verbs.
    answer("y", "", "", "", "", "", "")
    nominal = DeckProfile.from_json(saved.read_text()).nominal
    assert nominal is not None and nominal.class_source.model_dump(exclude_none=True) == {
        "kind": "tags",
        "noun": ("Substantiv",),
        "adjective": ("Adjektiv",),
        "verb": ("Verba",),
    }
    answer("n")
    assert saved.read_bytes() == before
