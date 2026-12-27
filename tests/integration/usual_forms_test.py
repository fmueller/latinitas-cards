"""The usual forms of meus, fīlia and dea on public pipeline cards; every agent and judgment is synthetic."""

import csv
import json
import unicodedata
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from delegated_review_test import beside, create, export, item, outcome, request, submit
from grammar_pipeline_test import call, fixture, rebind, write

import latinitas_cards.pipeline_consumers as consumers
from latinitas_cards.form_recipes import derive_form

DATIVE = {"case": "dative", "number": "plural", "gender": "feminine"}
VOCATIVE = {"case": "vocative", "number": "singular", "gender": "masculine"}
nfd = partial(unicodedata.normalize, "NFD")


def run_with(
    root: Path,
    target: dict[str, str],
    *words: str,
    given: tuple[str, ...] = (),
    named: bool = False,
    in_deck: bool = True,
    presentation: str | None = None,
) -> Path:
    """A run with one production card of these anchors; the phrase input may also give forms of the target cell.

    `named` puts the first given form into the objective; without `in_deck`, the deck row lacks the given forms.
    `presentation` selects profile version 3.
    """
    profile, objectives, run = fixture(root)
    entry, recipe = ("n", "noun_declension") if len(words) == 2 else ("a", "adjective_declension")
    with (root / "deck.csv").open(encoding="utf-8") as stream:
        table = list(csv.reader(stream))
    row = next(r for r in table if r[0] == entry)
    row[1:3] = [words[0], " — ".join((*words, *given) if in_deck else words)]
    with (root / "deck.csv").open("w", encoding="utf-8") as stream:
        csv.writer(stream).writerows(table)
    data = json.loads((root / "inputs.json").read_bytes())
    forms = next(e for e in data["entries"] if e["identity"] == entry)["forms"]
    del forms[len(words) :]
    for form, text in zip(forms, words, strict=True):
        form["text"] = text
    source = {"source": "given-form", "reference": "row", "version": "1", "text": "Synthetic"}
    for index, text in enumerate(given):
        forms.append({**forms[0], "key": f"given-{index}", "text": text, "features": target, "role_evidence": [source]})
    if presentation:
        settings = json.loads(profile.read_bytes())
        processing = {**settings["processing"], "mode": "ordinary"}
        write(profile, {**settings, "version": 3, "production_presentation": presentation, "processing": processing})
    rebind(profile, data)
    raw = json.loads(objectives.read_bytes())
    chosen = next(f for f in raw["forms"] if f["recipe"] == recipe)
    write(objectives, {**raw, "forms": [{**chosen, "target": target, "form": "given-0" if named else None}]})
    call(
        *("adapt", "--kind", "phrase-inputs", "--profile", str(profile)),
        *("--objectives", str(objectives), "--output", str(run)),
    )
    return run


def shown(run: Path) -> dict[str, Any]:
    (card,) = call("preview", "--run", str(run))["cards"]
    return dict(card)


@pytest.mark.parametrize(
    ("target", "words", "given", "named", "answer", "rule", "role"),
    [
        (DATIVE, ("fīlia", "fīliae"), (), False, "fīliābus", "usual-abus-plural/1", "derived"),
        (VOCATIVE, ("meus", "mea", "meum"), (), False, "mī", "usual-mi-vocative/1", "derived"),
        # A form in the source wins, with the regular stem only where the regular rule builds that form.
        (
            *(DATIVE, ("fīlia", "fīliae"), ("fīliīs", "fīliābus"), True),
            *("fīliīs\nStamm/Basis: fīliā", "regular-first-declension/1", "other"),
        ),
        (DATIVE, ("dea", "deae"), ("deīs",), False, "deīs\nStamm/Basis: deā", "regular-first-declension/1", "derived"),
        (DATIVE, ("filia", "filiae"), ("filiis",), False, "filiis", None, "other"),
        (DATIVE, ("fīlia", "fīliae"), ("fīliīs", "fīliābus"), False, "fīliābus", "usual-abus-plural/1", "derived"),
        # An unusable listed form does not hide a usable one.
        (VOCATIVE, ("meus", "mea", "meum"), ("meus", "mi"), False, "mi", None, "other"),
        (DATIVE, ("fīlia", "fīliae"), ("-", "filiabus"), False, "filiabus", None, "other"),
        # Decomposed accents are the same form, and the card keeps the spelling of the source.
        (
            *(DATIVE, ("fīlia", "fīliae"), ("fīliīs", nfd("fīliīs")), False),
            *("fīliīs\nStamm/Basis: fīliā", "regular-first-declension/1", "derived"),
        ),
        (
            *(DATIVE, ("fīlia", "fīliae"), (nfd("fīliīs"), "fīliīs"), False),
            *("fīliīs\nStamm/Basis: fīliā", "regular-first-declension/1", "derived"),
        ),
        (
            *(DATIVE, ("fīlia", "fīliae"), (nfd("fīliīs"),), True),
            *(nfd("fīliīs") + "\nStamm/Basis: fīliā", "regular-first-declension/1", "other"),
        ),
        (
            *(DATIVE, (nfd("fīlia"), nfd("fīliae")), ("fīliīs",), False),
            *("fīliīs\nStamm/Basis: " + nfd("fīli") + "ā", "regular-first-declension/1", "derived"),
        ),
        (
            *(DATIVE, (nfd("fīlia"), nfd("fīliae")), ("fīliābus", nfd("fīliābus")), False),
            *("fīliābus", "usual-abus-plural/1", "derived"),
        ),
    ],
)
def test_card_says_nothing_that_its_answer_contradicts(
    tmp_path: Path,
    target: dict[str, str],
    words: tuple[str, ...],
    given: tuple[str, ...],
    named: bool,
    answer: str,
    rule: str | None,
    role: str,
) -> None:
    card = shown(run_with(tmp_path, target, *words, given=given, named=named))
    assert card["answer"] == answer
    assertions = {a["id"]: a for a in card["assertions"]}
    claim = json.loads(assertions["target"]["value"])
    assert (claim["surface"], claim["rule"], claim["source_role"]) == (answer.split("\n")[0], rule, role)
    assert ("given-form" in {e["source"] for e in assertions["target"]["evidence"]}) == (role == "other")
    assert any("§" in e["text"] for e in assertions["target"]["evidence"]) == str(rule).startswith("usual-")
    # Neither an assertion nor its evidence names the regular rule or stem for a form that this rule does not build.
    regular = "\n" in answer
    assert ("stem" in assertions, "regular-" in json.dumps(card["assertions"])) == (regular, regular)


@pytest.mark.parametrize(
    ("target", "words", "given", "named", "in_deck", "reason"),
    [
        (VOCATIVE, ("meus", "mea", "meum"), ("meus", "-"), False, True, "answer revealed by production prompt"),
        (VOCATIVE, ("meus", "mea", "meum"), ("meus", "mi"), True, True, "answer revealed by production prompt"),
        (
            *(DATIVE, ("filia", "filiae"), ("filiis",), False, False),
            "form/meaning absent from confirmed source mapping: filiis",
        ),
    ],
)
def test_given_form_that_cannot_make_a_card_is_reported_and_not_replaced(
    tmp_path: Path,
    target: dict[str, str],
    words: tuple[str, ...],
    given: tuple[str, ...],
    named: bool,
    in_deck: bool,
    reason: str,
) -> None:
    run = run_with(tmp_path, target, *words, given=given, named=named, in_deck=in_deck)
    preview = call("preview", "--run", str(run))
    assert preview["cards"] == []
    assert reason in {s["reason"] for s in preview["skipped"]}


@pytest.mark.parametrize(("given", "used"), [("filiis", [("filiis", "Parts")]), ("filiābus", [])])
def test_source_claim_names_the_field_of_a_form_that_no_rule_built(
    tmp_path: Path, given: str, used: list[tuple[str, str]]
) -> None:
    card = shown(run_with(tmp_path, DATIVE, "filia", "filiae", given=(given,), named=True, presentation="answer-only"))
    assert card["answer"] == given
    source = json.loads(next(a["value"] for a in card["assertions"] if a["id"] == "source"))
    assert [(a["text"], a["field"]) for a in source["anchors"]] == [("filia", "Lemma"), ("filiae", "Parts"), *used]


def test_listed_regular_form_keeps_its_card_without_a_source_cell(tmp_path: Path) -> None:
    card = shown(run_with(tmp_path, DATIVE, "fīlia", "fīliae", given=("fīliīs",), in_deck=False))
    assert card["answer"] == "fīliīs\nStamm/Basis: fīliā"


def test_decision_on_the_old_form_does_not_accept_the_usual_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as before:
        before.setattr(consumers, "derive_form", partial(derive_form, usual=False))
        run = run_with(tmp_path, DATIVE, "fīlia", "fīliae")
        old = shown(run)
        assert old["answer"].startswith("fīliīs")
        mandate = create(beside(tmp_path / "pipeline.json"))
        submit(run, mandate, item(request(run, old), "old"))
        first = export(run, "old.csv")
        assert first["exported"] == 1

    new = shown(run)
    assert (new["note_id"], new["card_key"]) == (old["note_id"], old["card_key"])
    assert (new["answer"], new["state"], new["reason"]) == ("fīliābus", "withheld", "projection_changed")
    second = export(run, "new.csv", "--reconcile-receipt", first["receipt_id"])
    assert second["exported"] == 0
    assert [c["note_id"] for c in second["export_receipt"]["ineligible"]] == [old["note_id"]]
    # The corrected card is accepted by its own review only.
    assert outcome(run, mandate, item(request(run, new), "new")) == [("accepted", "delegated-review/1-accepted")]
    # The note of a manual action stays out of this run; the same card can be exported from a new one.
    assert export(run, "again.csv", "--reconcile-receipt", second["receipt_id"])["exported"] == 0
