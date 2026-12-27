"""Cited splits and explanations from the review sheet to the cards, and what earlier decisions do to them."""

import fcntl
import json
import unicodedata
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from claim_review_sheet_test import archive, export, fill
from skip_report_test import GUID, package
from verb_parsing_test import cards, claims, cli, profile, write_deck

from latinitas_cards import cited_morphology as rule
from latinitas_cards import claim_archive, latin_library, review_adapters, review_inspection
from latinitas_cards.checkpoint import CHECKPOINT_SUFFIX
from latinitas_cards.claim_review import Evidence
from latinitas_cards.commands import claims as commands

LAUDARE = ("laudāre", "laudāre, laudō, laudāvī, laudātum")
DONARE = ("dōnāre", "dōnāre, dōnō, dōnāvī, dōnātum")
AMBULARE = ("ambulāre", "ambulāre, ambulō, ambulāvī, ambulātum")
SPLIT = "laudā- | -v- | -ī"
EXPLANATION = "laudā- ist der Stamm, -v- das Perfektzeichen, -ī die Endung der 1. Person Singular."
ACCEPT = {"decision": "accept", "reviewer": "R"}
REJECT = {"decision": "reject", "reviewer": "R"}
Row = dict[str, Any]  # A row of the sheet, or a claim that the program lists.


@pytest.fixture(autouse=True)
def fresh_references() -> Iterator[None]:
    yield
    rule._grammar.cache_clear()


@contextmanager
def before_suggestions() -> Iterator[None]:
    """The program as it was before it suggested anything."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(review_adapters, "cited_morphology", lambda *_: rule.CitedMorphology())
        yield


def deck(folder: Path, *rows: tuple[str, str], **settings: Any) -> tuple[Path, Path]:
    source, saved = write_deck(folder, list(rows), settings)
    cards(source, saved, "--approve-scope")
    return source, saved


def pick(rows: list[Row], form: str, kind: str = "segmentation") -> Row:
    (row,) = [row for row in rows if (row["form"], row["kind"]) == (form, kind)]
    return row


def state(source: Path, saved: Path, form: str, kind: str = "segmentation") -> tuple[str, str | None]:
    claim = pick(claims(source, saved), form, kind)
    return claim["review_status"], claim["value"]


def write_own(source: Path, saved: Path, form: str, value: str, kind: str = "segmentation") -> None:
    evidence = source.with_name("evidence.json")
    evidence.write_text(json.dumps([{"source": "a", "reference": "b", "version": "1", "text": "c"}]))
    claim = pick(claims(source, saved), form, kind)
    decision = ("--status", "accepted", "--reviewer", "R", "--reason", "x", "--value", value, "--evidence", evidence)
    cli("claims", "record", source, "--profile", saved, "--fingerprint", claim["fingerprint"], *decision)


def report(source: Path, saved: Path) -> dict[str, Any]:
    sheet = source.with_name("report.csv")
    sheet.unlink(missing_ok=True)
    result: dict[str, Any] = json.loads(
        cli("claims", "export-review", source, "--profile", saved, "--out", sheet, "--json")
    )
    return result


def check(source: Path, saved: Path, exit_code: int = 0) -> list[str]:
    output = json.loads(cli("claims", "inspect", source, "--profile", saved, "--check", "--json", exit_code=exit_code))
    return [each["code"] for each in output["diagnostics"]]


def change_table(monkeypatch: pytest.MonkeyPatch, folder: Path, change: Callable[[str], str]) -> None:
    changed = folder / f"verbs-{len(list(folder.glob('verbs-*')))}.tsv"  # A table is read once per path.
    changed.write_text(change(rule.VERB_TABLE.read_text(encoding="utf-8")), encoding="utf-8")
    monkeypatch.setattr(rule, "VERB_TABLE", changed)


def test_only_an_accepted_suggestion_reaches_a_card(tmp_path: Path) -> None:
    source, saved = deck(tmp_path, LAUDARE, AMBULARE)
    exported = source.with_name("cards.csv")
    before = exported.read_bytes()
    sheet = export(source, saved)
    split, explanation = (pick(sheet, "laudāvī", kind) for kind in ("segmentation", "explanation"))
    assert (split["proposed_value"], explanation["proposed_value"]) == (SPLIT, EXPLANATION)
    assert (split["acceptable"], split["status"], split["decision"]) == ("yes", "open", "")
    assert "laudo, āvi, ātum, 1, v. a. (entry n26064)" in split["evidence"] and "§118" in split["evidence"]
    suggested = {(row["form"], row["kind"]) for row in sheet if row["proposed_value"] and row["kind"] != "label"}
    kinds = ("segmentation", "explanation")
    assert suggested == {(form, kind) for form in ("laudāre", "laudāvī", "laudātum") for kind in kinds}
    cards(source, saved)
    assert exported.read_bytes() == before

    participle = pick(sheet, "laudātum")
    assert fill(source, saved, [split | ACCEPT, explanation | REJECT, participle | ACCEPT])["recorded"] == 3
    shown = cards(source, saved)
    answer = shown["laudāre"]["RecognitionPerfect"][1]
    assert SPLIT in answer and EXPLANATION not in answer
    # An accepted split does not confirm the role, so the participle gets no card and shows no split.
    assert "RecognitionPPP" not in shown["laudāre"] and "-t-" not in answer
    assert not any("| -v-" in text for card in shown["ambulāre"].values() for text in card)
    assert check(source, saved) == []

    fill(source, saved, [pick(sheet, "laudātum", "label") | ACCEPT])
    assert "laudā- | -t- | -um" in cards(source, saved)["laudāre"]["RecognitionPPP"][1]


def test_each_verb_without_a_suggestion_is_reported_with_a_reason(tmp_path: Path) -> None:
    rows = [
        LAUDARE,
        AMBULARE,
        ("domāre", "domāre, domō, domuī, domitum"),
        ("laudare", "laudāre, laudō, laudavi, laudātum"),
    ]
    source, saved = deck(tmp_path, *rows)
    found = report(source, saved)
    assert found["suggested"] == {"segmentation": 3, "explanation": 3}
    assert [(each["location"], each["lemma"], each["code"]) for each in found["without_suggestion"]] == [
        ("row 3", "ambulāre", "not_in_table"),
        ("row 4", "domāre", "irregular"),
        ("row 5", "laudare", "long_marks_missing"),
    ]
    assert "no translations of single Latin forms" in found["translations"]
    text = cli("claims", "export-review", source, "--profile", saved, "--out", tmp_path / "text.csv")
    assert "row 5, laudare (long_marks_missing): Long marks are missing in laudavi. Regular endings: -āvī." in text


def test_the_text_report_counts_suggestions_and_names_the_first_verbs(tmp_path: Path) -> None:
    source, saved = deck(tmp_path, LAUDARE, *[AMBULARE] * 22)
    rows = [row for row in export(source, saved) if row["location"] == "row 3"]
    fill(source, saved, [row | REJECT for row in rows if row["kind"] in ("segmentation", "explanation")])
    text = cli("claims", "export-review", source, "--profile", saved, "--out", tmp_path / "text.csv")
    assert "3 splits, 3 explanations" in text and "with only some: 21" in text and "and 1 more" in text
    assert text.count("ambulāre (not_in_table)") == 20 and "row 3," not in text
    assert "archive-stale" not in text and "Nouns" not in text


def test_a_rejected_suggestion_of_a_note_that_is_refused_now_is_not_stale(tmp_path: Path) -> None:
    source, saved = deck(tmp_path, ("laudāre", "laudāre, laudō, laudāvī, laudātum (a (b) c)"))
    fill(source, saved, [pick(export(source, saved), "laudāvī") | REJECT])
    profile({"usage_notes": "usage-notes/1"}).save(saved)
    assert claims(source, saved) == [] and archive(source, saved)["entries"] == []


def test_decisions_and_sheets_from_before_the_suggestions_keep_their_effect(tmp_path: Path) -> None:
    source, saved = deck(tmp_path, LAUDARE, DONARE)
    with before_suggestions():
        old = export(source, saved)
        write_own(source, saved, "laudāvī", "laudāv-ī")
        fill(source, saved, [pick(old, "laudāvī", "explanation") | REJECT, pick(old, "laudātum", "label") | ACCEPT])
        shown = cards(source, saved)
        files = [source.with_name("cards.csv"), Path(f"{source}{CHECKPOINT_SUFFIX}"), Path(f"{source}.claims.json")]
        before = [path.read_bytes() for path in files]
    assert cards(source, saved) == shown and [path.read_bytes() for path in files] == before
    assert check(source, saved) == []
    assert state(source, saved, "laudāvī") == ("accepted", "laudāv-ī")
    assert state(source, saved, "laudāvī", "explanation") == ("withheld", None)
    assert state(source, saved, "laudātum") == ("open", "laudā- | -t- | -um")

    # A sheet from before the change still imports, and a rejection in it keeps the suggestion away.
    rows = [row for row in old if row["lemma"] == "dōnāre"]
    pick(rows, "dōnāvī").update(REJECT)
    pick(rows, "dōnātum", "label").update(ACCEPT)
    assert fill(source, saved, rows)["recorded"] == 2
    assert state(source, saved, "dōnāvī") == ("withheld", None)
    assert state(source, saved, "dōnātum") == ("open", "dōnā- | -t- | -um")
    # It cannot replace a decision on a suggestion that it did not show.
    fill(source, saved, [pick(export(source, saved), "dōnātum") | ACCEPT])
    refused = fill(source, saved, [pick(old, "dōnātum") | REJECT], exit_code=1)
    assert [each["code"] for each in refused["diagnostics"]] == ["stale_or_unknown_fingerprint"]


def test_a_rejected_suggestion_wins_over_an_acceptance_of_the_empty_claim(tmp_path: Path) -> None:
    source, saved = deck(tmp_path, LAUDARE)
    fill(source, saved, [pick(export(source, saved), "laudāvī") | REJECT])
    with before_suggestions():
        write_own(source, saved, "laudāvī", SPLIT)
    assert state(source, saved, "laudāvī")[0] == "withheld"
    assert SPLIT not in cards(source, saved)["laudāre"]["RecognitionPerfect"][1]
    (listed,) = archive(source, saved)["entries"]
    assert (listed["why"], listed["status"], listed["value"]) == ("stale", "accepted", SPLIT)


def test_a_changed_table_row_affects_only_its_verb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, saved = deck(tmp_path, LAUDARE, DONARE)
    old = export(source, saved)
    decided = [pick(old, "laudāvī") | ACCEPT, pick(old, "laudāvī", "explanation") | REJECT]
    fill(source, saved, [*decided, pick(old, "dōnāvī") | ACCEPT, pick(old, "laudātum", "label") | ACCEPT])
    before = cards(source, saved)
    change_table(monkeypatch, tmp_path, lambda text: text.replace("\tlaudo\tv. a.", "\tlaudo\tv. n. and a."))
    assert check(source, saved, exit_code=1) == ["stale", "stale"]
    assert state(source, saved, "laudāvī") == ("open", SPLIT)
    assert state(source, saved, "dōnāvī") == ("accepted", "dōnā- | -v- | -ī")
    assert state(source, saved, "laudātum", "label")[0] == "accepted"
    after = cards(source, saved)
    assert after["dōnāre"] == before["dōnāre"] and SPLIT not in after["laudāre"]["RecognitionPerfect"][1]
    # Nobody accepts the changed suggestion with a sheet that shows the old one.
    refused = fill(source, saved, [pick(old, "laudātum") | ACCEPT], exit_code=1)
    assert [each["code"] for each in refused["diagnostics"]] == ["stale_or_unknown_fingerprint"]
    assert report(source, saved)["stale_rejections"] == 1

    change_table(monkeypatch, tmp_path, lambda text: text.replace("n26064\tlaudo\tv. n. and a.\n", ""))
    assert state(source, saved, "laudāvī") == ("open", None)
    assert [each["code"] for each in report(source, saved)["without_suggestion"]] == ["not_in_table"]


def test_a_changed_grammar_section_affects_only_what_cites_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, saved = deck(tmp_path, LAUDARE)
    sheet = export(source, saved)
    fill(source, saved, [pick(sheet, form) | ACCEPT for form in ("laudāre", "laudāvī")])
    original = latin_library.bennett_sections

    def edited(*sections: int) -> tuple[Evidence, ...]:
        found = zip(sections, original(*sections), strict=True)
        return tuple(replace(each, text=f"{each.text} x") if section == 118 else each for section, each in found)

    monkeypatch.setattr(latin_library, "bennett_sections", edited)
    rule._grammar.cache_clear()
    assert check(source, saved, exit_code=1) == ["stale"]
    assert state(source, saved, "laudāre")[0] == "accepted" and state(source, saved, "laudāvī")[0] == "open"


@pytest.mark.parametrize(
    "kind,value",
    [
        ("segmentation", "laudā + v + ī (Perfektstamm laudāv-)"),
        ("segmentation", "laudā-v-"),
        ("explanation", unicodedata.normalize("NFD", "Perfekt zu LAUDŌ̆")),
    ],
    ids=["split", "stem", "explanation"],
)
def test_a_stale_value_of_your_own_holds_the_suggestion_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, value: str
) -> None:
    source, saved = deck(tmp_path, LAUDARE, DONARE)
    write_own(source, saved, "laudāvī", value, kind)
    assert state(source, saved, "laudāvī", kind) == ("accepted", value)
    change_table(monkeypatch, tmp_path, lambda text: text.replace("\tlaudo\tv. a.", "\tlaudo\tv. n. and a."))
    assert state(source, saved, "laudāvī", kind) == ("open", None)
    assert state(source, saved, "dōnāvī", kind)[1] is not None
    (reason,) = report(source, saved)["without_suggestion"]
    assert (reason["lemma"], reason["code"]) == ("laudāre", "earlier_decision")
    text = cli("claims", "export-review", source, "--profile", saved, "--out", tmp_path / "text.csv")
    assert f"claims archive-stale {source} --profile {saved}" in text.replace("\n", "")
    (listed,) = archive(source, saved)["entries"]
    archive(source, saved, "--entry", listed["entry_sha256"])
    assert state(source, saved, "laudāvī", kind)[1] is not None and check(source, saved) == []


def test_a_decision_on_an_earlier_reading_of_a_form_holds_the_suggestion_back(tmp_path: Path) -> None:
    source, saved = deck(tmp_path, ("laudāre", "laudāre, laudō, laudāvī, laudātum + Dat."))
    fill(source, saved, [pick(export(source, saved), "laudātum + Dat.") | REJECT])
    plain = saved.read_bytes()
    profile({"usage_notes": "usage-notes/1"}).save(saved)
    assert report(source, saved)["without_suggestion"] == []  # A rejection that still counts needs no reason.
    saved.write_bytes(plain)
    write_own(source, saved, "laudātum + Dat.", "eigener Text", "explanation")
    profile({"usage_notes": "usage-notes/1"}).save(saved)
    assert state(source, saved, "laudātum") == ("rejected_before_separation", None)
    assert state(source, saved, "laudātum", "explanation") == ("open", None)
    assert state(source, saved, "laudāvī") == ("open", SPLIT)
    assert [each["code"] for each in report(source, saved)["without_suggestion"]] == ["earlier_decision"]


def test_a_stale_text_about_another_word_holds_nothing_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, saved = deck(tmp_path, LAUDARE, ("fōrmāre", "fōrmāre, fōrmō, fōrmāvī, fōrmātum"))
    write_own(source, saved, "laudāvī", "laudāvī ist formal ein v-Perfekt.", "explanation")
    change_table(monkeypatch, tmp_path, lambda text: text.replace("\tlaudo\tv. a.", "\tlaudo\tv. n. and a."))
    assert [each["lemma"] for each in report(source, saved)["without_suggestion"]] == ["laudāre"]


@pytest.mark.parametrize(
    "participle,before,after",
    [
        ("laudātum", {}, {"usage_notes": "usage-notes/1", "compound_pipes": True}),
        ("laudātum (laudāta)", {}, {"usage_notes": "usage-notes/1"}),
        ("laudātum + Dat.", {"usage_notes": "usage-notes/1"}, {}),
        ("lau|dātum", {"compound_pipes": True}, {}),
        ("lau|dātum", {"compound_pipes": True}, {"pipe_alternatives": True}),
    ],
)
def test_decisions_on_suggestions_survive_other_settings(
    tmp_path: Path, participle: str, before: dict[str, Any], after: dict[str, Any]
) -> None:
    verb = ("laudāre", f"laudāre, laudō, laudāvī, {participle}")
    source, saved = package(tmp_path, [("n1", "Verb", *verb)], profile(before, **GUID))
    sheet = export(source, saved)
    fill(source, saved, [pick(sheet, "laudāvī") | ACCEPT, pick(sheet, "laudāvī", "explanation") | REJECT])
    write_own(source, saved, "laudāre", "laudā-re")
    changed = {"target_deck": "Eigenes Deck", "tags": ["neu"]}
    profile(after, **GUID, **changed).save(saved)
    assert state(source, saved, "laudāvī") == ("accepted", SPLIT)
    assert state(source, saved, "laudāvī", "explanation")[0] == "withheld"
    assert state(source, saved, "laudāre") == ("accepted", "laudā-re")
    assert check(source, saved) == [] and archive(source, saved)["entries"] == []
    # A setting that hides the suggestions keeps the decided ones only, but a sheet from before still imports.
    offered = pick(claims(source, saved), "laudāre", "explanation")["value"]
    assert (offered is None) == (participle != "laudātum")
    assert fill(source, saved, [pick(sheet, "laudāre", "explanation") | ACCEPT])["accepted"] == 1
    assert state(source, saved, "laudāre", "explanation")[0] == "accepted" and check(source, saved) == []


def test_a_decision_on_the_current_form_wins_over_an_earlier_rejection(tmp_path: Path) -> None:
    source, saved = deck(tmp_path, ("laudāre", "laudāre, laudō, laudāvī, laudātum + Dat."))
    notes = profile({"usage_notes": "usage-notes/1"})
    plain = saved.read_bytes()
    notes.save(saved)
    fill(source, saved, [pick(export(source, saved), "laudātum") | ACCEPT])
    saved.write_bytes(plain)
    fill(source, saved, [pick(export(source, saved), "laudātum + Dat.") | REJECT])
    notes.save(saved)
    assert state(source, saved, "laudātum") == ("accepted", "laudā- | -t- | -um") and check(source, saved) == []


@pytest.mark.parametrize("empty", ["accepted", "withheld"])
def test_a_decision_that_would_not_count_is_refused(tmp_path: Path, empty: str) -> None:
    """Both the empty claim and its suggestion are decided, for example by two versions of the program."""
    source, saved = deck(tmp_path, LAUDARE)
    fill(source, saved, [pick(export(source, saved), "laudāvī") | REJECT])
    with before_suggestions():
        if empty == "accepted":
            write_own(source, saved, "laudāvī", "V1")
        else:
            fill(source, saved, [pick(export(source, saved), "laudāvī") | REJECT])
    decisions = Path(f"{source}.claims.json")
    stored = decisions.read_bytes()
    with pytest.raises(AssertionError, match="archive-stale"):
        write_own(source, saved, "laudāvī", "V2")
    batch = tmp_path / "batch.json"
    batch.write_text(json.dumps([{"fingerprint": ["x"], "status": "accepted"}]))
    assert '"invalid"' in cli("claims", "record", source, "--profile", saved, "--batch", batch, exit_code=1)
    assert decisions.read_bytes() == stored
    (listed,) = archive(source, saved)["entries"]
    archive(source, saved, "--entry", listed["entry_sha256"])
    write_own(source, saved, "laudāvī", "V2")
    assert state(source, saved, "laudāvī") == ("accepted", "V2") and check(source, saved) == []


@pytest.mark.parametrize("damage", ["conflict", "binding"])
def test_stored_entries_that_do_not_count_are_reported(tmp_path: Path, damage: str) -> None:
    source, saved = deck(tmp_path, LAUDARE)
    with before_suggestions():
        write_own(source, saved, "laudāvī", "V1")
    decisions = Path(f"{source}.claims.json")
    content = json.loads(decisions.read_text())
    (entry,) = content["decisions"]
    if damage == "conflict":
        with before_suggestions():
            decisions.unlink()
            write_own(source, saved, "laudāvī", "V2")
        other = json.loads(decisions.read_text())["decisions"][0]
        content["decisions"].append(other)
    else:
        entry["value"] = "V2"
    decisions.write_text(json.dumps(content))
    assert state(source, saved, "laudāvī") == ("open", None)
    assert [each["code"] for each in report(source, saved)["without_suggestion"]] == ["earlier_decision"]
    # They do not hide a decision on the suggestion that counts, or refuse a new one.
    decisions.unlink()
    fill(source, saved, [pick(export(source, saved), "laudāvī") | REJECT])
    content["decisions"] += json.loads(decisions.read_text())["decisions"]
    decisions.write_text(json.dumps(content))
    assert state(source, saved, "laudāvī") == ("withheld", SPLIT)
    write_own(source, saved, "laudāvī", "V3")
    assert state(source, saved, "laudāvī") == ("accepted", "V3")


def test_the_claims_are_read_under_the_lock_of_the_decision_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, saved = deck(tmp_path, LAUDARE)
    read = review_adapters.principal_review
    held: list[bool] = []

    def watched(*args: Any, **options: Any) -> Any:
        with Path(f"{source}.claims.json.lock").open("a+b") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                held.append(True)
            else:
                held.append(False)
        return read(*args, **options)

    row = pick(export(source, saved), "laudāvī")
    for module in (commands, review_inspection, claim_archive):
        monkeypatch.setattr(module, "principal_review", watched)
    fill(source, saved, [row | ACCEPT])
    assert held == [True]
    write_own(source, saved, "laudāvī", "V1", "explanation")
    assert held[-1]
    archive(source, saved, "--all")
    assert held[-2:] == [True, True]


def test_a_decision_on_a_hidden_empty_claim_is_not_archived(tmp_path: Path) -> None:
    settings = {**GUID, "target_deck": "Eigenes Deck", "include_source_tag": "Verb"}
    source, saved = package(tmp_path, [("n1", "Verb", *LAUDARE)], profile({}, **settings))
    with before_suggestions():
        listed = claims(source, saved)
    # v0.5.0 stored this fingerprint, which contains the deck name and the filter.
    stored = pick(listed, "laudāvī")["fingerprint"]
    decision = {"claim_fingerprint": stored, "status": "withheld", "reviewer": "R", "reason": "x"}
    entries = {"version": 1, "decisions": [{"base_fingerprint": stored, "decision": decision}]}
    Path(f"{source}.claims.json").write_text(json.dumps(entries))
    assert state(source, saved, "laudāvī") == ("withheld", None)
    package(tmp_path, [("n1", "Alt", *LAUDARE)], profile({}, **settings))
    assert claims(source, saved) == [] and archive(source, saved)["entries"] == []
