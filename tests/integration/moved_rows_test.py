"""Deck decisions follow a CSV note whose row moves, and never reach another note."""

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from cited_suggestions_test import ACCEPT, DONARE, LAUDARE, REJECT, as_version_1, check, pick, report, write_own
from claim_review_sheet_test import DARE, LEGERE, archive, export, fill
from nominal_cards_test import BY_FIELD
from skip_report_test import GUID, package
from verb_parsing_test import FIELDS, cards, cli, label, profile, record

from latinitas_cards.checkpoint import CHECKPOINT_SUFFIX

AMARE = ("amāre", "amāre, amō, amāvī, amātum")
MONERE = ("monēre", "monēre, moneō, monuī, monitum")
Row = tuple[str, tuple[str, str]]  # The ID and the verb.
ROWS: list[Row] = [("a", LEGERE), ("b", DARE), ("c", LAUDARE), ("d", MONERE)]
MOVED: dict[str, list[Row]] = {
    "insert": [("e", AMARE), *ROWS],
    "remove": ROWS[1:],
    "sort": ROWS[::-1],
}


def write(source: Path, rows: list[Row], *, ids: bool = True) -> None:
    table = [FIELDS, *((name, *verb, "Bedeutung") for name, verb in rows)]
    with source.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows(table if ids else [row[1:] for row in table])


def deck(folder: Path, rows: list[Row], *, ids: bool = True, **settings: Any) -> tuple[Path, Path]:
    """A deck whose identities are confirmed, but which has not been exported yet."""
    source, saved = folder / "source.csv", folder / "profile.json"
    write(source, rows, ids=ids)
    manifest = {} if ids else {"source_identity": {"strategy": "manifest"}}
    profile(settings.pop("parsing", {}), **manifest, **settings).save(saved)
    new = [] if ids else [option for i in range(len(rows)) for option in ("--approve-allocation", str(i))]
    cards(source, saved, "--approve-scope", *new)
    Path(f"{source}{CHECKPOINT_SUFFIX}").unlink()
    return source, saved


def statuses(source: Path, saved: Path) -> dict[tuple[str, str], str]:
    listed = json.loads(cli("claims", "list", source, "--profile", saved, "--json"))["claims"]
    return {(c["form"], c["kind"]): c["review_status"] for c in listed if c["review_status"] != "open"}


def preview(source: Path, saved: Path) -> str:
    return cli("preview", "--input", source, "--profile", saved)


def decisions_of(source: Path) -> Path:
    return Path(f"{source}.claims.json")


@pytest.mark.parametrize(
    "identity,move",
    [("field", "sort"), ("field", "remove"), ("manifest", "insert"), ("manifest", "remove"), ("stream", "sort")],
)
def test_decisions_keep_counting_after_rows_move(tmp_path: Path, identity: str, move: str) -> None:
    ids = identity != "manifest"
    source, saved = deck(tmp_path, ROWS, ids=ids)
    path = decisions_of(source)
    sheet = export(source, saved)
    fill(
        source,
        saved,
        [
            pick(sheet, "lēctum", "label") | ACCEPT,
            pick(sheet, "dedī", "label") | REJECT,
            pick(sheet, "laudāvī") | ACCEPT,
            pick(sheet, "laudāvī", "explanation") | REJECT,
        ],
    )
    write_own(source, saved, "moneō", "mone-ō")
    write_own(source, saved, "monuī", "ich mahnte", "explanation")
    decided = statuses(source, saved)
    assert sorted(decided.values()) == ["accepted"] * 4 + ["withheld"] * 2
    before = cards(source, saved, "--approve-fresh-import")
    if identity == "stream":
        said = ("--confirmed-by", "R", "--confirm")
        cli("streams", "confirm", "--input", source, "--profile", saved, "--new", "S", "--adopt-state", *said)
        path.unlink()
        Path(f"{source}{CHECKPOINT_SUFFIX}").unlink()
        (path,) = tmp_path.glob("profile.json.streams/*/claims.json")
    stored = path.read_bytes()

    write(source, MOVED[move], ids=ids)
    approved = {"insert": ("--approve-allocation", "0"), "remove": ("--approve-removal", "csv-source-000001")}
    after = cards(source, saved, *(() if ids else approved.get(move, ())))
    here = {verb[0] for _, verb in MOVED[move]}
    assert {lemma: shown for lemma, shown in after.items() if lemma != "amāre"} == {
        lemma: shown for lemma, shown in before.items() if lemma in here
    }
    kept = {key: status for key, status in decided.items() if move != "remove" or key[0] != "lēctum"}
    assert statuses(source, saved) == kept
    shown = {(row["form"], row["kind"]) for row in export(source, saved)}
    assert not shown & kept.keys()
    # Only the decision on the removed note does not count, and nothing takes its place.
    lost = decided.keys() - kept.keys()
    assert check(source, saved, exit_code=len(lost)) == ["stale"] * len(lost)
    assert [entry["role"] for entry in archive(source, saved)["entries"]] == ["perfect_passive_participle"] * len(lost)
    assert ("Stale" in preview(source, saved)) == bool(lost)
    # A repeated decision changes nothing, and none of these commands has written to the file.
    again = [pick(export(source, saved, "--all"), "dedī", "label") | REJECT]
    assert fill(source, saved, again)["recorded"] == 1 and path.read_bytes() == stored


def test_decisions_on_nouns_and_on_a_form_that_a_setting_changed_move_too(tmp_path: Path) -> None:
    """The class of a noun is evidence with a row of its own."""
    source, saved = tmp_path / "source.csv", tmp_path / "profile.json"
    rows = [
        ("a", "īnsula", "īnsula, īnsulae f.", "Insel", "Substantiv"),
        ("b", "laudāre", "laudāre, laudō, laudāvī, laudātum + Dat.", "loben", "Verb"),
        ("c", "dare", DARE[1], "geben", "Verb"),
    ]

    def save(table: Sequence[tuple[str, ...]], parsing: dict[str, Any]) -> None:
        with source.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows([(*FIELDS, "Wortart"), *table])
        profile(parsing, nominal=BY_FIELD).save(saved)

    save(rows, {})
    output = ("--output", tmp_path / "verbs.csv", "--approve-fresh-nominal-import")
    cli("generate", "--input", source, "--profile", saved, *output, "--approve-scope")
    record(source, saved, {"īnsulae": "withheld", "laudātum + Dat.": "withheld"})
    write_own(source, saved, "īnsula", "der Insel", "explanation")
    recorded = [entry["base_fingerprint"] for entry in json.loads(decisions_of(source).read_text())["decisions"]]
    save([*rows[1:], rows[0]], {"usage_notes": "usage-notes/1"})
    assert statuses(source, saved) == {
        ("īnsulae", "label"): "withheld",
        ("īnsula", "explanation"): "accepted",
        ("laudātum", "label"): "rejected_before_separation",
    }
    assert check(source, saved) == [] and archive(source, saved)["entries"] == []
    # The review data of the cards names each decision by the fingerprint of the present row.
    cli("generate", "--input", source, "--profile", saved, *output)
    assert not any(fingerprint in (tmp_path / "verbs.csv").read_text() for fingerprint in recorded)

    # A note of another class does not take over the decisions of the one that had its ID.
    save([("b", "dōnum", "dōnum, dōnī n.", "Gabe", "Substantiv"), ("a", *LEGERE, "lesen", "Verb")], {})
    listed = archive(source, saved)["entries"]
    assert len(listed) == 3 and all("its word class" in entry["note"] for entry in listed)


SAME = ("legere", LEGERE[1])


@pytest.mark.parametrize(
    "rows,counting,reason",
    [
        ([("b", LEGERE), ("a", DARE)], 0, "The text of that note, now row 3, or a setting"),
        ([("x", SAME), ("b", DARE)], 1, "No note has this identity now"),
        ([("b", DARE), ("a", ("legere", "legere, legō, lēgī"))], 1, "skipped now (unmarked_omission, row 3)"),
    ],
    ids=["swapped", "replaced", "skipped"],
)
def test_a_decision_never_counts_for_another_note(tmp_path: Path, rows: list[Row], counting: int, reason: str) -> None:
    source, saved = deck(tmp_path, [("a", LEGERE), ("b", DARE)])
    record(source, saved, {"lēctum": "accepted", "dedī": "withheld"})
    stored = decisions_of(source).read_bytes()
    write(source, rows)
    assert statuses(source, saved) == ({("dedī", "label"): "withheld"} if counting else {})
    assert reason in preview(source, saved).replace("\n", "")
    assert check(source, saved, exit_code=1) == ["stale"] * (2 - counting)
    entry = archive(source, saved)["entries"][0]
    assert (entry["role"], entry["kind"], entry["recorded_row"]) == ("perfect_passive_participle", "label", 2)
    assert reason in entry["note"]
    assert decisions_of(source).read_bytes() == stored


def test_a_package_with_other_note_ids_says_why_its_decisions_are_stale(tmp_path: Path) -> None:
    notes = [("a", "Verb", *LEGERE), ("b", "Verb", *DARE)]
    source, saved = package(tmp_path, notes, profile({}, **GUID))
    record(source, saved, {"lēctum": "withheld"})
    package(tmp_path, notes[::-1], profile({}, **GUID))
    assert statuses(source, saved) == {}
    (entry,) = archive(source, saved)["entries"]
    assert (entry["location"], entry["recorded_row"]) == ("note 3", None)
    assert "The text or the Anki note ID of that note, now note 3," in entry["note"]


def test_the_reason_is_not_a_filter_that_archiving_ignores(tmp_path: Path) -> None:
    kept, left_out = ("a", "Verb", *LEGERE), ("b", "Alt", *DARE)
    source, saved = package(tmp_path, [kept, left_out], profile({}, **GUID))
    record(source, saved, {"dedī": "withheld"})
    changed = ("b", "Alt", "dare", DARE[1].replace("datum", "datus"))
    package(tmp_path, [kept, changed], profile({}, **GUID, include_source_tag="Verb"))
    (entry,) = archive(source, saved)["entries"]
    assert entry["location"] == "note 3" and "of that note, now note 3," in entry["note"]
    assert "skipped now" not in entry["note"]


def test_an_id_that_is_used_twice_stops_every_command(tmp_path: Path) -> None:
    source, saved = deck(tmp_path, [("a", LEGERE), ("b", DARE)])
    record(source, saved, {"lēctum": "accepted"})
    stored = decisions_of(source).read_bytes()
    write(source, [("a", DARE), ("a", LEGERE)])
    for command in (("claims", "list", source), ("claims", "archive-stale", source, "--all")):
        assert "duplicate stable identities" in cli(*command, "--profile", saved, exit_code=1)
    assert "duplicate stable identities" in cli("preview", "--input", source, "--profile", saved, exit_code=2)
    assert decisions_of(source).read_bytes() == stored


def test_notes_with_the_same_text_keep_their_own_decisions(tmp_path: Path) -> None:
    source, saved = deck(tmp_path, [("a", SAME), ("b", SAME)])
    first, second = (row for row in export(source, saved) if (row["form"], row["kind"]) == ("lēctum", "label"))
    fill(source, saved, [first | ACCEPT, second | REJECT])

    def status_by_row() -> dict[str, str]:
        rows = [row for row in export(source, saved, "--all") if (row["form"], row["kind"]) == ("lēctum", "label")]
        return {row["location"]: row["status"] for row in rows}

    write(source, [("b", SAME), ("a", SAME)])
    assert status_by_row() == {"row 2": "withheld", "row 3": "accepted"}
    # The first note is gone, and the other one stands where it was.
    write(source, [("b", SAME)])
    assert status_by_row() == {"row 2": "withheld"}


def test_the_identity_file_never_guesses_between_rows_with_the_same_text(tmp_path: Path) -> None:
    source, saved = deck(tmp_path, [("", LEGERE), ("", DARE)], ids=False)
    record(source, saved, {"lēctum": "withheld", "dedī": "withheld"})
    write(source, [("", DARE), ("", LEGERE), ("", LEGERE)], ids=False)
    assert statuses(source, saved) == {("dedī", "label"): "withheld"}
    assert "its row waits for an identity decision" in preview(source, saved).replace("\n", " ")
    refused = cli("claims", "archive-stale", source, "--profile", saved, "--all", exit_code=1)
    assert "Some rows wait for an identity decision" in refused
    write(source, [("", DARE), ("", LEGERE)], ids=False)
    assert statuses(source, saved) == {("dedī", "label"): "withheld", ("lēctum", "label"): "withheld"}


def test_nothing_counts_after_the_identity_file_is_lost(tmp_path: Path) -> None:
    source, saved = deck(tmp_path, [("", LEGERE), ("", DARE)], ids=False)
    record(source, saved, {"lēctum": "accepted", "dedī": "withheld"})
    Path(f"{source}.latinitas.json").unlink()
    again = ("--approve-allocation", "0", "--approve-allocation", "1", "--approve-fresh-import")
    cards(source, saved, "--approve-scope", *again)
    assert statuses(source, saved) == {}
    listed = archive(source, saved)["entries"]
    assert [entry["location"] for entry in listed] == [None, None]
    assert all("No note has this identity now" in entry["note"] for entry in listed)


def test_a_rejected_suggestion_does_not_return_with_a_changed_text(tmp_path: Path) -> None:
    source, saved = deck(tmp_path, [("a", LAUDARE), ("b", DONARE), ("c", LAUDARE)])
    sheet = [row for row in export(source, saved) if row["location"] == "row 2"]
    rejected = [pick(sheet, "laudāvī"), pick(sheet, "laudāvī", "explanation"), pick(sheet, "laudāvī", "label")]
    fill(source, saved, [row | REJECT for row in rejected] + [pick(sheet, "laudāre") | ACCEPT])
    changed = ("laudāre", LAUDARE[1].replace("tum", "tus"))
    write(source, [("b", DONARE), ("a", changed), ("c", LAUDARE)])

    def shown(form: str, kind: str = "segmentation") -> tuple[str, str]:
        rows = [row for row in export(source, saved, "--all") if row["location"] == "row 3"]
        row = pick(rows, form, kind)
        return row["status"], row["proposed_value"]

    assert shown("laudāvī") == shown("laudāvī", "explanation") == ("open", "")
    assert shown("laudāre") == ("open", "laudā- | -re")  # The old acceptance does not count either.
    # As before, the rejected role gets its cards back, and reports count the rejections.
    assert shown("laudāvī", "label")[0] == "open"
    found = report(source, saved)
    assert found["stale_rejections"] == 3 and found["suggested"] == {"segmentation": 8, "explanation": 8}
    (reason,) = found["without_suggestion"]
    assert (reason["location"], reason["code"]) == ("row 3", "earlier_decision") and "--entry" in reason["message"]

    listed = archive(source, saved)["entries"]
    assert [(e["location"], e["role"], e["kind"], e["status"]) for e in listed] == [
        ("row 3", "perfect_1s", "segmentation", "withheld"),
        ("row 3", "perfect_1s", "explanation", "withheld"),
        ("row 3", "perfect_1s", "label", "withheld"),
        ("row 3", "present_infinitive", "segmentation", "accepted"),
    ]
    # Deciding again ends the wait for one claim, and archiving the rejection brings the other suggestion back.
    split = pick([row for row in export(source, saved) if row["location"] == "row 3"], "laudāvī")
    fill(source, saved, [split | REJECT])
    archive(source, saved, "--entry", listed[1]["entry_sha256"])
    assert shown("laudāvī") == ("withheld", "") and shown("laudāvī", "explanation")[1].startswith("laudā- ist")


def test_earlier_entries_stay_as_they_are_and_a_rejection_wins(tmp_path: Path) -> None:
    rows = [("a", LEGERE), ("b", DARE), ("c", MONERE)]
    source, saved = deck(tmp_path, rows)
    path = decisions_of(source)
    record(source, saved, {"lēctum": "withheld", "dedī": "withheld"})
    old = as_version_1(path)
    before = path.read_bytes()
    write(source, rows[::-1])
    # Only the middle row is where it was. The file does not say what the other entry was about.
    assert statuses(source, saved) == {("dedī", "label"): "withheld"}
    (entry,) = archive(source, saved)["entries"]
    assert (entry["identity"], entry["role"], entry["recorded_row"]) == (None, None, None)
    assert "recorded without its note" in entry["note"] and "recorded without its note" in preview(source, saved)
    assert path.read_bytes() == before

    record(source, saved, {"lēctum": "accepted"})
    stored = json.loads(path.read_text())
    assert stored["version"] == 4 and stored["decisions"][:2] == old
    assert stored["decisions"][2]["claim"]["row"] == 4
    assert label(source, saved, "lēctum")["review_status"] == "accepted"
    # In the old order both entries name the claim, and the newer acceptance does not lift the rejection.
    write(source, rows)
    assert label(source, saved, "lēctum")["review_status"] == "withheld"
    assert [entry["counts"] for entry in archive(source, saved)["entries"]] == [True, False]


def test_the_first_new_decision_keeps_an_archive(tmp_path: Path) -> None:
    source, saved = deck(tmp_path, [("a", LEGERE), ("b", DARE), ("c", MONERE)])
    path = decisions_of(source)
    record(source, saved, {"lēctum": "accepted", "monuī": "accepted", "dedī": "withheld"})
    old = as_version_1(path)
    write(source, [("c", MONERE), ("b", DARE), ("a", LEGERE)])
    for entry in archive(source, saved)["entries"]:
        archive(source, saved, "--entry", entry["entry_sha256"])
    archived = json.loads(path.read_text())
    assert archived["version"] == 3 and [each["entry"] for each in archived["archived"]] == old[:2]
    record(source, saved, {"lēctum": "accepted"})
    stored = json.loads(path.read_text())
    assert stored["version"] == 4 and stored["decisions"][0] == archived["decisions"][0]
    assert (stored["archived"], stored["previous_file"]) == (archived["archived"], archived["previous_file"])
    # A program that does not know the claims of a file must not read it as if nothing were missing.
    for version in (1, 3):
        path.write_text(json.dumps(stored | {"version": version}))
        assert "claim" in cli("claims", "list", source, "--profile", saved, exit_code=1)


def test_a_moved_rejection_that_returns_waits_for_the_checkpoint_review(tmp_path: Path) -> None:
    source, saved = deck(tmp_path, [("a", LEGERE), ("b", DARE)])
    record(source, saved, {"dedī": "withheld"})
    changed = ("dare", DARE[1].replace("datum", "datus"))
    write(source, [("b", changed), ("a", LEGERE)])
    assert "CompletionPerfect" in cards(source, saved, "--approve-fresh-import")["dare"]
    write(source, [("b", DARE), ("a", LEGERE)])
    assert set(cards(source, saved)) == {"legere"}
