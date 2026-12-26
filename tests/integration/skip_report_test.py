"""The note-level skip report: one row per source note, with equal totals as JSON, table and CSV.

The verb rows come from the approved v0.5.1 examples. They are reconstructed, not the learner's originals.
"""

import csv
import hashlib
import io
import json
import re
import sqlite3
import zipfile
from collections import Counter
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from latinitas_cards.cli import app
from latinitas_cards.profile import DeckProfile
from latinitas_cards.skip_report import escape_cell, unescape_cell

CONTRACT = Path(__file__).resolve().parents[2] / "docs/examples/v0.5.1-contracts"
BASE: dict[str, Any] = json.loads((CONTRACT / "profile-settings.json").read_text())["base"]
CASES: dict[str, Any] = json.loads((CONTRACT / "parsing-cases.json").read_text())
EXAMPLE: dict[str, Any] = json.loads((CONTRACT / "skip-report.json").read_text())
ALL_ON = {"usage_notes": "usage-notes/1", "compound_pipes": True, "deponent_layouts": True}
NOMINAL: dict[str, Any] = json.loads((CONTRACT / "profile-settings.json").read_text())["all_new_settings"]["nominal"]
FIELDS = ("Latein", "Konstruktion_Hinweise", "Deutsch")
GUID: dict[str, Any] = {"source_identity": {"strategy": "note_guid"}}
AMARE = ("amāre", "amāre, amō, amāvī, amātum")
# Without usage notes, ``trailing_poet_hint`` refuses this entry, because the first break is inside parentheses.
UNREADABLE = ("dare", "dare, dō, dedī (<br>Perf.)<div>x</div>, datum")

Note = tuple[str, str, str, str]  # GUID, tags, lexical field, principal parts


def profile(settings: dict[str, Any] = ALL_ON, **changes: Any) -> DeckProfile:
    values = {**BASE, "principal_parts": {**BASE["principal_parts"], **settings}, **changes}
    return DeckProfile.from_mapping(values)


def package(folder: Path, notes: Sequence[Note], deck: DeckProfile | None = None) -> tuple[Path, Path]:
    """A package in which note ``k`` stands where the example has ``row k``."""
    source, saved, database = folder / "deck.apkg", folder / "profile.json", folder / "collection.anki2"
    models = {"1": (BASE["note_type"], FIELDS), "2": ("Grammatik", ("Latein", "Regel", "Beispiel"))}
    with closing(sqlite3.connect(database)) as con, con:
        con.execute("CREATE TABLE col (id INTEGER PRIMARY KEY, models TEXT)")
        con.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, guid TEXT, mid INTEGER, tags TEXT, flds TEXT)")
        con.execute(
            "INSERT INTO col VALUES (1, ?)",
            (
                json.dumps(
                    {
                        key: {"name": name, "flds": [{"name": f} for f in fields]}
                        for key, (name, fields) in models.items()
                    }
                ),
            ),
        )
        con.executemany(
            "INSERT INTO notes VALUES (?, ?, ?, ?, ?)",
            [
                (number, guid, 2 if tags == "Grammatik" else 1, tags, f"{lexical}\x1f{parts}\x1fBedeutung")
                for number, (guid, tags, lexical, parts) in enumerate(notes, start=2)
            ],
        )
    with zipfile.ZipFile(source, "w") as archive:
        archive.write(database, "collection.anki2")
    database.unlink()
    (deck or profile(**GUID, include_source_tag="Verb")).save(saved)
    return source, saved


def cli(*arguments: object, exit_code: int = 0) -> str:
    result = CliRunner().invoke(app, [str(argument) for argument in arguments])
    assert result.exit_code == exit_code, result.output
    return result.stdout if exit_code == 0 else result.output


def preview(source: Path, saved: Path, *options: object, exit_code: int = 0) -> str:
    return cli("preview", "--input", source, "--profile", saved, *options, exit_code=exit_code)


def report(source: Path, saved: Path, *options: object) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(preview(source, saved, "--json", *options))
    return loaded


def codes(data: dict[str, Any]) -> dict[str, tuple[str, str | None, list[str]]]:
    return {n["location"]: (n["outcome"], n["primary_code"], [r["code"] for r in n["related"]]) for n in data["notes"]}


def test_the_example_rows_are_reproduced_with_equal_totals_in_every_format(tmp_path: Path) -> None:
    cases = [case for group in ("required", "deponents", "refused") for case in CASES[group]]
    verbs = [(f"n{i}", "Verb", case["lexical"], case["principal_parts"]) for i, case in enumerate(cases, start=1)]
    nominals = [
        ("n95", "Substantiv", "nāvis", "nāvis, nāvis f."),
        ("n97", "Substantiv", "īnsula", "īnsula, īnsulae f."),
        ("n98", "", "et", "et"),
    ]
    deck = profile(**GUID, include_source_tag="Verb", nominal=NOMINAL)
    source, saved = package(tmp_path, [*verbs, ("n99", "Grammatik", "Ablativ", ""), *nominals], deck)
    before = source.read_bytes()
    target = tmp_path / "report.csv"
    data = report(source, saved, "--report-csv", target)
    # The reader sorts a package by note type and GUID.
    order = [n["source_note"] for n in data["notes"]]
    data["notes"].sort(key=lambda n: int(n["location"].split()[1]))

    # A package always has identities, so the example's row that waits for one is left out.
    wanted = [n for n in EXAMPLE["notes"] if n["source_note"] != "row 97"]
    places = {n["source_note"]: n["location"].replace("row", "note") for n in wanted}
    places |= {"n99": "note 53", "n95": "note 54", "n97": "note 55", "n98": "note 56"}
    wanted.sort(key=lambda n: int(places[n["source_note"]].split()[1]))
    assert data["notes"] == [{**n, "location": places[n["source_note"]]} for n in wanted]
    assert list(data) == list(EXAMPLE) and list(data["notes"][0]) == list(EXAMPLE["notes"][0])
    assert data["scope"] == EXAMPLE["scope"]
    assert data["compared_with"] == EXAMPLE["compared_with"]
    assert data["profile_digest"].startswith("profile-sha256:")

    totals = data["totals"]
    outcomes = Counter(n["outcome"] for n in wanted)
    assert totals == {
        "notes_read": 55,
        "in_scope": 54,
        "productive": 10,
        "fully_skipped": 44,
        "out_of_scope": 1,
        "by_primary_code": dict(sorted(Counter(n["primary_code"] for n in wanted if n["primary_code"]).items())),
        "comparison": {
            "recovered": 4,
            "residual": 25,
            "newly_skipped": 19,
            "unchanged_productive": 6,
            "not_compared": 0,
        },
    }
    assert (outcomes["productive"], outcomes["fully_skipped"]) == (10, 44)

    # Each line is the example's, byte for byte apart from the location.
    lines = {
        line.split(b",")[1].decode(): line
        for line in (CONTRACT / "skip-report.csv").read_bytes().split(b"\r\n")
        if line
    }
    expected = [re.sub(rb",row \d+,", f",{places[name]},".encode(), lines[name], count=1) for name in order]
    assert target.read_bytes() == b"\r\n".join([lines["source_note"], *expected, b""])

    table = preview(source, saved, "--report-table")
    assert "55 notes read: 54 in scope, 1 out of scope" in table
    assert "In scope: 10 productive, 44 fully skipped" in table
    for code, count in totals["by_primary_code"].items():
        assert re.search(rf"^  {code}: {count}$", table, re.MULTILINE)
    for label, count in totals["comparison"].items():
        assert re.search(rf"^  {label}: {count}$", table, re.MULTILINE)
    body = table.partition("source_note")[2].splitlines()[2:]
    assert [line.split()[0] for line in body] == order
    (timere,) = [line for line in body if line.startswith("n5 ")]
    assert "omitted_principal_part (perfect_passive_participle)" in timere
    assert "part 4: timeō, nē + Konj. = ich fürchte, dass [usage-notes/1:equation]" in timere
    assert next(line for line in body if line.startswith("n17 ")).endswith("refused: (selten)")
    assert "released v0.4.0 baseline: not_evaluable" in table
    assert source.read_bytes() == before


@pytest.mark.parametrize(
    ("cell", "written"),
    [
        *((f"{sign}x", f"'{sign}x") for sign in "=+-@\t\r'＝＋－＠"),
        ("", ""),
        ("x=1", "x=1"),
        (" =1", " =1"),
        ("''x", "'''x"),
        ("\nx", "\nx"),
    ],
)
def test_a_cell_never_starts_a_formula(cell: str, written: str) -> None:
    assert (escape_cell(cell), unescape_cell(written)) == (written, cell)
    assert unescape_cell("'tis") == "'tis"


def test_a_refused_nominal_note_lists_no_code_about_single_roles(tmp_path: Path) -> None:
    notes: list[Note] = [
        ("a-tag", "Substantiv bad&tag", "nāvis", "nāvis, nāvis f. (vielleicht)"),
        ("b-both", "Substantiv Verb", "īnsula", "īnsula, īnsulae f."),
        ("c-none", "", "amāre", AMARE[1]),
        ("d-other", "Grammatik", "rosa", "rosa, rosae f."),
        ("e-short", "Adjektiv", "bonus", "bonus, -a, -um"),
        ("f-castra", "Substantiv", "castra", "castra, castrōrum n. (Pl.)"),
        ("g-verb", "Verb", *AMARE),
    ]
    deck = profile(**GUID, include_source_tag="Verb", nominal=NOMINAL)
    source, saved = package(tmp_path, notes, deck)
    data = report(source, saved)
    skipped = "fully_skipped"
    assert codes(data) == {
        "note 2": (skipped, "invalid_source_tags", ["ambiguous_annotation"]),
        "note 3": (skipped, "word_class_conflict", []),
        "note 4": (skipped, "word_class_missing", []),
        "note 5": ("out_of_scope", None, []),
        "note 6": (skipped, "abbreviated_form", []),
        "note 7": ("productive", None, []),
        "note 8": ("productive", None, ["linguistic_review_required"]),
    }
    classes = {n["location"]: n["word_class"] for n in data["notes"]}
    assert classes["note 3"] == {"value": None, "basis": "source tags Substantiv, Verb"}
    assert classes["note 6"] == {"value": "adjective", "basis": "source tag Adjektiv"}


def test_every_reason_is_kept_and_the_first_in_contract_order_leads(tmp_path: Path) -> None:
    notes: list[Note] = [
        ("a-tag", "Verb bad&tag", "oportet", "oportet, oportuit"),
        ("b-few", "Verb", "amāre, dīcere", "amāre, amō"),
        ("c-many", "Verb", "amāre, dīcere", AMARE[1]),
        ("d-noun", "Verb", "rosa", "rosa, rosae, rosam, rosā"),
        ("e-other", "Substantiv", "rosa", "rosa, rosae f."),
        ("f-dash", "Verb", "esse", "esse, sum, fuī, -"),
        ("g-class", "Verb", "loquī", "loquī, loquor, locūtus sum"),
    ]
    source, saved = package(tmp_path, notes)
    data = report(source, saved)
    skipped = "fully_skipped"
    assert codes(data) == {
        "note 2": (skipped, "invalid_source_tags", ["not_a_verb_entry", "too_few_parts"]),
        "note 3": (skipped, "too_few_parts", ["multi_object_source"]),
        "note 4": (skipped, "multi_object_source", []),
        "note 5": (skipped, "not_a_verb_entry", []),
        "note 6": ("out_of_scope", None, []),
        "note 7": ("productive", None, ["omitted_principal_part"]),
        "note 8": (skipped, "linguistic_review_required", []),
    }
    outside = data["notes"][4]
    assert (outside["source_note"], outside["comparison"]) == ("e-other", None)
    assert outside["word_class"] == {"value": None, "basis": "no source tag Verb"}
    assert data["totals"]["in_scope"] == 6


def test_the_table_shows_every_code_role_and_fragment_of_a_row(tmp_path: Path) -> None:
    notes: list[Note] = [
        ("n1", "Verb bad&tag", "oportet", "oportet, oportuit"),
        ("n2", "Verb", "dare", "dare (+ Dat.), dō (+ Akk.), dedī, datum"),
        ("n3", "Verb", "esse", "esse, sum, -, -"),
        ("n4", "Verb", "legere", "legere, legō, lēgī, lēctum, \x1b[31mfoo<br>bar"),
    ]
    source, saved = package(tmp_path, notes)
    *rows, unsafe = report(source, saved)["notes"]
    table = preview(source, saved, "--report-table").splitlines()
    assert "\x1b" in unsafe["fragments"][0]["text"]
    assert r"\x1b[31mfoo\nbar" in table[-1]
    assert len(rows[0]["related"]) == len(rows[1]["fragments"]) == len(rows[2]["related"][0]["roles"]) == 2
    for row in rows:
        (line,) = [line for line in table if line.startswith(f"{row['source_note']} ")]
        shown = [value for item in row["related"] for value in (item["code"], *item.get("roles", ()))]
        assert all(value in line for value in (*shown, *(item["text"] for item in row["fragments"])))


def test_old_parsing_names_the_refused_text_and_has_nothing_to_recover(tmp_path: Path) -> None:
    off = profile({}, **GUID)
    hinted = profile({"trailing_poet_hint": True}, **GUID)
    notes: list[Note] = [
        ("n1", "", *AMARE),
        ("n2", "", "legere", "legere, legō, lēgī, lēctum, foo"),
        ("n3", "", "oportet", "oportet, oportuit"),
        ("n4", "", "amāre", ""),
        ("n5", "", "dare", "dare, dō, dedī<br>selten, datum"),
    ]
    source, saved = package(tmp_path, notes, off)
    data = report(source, saved)
    field = "Konstruktion_Hinweise"
    refused = [[(f["field"], f["position"], f["text"], f["rule"]) for f in n["fragments"]] for n in data["notes"]]
    assert refused == [
        [],
        [(field, None, "lēctum, foo", None)],
        [(field, None, "oportet, oportuit", None)],
        [],
        [],
    ]
    assert [n["comparison"] for n in data["notes"]] == [
        "unchanged_productive",
        "residual",
        "residual",
        "residual",
        "unchanged_productive",
    ]
    assert (data["scope"]["include_source_tag"], data["scope"]["nominal"]) == (None, False)
    assert data["notes"][0]["word_class"]["value"] == "verb"

    source, saved = package(tmp_path, notes, hinted)
    last = report(source, saved)["notes"][4]
    assert (last["primary_code"], [f["text"] for f in last["fragments"]]) == (
        "unconfirmed_source_evidence",
        ["dedī\nselten"],
    )

    both = profile({**ALL_ON, "compound_pipes": False, "pipe_alternatives": True}, **GUID)
    pipes: list[Note] = [
        ("n1", "", "amāre", "amāre|amare, amō, amāvī, amātum"),
        ("n2", "", "dare", "dare, dō|do, dedī |, datum"),
    ]
    source, saved = package(tmp_path, pipes, both)
    unresolved, empty = report(source, saved)["notes"]
    assert unresolved["related"][0] == {"code": "unresolved_source_evidence", "roles": ["present_infinitive"]}
    assert [f["text"] for f in empty["fragments"]] == ["dedī |"]


def write_csv(folder: Path, rows: Sequence[tuple[str, ...]], deck: DeckProfile) -> tuple[Path, Path]:
    source, saved = folder / "source.csv", folder / "profile.json"
    with source.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows([("ID", *FIELDS), *rows])
    deck.save(saved)
    return source, saved


def test_rows_without_scope_or_identity_are_counted_but_not_compared(tmp_path: Path) -> None:
    rows = [("n1", *AMARE, "lieben"), ("n2", "dare (dō)", "dare, dō, dedī, datum", "geben")]
    source, saved = write_csv(tmp_path, rows, profile(source_identity={"strategy": "manifest"}))
    pending = report(source, saved)
    assert codes(pending) == {
        "row 2": ("fully_skipped", "source_scope_unconfirmed", []),
        "row 3": ("fully_skipped", "source_scope_unconfirmed", []),
    }
    assert [(n["source_note"], n["lemma"]) for n in pending["notes"]] == [("row 2", "amāre"), ("row 3", "dare")]
    assert "Source notes not shown above: 2 of 2." in preview(source, saved)

    approvals = ("--approve-allocation", 0, "--approve-allocation", 1)
    cli(
        "generate", "--input", source, "--profile", saved, "--output", tmp_path / "o.csv", "--approve-scope", *approvals
    )
    write_csv(tmp_path, [*rows, ("n3", "rosa", "x", "Rose")], profile(source_identity={"strategy": "manifest"}))
    data = report(source, saved)
    # The example's row that waits for an identity decision.
    (waiting,) = [n for n in EXAMPLE["notes"] if n["primary_code"] == "identity_review_required"]
    assert data["notes"][2] == {**waiting, "source_note": "row 4", "location": "row 4"}
    assert [n["comparison"] for n in data["notes"][:2]] == ["unchanged_productive"] * 2
    assert data["totals"]["comparison"]["not_compared"] == 1
    # The first two rows are named as warnings and the third as a manifest review.
    assert "Source notes not shown above: 0 of 3." in preview(source, saved, "--limit", 0)


def test_a_row_without_a_usable_identity_is_named_by_its_location(tmp_path: Path) -> None:
    source, saved = write_csv(tmp_path, [("n1", *AMARE, "lieben"), ("", *AMARE, "lieben")], profile())
    cli("generate", "--input", source, "--profile", saved, "--output", tmp_path / "o.csv", "--approve-scope")
    data = report(source, saved)
    assert codes(data)["row 3"] == ("fully_skipped", "source_identity_unresolved", [])
    assert [(n["source_note"], n["comparison"]) for n in data["notes"]] == [
        ("n1", "unchanged_productive"),
        ("row 3", "residual"),
    ]

    # Also if the ID is only spaces and the note is out of scope.
    source, saved = write_csv(tmp_path, [("   ", *AMARE, "lieben")], profile(include_source_tag="Verb"))
    (outside,) = report(source, saved)["notes"]
    assert (outside["source_note"], outside["outcome"]) == ("row 2", "out_of_scope")


def test_an_entry_that_only_the_old_parsing_refuses_for_its_break_does_not_stop_the_report(tmp_path: Path) -> None:
    deck = profile({**ALL_ON, "trailing_poet_hint": True}, **GUID)
    odd = "dare, dō, dedī (selten<br>Perf.)<div>poet.</div>, datum"
    source, saved = package(tmp_path, [("n1", "", *AMARE), ("n2", "", "dare", odd)], deck)
    assert [n["comparison"] for n in report(source, saved)["notes"]] == ["unchanged_productive", "residual"]

    # Generation stops at the tag, but the report also names the entry's own reason and text.
    old = profile({"trailing_poet_hint": True}, **GUID)
    source, saved = package(tmp_path, [("n1", "bad&tag", "dare", odd)], old)
    data = report(source, saved)
    assert codes(data) == {"note 2": ("fully_skipped", "invalid_source_tags", ["unconfirmed_source_evidence"])}
    assert [f["text"] for f in data["notes"][0]["fragments"]] == ["dedī (selten\nPerf.)\npoet."]


def test_full_modes_never_truncate_and_the_normal_preview_says_what_it_leaves_out(tmp_path: Path) -> None:
    long_text = "x" * 600  # The normal preview cuts text at 512 characters.
    tag = "Verb" + "b" * 200
    notes: list[Note] = [(f"n{i}", tag, "legere", f"legere, legō, lēgī, lēctum, {long_text}") for i in range(60)]
    deck = profile(**GUID, include_source_tag=tag)
    source, saved = package(tmp_path, [*notes, ("z", tag, *AMARE)], deck)
    assert "Source notes not shown above: 11 of 61." in preview(source, saved, "--limit", 0)
    normal = preview(source, saved)
    assert "Source notes not shown above: 10 of 61." in normal
    assert all(mode in normal for mode in ("--json", "--report-csv", "--report-table"))
    assert all(n["fragments"][0]["text"].endswith(long_text) for n in report(source, saved)["notes"][:60])
    table = preview(source, saved, "--report-table")
    assert (table.count(long_text), table.count(tag)) == (60, 62)
    target = tmp_path / "report.csv"
    assert str(target) in preview(source, saved, "--report-csv", target)
    assert len(list(csv.reader(io.StringIO(target.read_text(encoding="utf-8-sig"))))) == 62


def decide(source: Path, saved: Path, decisions: dict[str, str]) -> None:
    """Record a decision on the role label of each form, in the given order."""
    listed = json.loads(cli("claims", "list", source, "--profile", saved, "--json"))["claims"]
    fingerprints = {claim["form"]: claim["fingerprint"] for claim in listed if claim["kind"] == "label"}
    batch = [
        {"fingerprint": fingerprints[form], "status": status, "reviewer": "R", "reason": "x"}
        for form, status in decisions.items()
    ]
    (source.parent / "batch.json").write_text(json.dumps(batch))
    cli("claims", "record", source, "--profile", saved, "--batch", source.parent / "batch.json", "--json")


def test_decisions_count_in_both_runs_also_beside_a_note_that_an_earlier_layout_cannot_read(tmp_path: Path) -> None:
    notes: list[Note] = [
        ("n1", "", *UNREADABLE),
        ("n2", "", "ab|sūmere", "ab|sūmere, ab|sūmō, ab|sūmpsī, ab|sūmptum"),
        ("n3", "", *AMARE),
    ]
    source, saved = package(tmp_path, notes, profile({"compound_pipes": True}, **GUID))
    # Without compound pipes, the first decision matches nothing, so every earlier layout is tried.
    decide(source, saved, {"ab|sūmptum": "accepted", "dare": "withheld", "dō": "withheld", "datum": "withheld"})
    decide(source, saved, {"amāre": "withheld", "amō": "withheld"})
    rows = report(source, saved)["notes"]
    assert [(n["cards"], n["comparison"]) for n in rows] == [
        (0, "residual"),
        (8, "recovered"),
        (1, "unchanged_productive"),
    ]
    assert [r["code"] for r in rows[0]["related"]] == ["linguistic_review_required"]
    # The perfect would make a recognition card. Its completion card needs a second usable form.
    filtered = report(source, saved, "--recipe", "principal_part_completion")
    assert codes(filtered)["note 4"] == ("fully_skipped", "linguistic_review_required", ["no_selected_recipe"])
    assert filtered["notes"][2]["comparison"] == "residual"


def test_a_remark_on_a_role_comes_before_a_recipe_that_makes_no_card(tmp_path: Path) -> None:
    notes: list[Note] = [("a", "Verb", "esse", "esse, sum, fuī, -"), ("b", "Substantiv", "nāvis", "nāvis, nāvis f.")]
    source, saved = package(tmp_path, notes, profile(**GUID, nominal=NOMINAL))
    decide(source, saved, {"esse": "withheld", "sum": "withheld"})
    options = ("--recipe", "principal_part_completion", "--nominal-recipe", "nominal_recognition")
    assert codes(report(source, saved, *options)) == {
        "note 2": (
            "fully_skipped",
            "linguistic_review_required",
            ["omitted_principal_part", "no_selected_recipe"],
        ),
        "note 3": ("fully_skipped", "identical_forms", ["no_selected_recipe"]),
    }


def test_another_recipe_is_named_only_if_it_would_make_a_card(tmp_path: Path) -> None:
    notes: list[Note] = [
        ("a", "Substantiv", "castra", "castra, castrōrum n. (Pl.)"),
        ("b", "Adjektiv", "fortis", "fortis, forte"),
        ("c", "Verb", "amāre", AMARE[1]),
    ]
    source, saved = package(tmp_path, notes, profile(**GUID, nominal=NOMINAL))
    rejected = ("castra", "castrōrum", "forte", "amāre", "amō")
    decide(source, saved, dict.fromkeys(rejected, "withheld"))
    review = ("fully_skipped", "linguistic_review_required")
    # Only the gender is left of castra, and no recipe makes a card from it alone.
    both = codes(report(source, saved))
    assert both["note 2"] == (*review, [])
    assert [both[name][0] for name in ("note 3", "note 4")] == ["productive", "productive"]
    only = ("--recipe", "principal_part_completion", "--nominal-recipe")
    assert codes(report(source, saved, *only, "nominal_completion")) == {
        "note 2": (*review, []),
        "note 3": (*review, ["no_selected_recipe"]),
        "note 4": (*review, ["no_selected_recipe"]),
    }
    assert codes(report(source, saved, *only, "nominal_recognition"))["note 2"] == (*review, [])


def test_a_note_whose_roles_no_recipe_knows_still_has_a_code(tmp_path: Path) -> None:
    source, saved = package(tmp_path, [("a", "", *AMARE)], profile({"roles": ["a", "b", "c", "d"]}, **GUID))
    assert codes(report(source, saved)) == {"note 2": ("fully_skipped", "no_selected_recipe", [])}


def test_a_stale_decision_does_not_stop_an_unchanged_profile_at_such_a_note(tmp_path: Path) -> None:
    notes: list[Note] = [("n1", "", *UNREADABLE), ("n2", "", *AMARE)]
    source, saved = package(tmp_path, notes, profile({}, **GUID))
    decide(source, saved, {"amātum": "accepted"})
    profile({}, **GUID, language_tag="en").save(saved)
    assert "Stale or unmatched decision ignored" in preview(source, saved)


def test_a_rejection_on_a_newly_refused_note_is_not_stale_if_an_earlier_layout_cannot_read_it(tmp_path: Path) -> None:
    notes: list[Note] = [("n1", "", *UNREADABLE)]
    source, saved = package(tmp_path, notes, profile({}, **GUID))
    decide(source, saved, {"dō": "withheld"})
    profile({"usage_notes": "usage-notes/1"}, **GUID).save(saved)
    assert "Stale" not in preview(source, saved)
    listed = json.loads(cli("claims", "list", source, "--profile", saved, "--json"))
    assert (listed["stale_rejections"], listed["diagnostics"]) == (0, [])
    (row,) = report(source, saved)["notes"]
    assert (row["primary_code"], row["comparison"]) == ("ambiguous_annotation", "newly_skipped")


@pytest.mark.parametrize(
    "settings,parts,refusal,fingerprints",
    [
        (  # Recorded with v0.5.0 for ``amāre`` and ``b>amō``.
            {"separators": ["; "]},
            "amāre;<b>amō</b>; amāvī; amātum",
            ("separator_mismatch", "amāre;amō; amāvī; amātum"),
            (
                "4f48f7b0eaa472f0376e4710f5c3e1c3b17d0d883ace3c49750e88d48be14993",
                "d657af6602f01082feda09a79545e7cd00b4c37a8c379e7ad4c84ede3878ea30",
            ),
        ),
        (  # Recorded before T-302, for the separated ``esse`` and for ``- / fuī``.
            {"usage_notes": "usage-notes/1"},
            "esse + Dat., sum, - / fuī, -",
            ("ambiguous_annotation", "- / fuī"),
            (
                "23ca700578fa27acf31dfe667b7f481b30751cd837b018cc35ace1e964c525cb",
                "26aaa22b7dba3c344139a1f1f4b4bed43d6441934f548428d6ea21348cb3ec72",
            ),
        ),
        (  # The segmentation of ``ab|futūrum``, recorded with v0.5.0, where ``|`` left the role unresolved.
            {"usage_notes": "usage-notes/1", "compound_pipes": True},
            "esse, sum, - / fuī, ab|futūrum",
            ("ambiguous_annotation", "- / fuī"),
            ("339d74f82354f92bb38d279c91ab69deb063583dcdb423d7da47833297c8c609",),
        ),
    ],
    ids=["cut-markup", "dash-beside-form", "compound-pipe-turned-on"],
)
def test_a_refused_note_keeps_its_rejections_and_its_exported_cards(
    tmp_path: Path, settings: dict[str, Any], parts: str, refusal: tuple[str, str], fingerprints: tuple[str, ...]
) -> None:
    separator = settings.get("separators", [", "])[0]
    other: Note = ("n2", "", "amāre", separator.join(("amāre", "amō", "amāvī", "amātum")))
    lexical = re.split("[;,+ ]", parts)[0]
    deck, output = profile(settings, **GUID), tmp_path / "cards.csv"
    export = ("generate", "--input", tmp_path / "deck.apkg", "--profile", tmp_path / "profile.json", "--output", output)
    package(tmp_path, [("n1", *other[1:]), other], deck)
    assert "Objects: 2" in cli(*export, "--approve-fresh-import")

    source, saved = package(tmp_path, [("n1", "", lexical, parts), other], deck)
    decisions = Path(f"{source}.claims.json")
    stored = [
        {
            "base_fingerprint": value,
            "decision": {"claim_fingerprint": value, "status": "withheld", "reviewer": "R", "reason": "x"},
        }
        for value in fingerprints
    ]
    decisions.write_text(json.dumps({"version": 1, "decisions": stored}))
    exported = cli(*export)
    assert "Objects: 1" in exported and "absent: note=" in exported and "Stale" not in exported
    row = report(source, saved)["notes"][0]
    assert (row["primary_code"], row["fragments"][0]["text"]) == refusal
    decide(source, saved, {"amātum": "accepted"})  # The rejections do not block it.
    kept = json.loads(decisions.read_text())["decisions"]
    assert [entry["base_fingerprint"] for entry in kept[:-1]] == list(fingerprints)


def test_a_rejection_from_v0_5_0_still_counts_on_a_note_with_a_harmless_cut(tmp_path: Path) -> None:
    note: Note = ("n1", "", "amāre", "<b>amāre </b>— amō — amāvī — amātum")
    source, saved = package(tmp_path, [note], profile({"separators": [" — "]}, **GUID))
    fingerprint = "e1ee805d4052e9ea0d698ff2ba2e2c3d3faf1392220c90357c4a99cec1e07ce1"  # v0.5.0, for ``amāvī``
    batch = tmp_path / "batch.json"
    batch.write_text(json.dumps([{"fingerprint": fingerprint, "status": "withheld", "reviewer": "R", "reason": "x"}]))
    before = report(source, saved)["notes"][0]["cards"]
    cli("claims", "record", source, "--profile", saved, "--batch", batch, "--json")
    assert (before, report(source, saved)["notes"][0]["cards"]) == (6, 4)


def test_matching_decisions_are_listed_in_file_order_with_the_digest_of_the_stored_entry(tmp_path: Path) -> None:
    # With its own deck name, a new decision does not store the fingerprint that v0.5.0 would.
    deck = profile(**GUID, target_deck="Eigenes Deck")
    source, saved = package(tmp_path, [("n1", "", *AMARE), ("n2", "", "dare", "dare, dō, dedī, datum")], deck)
    decide(source, saved, {"datum": "accepted", "amō": "withheld"})

    data = report(source, saved)
    entries = json.loads(Path(f"{source}.claims.json").read_text())["decisions"]
    digests = [
        hashlib.sha256(
            json.dumps(entry, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        for entry in entries
    ]
    assert data["rematched_decisions"] == [
        {
            "entry_sha256": digests[0],
            "source_note": "n2",
            "role": "perfect_passive_participle",
            "kind": "label",
            "status": "accepted",
        },
        {
            "entry_sha256": digests[1],
            "source_note": "n1",
            "role": "present_1s",
            "kind": "label",
            "status": "withheld",
        },
    ]
    # Recorded decisions count in both runs, so the rejected role is only a related reason.
    assert [(n["cards"], n["comparison"]) for n in data["notes"]] == [
        (4, "unchanged_productive"),
        (8, "unchanged_productive"),
    ]


@pytest.mark.parametrize("option", ["--report-csv", "--output"])
def test_no_written_file_replaces_state_files_beside_a_linked_source(tmp_path: Path, option: str) -> None:
    for name in ("real", "middle"):
        (tmp_path / name).mkdir()
    source, saved = write_csv(tmp_path / "real", [("n1", *AMARE, "lieben")], profile())
    middle, link = tmp_path / "middle/m.csv", tmp_path / "link.csv"
    middle.symlink_to("../real/source.csv")
    link.symlink_to("middle/m.csv")
    manifest = tmp_path / "own.json"
    command, refusal = (
        (["preview"], "report was not written")
        if option == "--report-csv"
        else (["generate", "--approve-scope"], "must not overwrite")
    )

    def write(target: Path, exit_code: int = 0) -> str:
        arguments = ("--input", link, "--profile", saved, "--manifest", manifest, option, target)
        return cli(*command, *arguments, exit_code=exit_code)

    targets = [
        Path(f"{path}{end}")
        for path in (source, middle, link)
        for end in (".latinitas.json", ".latinitas-cards.json", ".claims.json", ".claims.json.lock")
    ]
    for target in (*targets, manifest):
        assert refusal in write(target, exit_code=2)
        assert not target.exists()
    for target in targets[:4]:
        target.write_text("recorded")
        write(target, exit_code=2)
        assert target.read_text() == "recorded"
    other = tmp_path / "real/other.csv"
    write(other)
    assert other.exists()


def test_the_table_redacts_only_text_from_a_field_with_a_sensitive_name(tmp_path: Path) -> None:
    redacted = "[redacted sensitive source field]"
    rows = [("n1", "dare (+ Dat.)", "dare, dō (+ Akk.), dedī, datum"), ("", "decet", "decet, \x1bdecuit")]

    def lines(*names: str) -> list[str]:
        source, saved = tmp_path / "source.csv", tmp_path / "profile.json"
        with source.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows([names, *rows])
        mapped = {**BASE["fields"], "lexical_entry_field": names[1], "principal_parts_field": names[2]}
        mapped["meaning_field"] = None
        profile(fields=mapped, source_identity={"strategy": "source_id_field", "field": names[0]}).save(saved)
        Path(f"{source}.latinitas.json").unlink(missing_ok=True)
        Path(f"{source}.latinitas-cards.json").unlink(missing_ok=True)
        cli("generate", "--input", source, "--profile", saved, "--output", tmp_path / "o.csv", "--approve-scope")
        return preview(source, saved, "--report-table").splitlines()[-2:]

    first, second = lines("ID", "Latein Token", "For\x1bmen")
    assert re.match(rf"n1 +row 2 +{re.escape(redacted)} +productive ", first)
    assert f"Latein Token, part 0: {redacted} [" in first and r"For\x1bmen, part 2: (+ Akk.) [" in first
    assert re.match(rf"row 3 +row 3 +{re.escape(redacted)} ", second)
    assert r"For\x1bmen: refused: decet, \x1bdecuit" in second

    first, second = lines("ID", "Latein", "Formen Token")
    assert re.match(r"n1 +row 2 +dare +productive ", first)
    assert "Latein, part 0: (+ Dat.) [" in first and f"Formen Token, part 2: {redacted} [" in first
    assert second.endswith(f"Formen Token: refused: {redacted}")

    first, second = lines("ID Token", "Latein", "Formen")
    assert re.match(rf"{re.escape(redacted)} +row 2 +dare ", first)
    assert re.match(r"row 3 +row 3 +decet ", second)

    # A package names its notes by GUID, so the field supplies no text.
    deck = profile(source_identity={"strategy": "source_id_field", "field": "ID Token"})
    source, saved = package(tmp_path, [("n1", "", *AMARE)], deck)
    assert re.match(r"n1 +note 2 +amāre ", preview(source, saved, "--report-table").splitlines()[-1])


def test_a_report_never_replaces_the_files_it_was_made_from(tmp_path: Path) -> None:
    source, saved = package(tmp_path, [("n1", "Verb", *AMARE)])
    decisions = Path(f"{source}.claims.json")
    before = (source.read_bytes(), saved.read_bytes())
    state = [Path(f"{source}{end}") for end in (".latinitas.json", ".latinitas-cards.json", ".claims.json.lock")]
    for target in (source, saved, decisions, *state, tmp_path / "missing" / "report.csv"):
        assert "skip report" in preview(source, saved, "--report-csv", target, exit_code=2)
    assert (source.read_bytes(), saved.read_bytes()) == before
    assert not decisions.exists()
    preview(source, saved, "--json", "--report-table", exit_code=2)
    cli("preview", "--input", source, "--json", exit_code=2)

    source, saved = write_csv(tmp_path, [("n1", *AMARE, "lieben")], profile(source_identity={"strategy": "manifest"}))
    own = tmp_path / "own.json"
    assert "skip report" in preview(source, saved, "--manifest", own, "--report-csv", own, exit_code=2)
    assert not own.exists()
