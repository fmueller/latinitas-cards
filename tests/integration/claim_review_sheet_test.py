"""Review sheets and archived decisions against the approved v0.5.1 examples, and through the public commands."""

import csv
import fcntl
import hashlib
import io
import json
import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from decision_survival_test import claim
from skip_report_test import GUID, NOMINAL, package, preview
from typer.testing import CliRunner
from verb_parsing_test import cards, cli, label, profile, record, write_deck

from latinitas_cards.claim_review import claim_fingerprints
from latinitas_cards.claim_sidecar import BoundClaim, load_sidecar, record_batch
from latinitas_cards.cli import app
from latinitas_cards.preview_export import PrincipalPartExportResult
from latinitas_cards.profile import DeckProfile
from latinitas_cards.review_adapters import ReviewState, readings
from latinitas_cards.review_sheet import SheetImport, SheetNote, import_sheet, sheet_bytes

CONTRACT = Path(__file__).resolve().parents[2] / "docs/examples/v0.5.1-contracts"
SHEET = (CONTRACT / "review-sheet.csv").read_bytes()
CASES: dict[str, Any] = json.loads((CONTRACT / "review-sheet-cases.json").read_text())
CLAIMS = tuple(
    BoundClaim(c["identity"], c["feature"], claim(c["claim"], profile({})), authorable=c["authorable"])
    for c in CASES["claims"]
)
NOTES = {
    bound.identity: SheetNote(shown["location"], shown["lemma"])
    for bound, shown in zip(CLAIMS, CASES["current"].values(), strict=True)
}
AMARE = ("amāre", "amāre, amō, amāvī, amātum")
DARE = ("dare", "dare, dō, dedī, datum")
HIDDEN = {"datum": "accepted", "legō": "withheld"}
LEGERE = ("legere", "legere, legō, lēgī, lēctum")


def read_rows(data: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def write_rows(
    rows: list[dict[str, str]], delimiter: str = ",", end: str = "\r\n", encoding: str = "utf-8-sig"
) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, list(rows[0]), delimiter=delimiter, lineterminator=end)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode(encoding)


def import_contract(path: Path, data: bytes) -> SheetImport:
    return import_sheet(path, CLAIMS, (), NOTES, data)


def test_the_contract_sheet_is_exported_and_imported_exactly(tmp_path: Path) -> None:
    rows = read_rows(SHEET)
    blank = [{**row, "decision": "", "reviewer": "", "reason": ""} for row in rows]
    assert sheet_bytes(CLAIMS, NOTES) == (write_rows(blank), 22)

    path = tmp_path / "source.csv.claims.json"
    assert import_contract(path, SHEET) == SheetImport((), accepted=10, rejected=2, blank=10)
    stored = json.loads(path.read_text())
    assert (stored["version"], list(stored)) == (4, ["version", "decisions", "archived", "previous_file"])
    assert (stored["archived"], stored["previous_file"]) == ([], None)
    assert path.read_text() == json.dumps(stored, indent=2, ensure_ascii=False) + "\n"
    assert [entry["base_fingerprint"] for entry in stored["decisions"]] == [
        row["fingerprint"].removeprefix("sha256:") for row in rows if row["decision"]
    ]
    reasons = [entry["decision"]["reason"] for entry in stored["decisions"]]
    defaults = CASES["default_reasons"]
    assert reasons == [*[defaults["accept"]] * 10, defaults["reject"], "=not a PPP"]

    # The states have changed, and spreadsheets save other delimiters, line ends and unescaped cells.
    before = (path.read_bytes(), path.stat().st_mtime_ns)
    unescaped = [{k: v[1:] if v.startswith("'") else v for k, v in row.items()} for row in rows]
    for again in (
        SHEET,
        write_rows(rows, ";", "\n", "utf-8"),
        write_rows(unescaped, "\t") + b"\t" * 13 + b"\r\n",
        write_rows([{**row, "decision": f" {row['decision'].upper()} "} for row in rows]),
    ):
        assert import_contract(path, again).problems == ()
        assert (path.read_bytes(), path.stat().st_mtime_ns) == before


@pytest.mark.parametrize("case", CASES["invalid"], ids=lambda case: case["name"])
def test_a_contract_problem_refuses_the_whole_sheet(tmp_path: Path, case: dict[str, Any]) -> None:
    rows, changed = read_rows(SHEET), case.get("row", 22)
    if "duplicate" in case:
        rows.append(rows[case["duplicate"]])
    else:
        rows[changed] |= {case["column"]: case["value"], **case.get("also", {})}
    path = tmp_path / "source.csv.claims.json"
    result = import_contract(path, write_rows(rows))
    codes = case["breaks"] if isinstance(case["breaks"], list) else [case["breaks"]]
    # Evidence with a line break makes the two rows from line 22 two lines long each.
    line = 26 if changed == 22 else changed + 2
    assert sorted((p.code, p.line) for p in result.problems) == [(code, line) for code in codes]
    assert result.accepted == 0 and not path.exists()


@pytest.mark.parametrize(
    "change,line",
    [
        (lambda data: data.replace(b"role,kind", b"kind,role", 1), 1),
        (lambda data: b"", 1),
        (lambda data: data.decode("utf-8-sig").encode("utf-16"), 1),
        (lambda data: data + b"a,b\r\n", 26),
        (lambda data: data + b'latinitas-claim-review/1,"row 2', 26),
        (lambda data: data[:-2] + b'"half', 24),
    ],
    ids=["order", "empty", "encoding", "cells", "quote", "cut"],
)
def test_an_unreadable_sheet_records_nothing(tmp_path: Path, change: Callable[[bytes], bytes], line: int) -> None:
    path = tmp_path / "source.csv.claims.json"
    assert [(p.code, p.line) for p in import_contract(path, change(SHEET)).problems] == [("sheet_columns", line)]
    assert not path.exists()


def test_a_decision_recorded_after_the_deck_was_read_is_a_conflict(tmp_path: Path) -> None:
    path = tmp_path / "source.csv.claims.json"
    first = {"fingerprint": CLAIMS[1].claim.fingerprint, "status": "withheld", "reviewer": "Other", "reason": "x"}
    assert record_batch(path, CLAIMS, [first]) == ()
    before = path.read_bytes()
    rows = read_rows(SHEET)
    rows[0]["reviewer"] = ""
    problems = import_contract(path, write_rows(rows)).problems
    assert [(p.code, p.line) for p in problems] == [("missing_reviewer", 2), ("conflict", 3)]

    # The row that conflicts can have another problem, but a repeated verdict is no conflict.
    row = rows[1]
    for changed, codes in (
        ([row | {"reviewer": ""}], [("conflict", 2), ("missing_reviewer", 2)]),
        ([row | {"decision": ""}, row], [("conflict", 3), ("duplicate_row", 3)]),
        ([row | {"decision": "reject", "reviewer": ""}], [("missing_reviewer", 2)]),
        (
            [row | {"decision": ""}, row | {"decision": "reject", "reviewer": "Other", "reason": "x"}],
            [("duplicate_row", 3)],
        ),
    ):
        assert sorted((p.code, p.line) for p in import_contract(path, write_rows(changed)).problems) == codes
    assert path.read_bytes() == before


def test_every_exported_cell_of_a_blank_row_is_compared(tmp_path: Path) -> None:
    path = tmp_path / "source.csv.claims.json"
    columns = ("location", "lemma", "form", "role", "kind", "proposed_value", "evidence", "acceptable")
    for column in columns:
        rows = read_rows(SHEET)
        rows[-1][column] += "x"
        assert [(p.code, p.line) for p in import_contract(path, write_rows(rows)).problems] == [
            ("bound_cell_changed", 24)
        ]
    assert not path.exists()


def test_two_fingerprints_of_one_claim_are_a_duplicate(tmp_path: Path) -> None:
    named = profile({}, target_deck="Eigenes Deck")
    claims = tuple(replace(b, claim=replace(b.claim, profile=named)) for b in CLAIMS)
    first, second = list(dict.fromkeys(f[1] for f in claim_fingerprints(claims[0].claim) if f is not None))[:2]
    row = read_rows(SHEET)[0]
    data = write_rows([row | {"fingerprint": f"sha256:{f}"} for f in (first, second)])
    problems = import_sheet(tmp_path / "x.claims.json", claims, (), NOTES, data).problems
    assert [(p.code, p.line) for p in problems] == [("duplicate_row", 3)]


def test_line_ends_and_long_text_in_typed_cells_are_kept_stable(tmp_path: Path) -> None:
    path = tmp_path / "source.csv.claims.json"
    rows = read_rows(SHEET)
    rows[0]["reason"] = "first\nsecond " + "x" * 200_000
    limit = csv.field_size_limit()
    assert import_contract(path, write_rows(rows)).problems == ()
    before = path.read_bytes()
    assert import_contract(path, write_rows(rows).replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")).problems == ()
    assert path.read_bytes() == before and csv.field_size_limit() == limit


def at_lock(monkeypatch: pytest.MonkeyPatch, change: Callable[[], object]) -> None:
    """Let another process act after the deck was read and before this one holds the lock of the decision file."""
    flock = fcntl.flock

    def locked(lock: Any, operation: int) -> None:
        flock(lock, operation)
        change()

    monkeypatch.setattr(fcntl, "flock", locked)


def add_unrelated(path: Path) -> dict[str, Any]:
    decision = {"claim_fingerprint": "7" * 64, "status": "withheld", "reviewer": "Other", "reason": "x"}
    entry = {"base_fingerprint": "7" * 64, "decision": decision}
    empty: dict[str, Any] = {"version": 1, "decisions": []}
    stored = json.loads(path.read_text()) if path.exists() else empty
    path.write_text(json.dumps(stored | {"decisions": [*stored["decisions"], entry]}))
    return entry


def test_a_decision_written_before_the_lock_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "contract.claims.json"
    source, saved = stale_deck(tmp_path)
    deck = Path(f"{source}.claims.json")
    with monkeypatch.context() as patch:
        at_lock(patch, lambda: add_unrelated(path))
        assert import_contract(path, SHEET).problems == ()
    with monkeypatch.context() as patch:
        at_lock(patch, lambda: add_unrelated(deck))
        assert len(archive(source, saved, "--all")["archived"]) == 1
    for file in (path, deck):
        assert "7" * 64 in {entry["base_fingerprint"] for entry in json.loads(file.read_text())["decisions"]}


def export(source: Path, saved: Path, *options: object, exit_code: int = 0) -> list[dict[str, str]]:
    sheet = source.with_name("sheet.csv")
    if exit_code == 0:
        sheet.unlink(missing_ok=True)
    cli("claims", "export-review", source, "--profile", saved, "--out", sheet, *options, exit_code=exit_code)
    return read_rows(sheet.read_bytes())


def fill(source: Path, saved: Path, rows: list[dict[str, str]], exit_code: int = 0) -> dict[str, Any]:
    sheet = source.with_name("sheet.csv")
    sheet.write_bytes(write_rows(rows))
    arguments = ("claims", "import-review", source, "--profile", saved, "--sheet", sheet, "--json")
    report: dict[str, Any] = json.loads(cli(*arguments, exit_code=exit_code))
    return report


def archive(source: Path, saved: Path, *options: object, exit_code: int = 0) -> dict[str, Any]:
    arguments = ("claims", "archive-stale", source, "--profile", saved, *options, "--json")
    result = CliRunner().invoke(app, [str(argument) for argument in arguments])
    assert result.exit_code == exit_code, result.output
    report: dict[str, Any] = json.loads(result.stdout)
    return report


def test_a_sheet_unlocks_only_the_roles_it_accepts(tmp_path: Path) -> None:
    rows = [LEGERE, DARE, ("esse", "esse, sum, fuī, futūrus"), ("timēre", "timēre, timeō, timuī, -")]
    source, saved = write_deck(tmp_path, [*rows, ("=dare", "=dare, +dō, @dedī, datum")], {})
    assert "scope" in cli(
        "claims", "export-review", source, "--profile", saved, "--out", tmp_path / "x.csv", exit_code=1
    )
    cards(source, saved, "--approve-scope")
    sheet = export(source, saved)
    assert not any(cell.startswith(("=", "+", "-", "@", "\t", "\r")) for row in sheet for cell in row.values())
    assert {row["lemma"] for row in sheet} == {*(lemma for lemma, _ in rows), "'=dare"}
    assert {row["location"] for row in sheet if row["lemma"] == "dare"} == {"row 3"}
    before = (tmp_path / "sheet.csv").read_bytes()
    export(source, saved, exit_code=1)  # It never replaces a sheet, which could hold decisions.
    assert (tmp_path / "sheet.csv").read_bytes() == before

    # The sheet proposes the confirmed role of ``futūrus`` too, but only a reviewer can accept or reject it.
    assert not any(row[name] for row in sheet for name in ("decision", "reviewer", "reason"))
    assert (fill(source, saved, sheet)["recorded"], Path(f"{source}.claims.json").exists()) == (0, False)
    assert not any("RecognitionPPP" in shown for shown in cards(source, saved).values())
    typed = {"decision": "accept", "reviewer": "R"}
    for row in sheet:
        if row["kind"] == "label" and row["form"] in ("lēctum", "timeō"):
            row |= typed
    dash = next(row for row in sheet if row["form"] == "'-" and row["kind"] == "label")
    refused = fill(source, saved, [row | typed if row is dash else row for row in sheet], exit_code=1)
    assert [d["code"] for d in refused["diagnostics"]] == ["not_acceptable"] and refused["recorded"] == 0
    fill(source, saved, [dash | {"decision": "reject", "reviewer": "R"}])
    refused = fill(source, saved, [dash | typed], exit_code=1)
    assert [d["code"] for d in refused["diagnostics"]] == ["not_acceptable", "conflict"]
    assert fill(source, saved, sheet)["recorded"] == 2
    unlocked = {lemma for lemma, shown in cards(source, saved).items() if "RecognitionPPP" in shown}
    assert unlocked == {"legere"}
    assert len(export(source, saved)) == len(sheet) - 3  # Two accepted and the rejected dash.
    decided = [row["status"] for row in export(source, saved, "--all")]
    assert (len(decided), decided.count("accepted")) == (len(sheet), 2)


def test_lemma_cells_are_plain_text(tmp_path: Path) -> None:
    # ``&amp;amp;`` shows ``&amp;``, which a second conversion would turn into ``&``.
    lexical = ("dare<br>(veraltet)", "dare &amp; dōnāre", "dare (d'or)", "dare (&amp;amp;)")
    verbs = [(f"n{i}", "Verb", text, DARE[1]) for i, text in enumerate(lexical)]
    noun = ("n4", "Substantiv", "", "īnsul'a, īnsul'ae f.")
    source, saved = package(tmp_path, [*verbs, noun], profile({}, **GUID, nominal=NOMINAL))
    sheet = export(source, saved)
    shown = {row["location"]: row["lemma"] for row in sheet}
    plain = ["dare\n(veraltet)", "dare & dōnāre", "dare (d'or)", "dare (&amp;)", "īnsul'a"]
    assert shown == {f"note {i}": lemma for i, lemma in enumerate(plain, start=2)}
    report = json.loads(preview(source, saved, "--json"))["notes"]
    assert [note["lemma"] for note in report][:4] == plain[:4]
    typed = [row | {"decision": "accept", "reviewer": "R"} if row["kind"] == "label" else row for row in sheet]
    assert fill(source, saved, typed)["recorded"] == sum(row["kind"] == "label" for row in sheet)


def test_a_value_written_by_a_reviewer_is_the_claim_of_its_row(tmp_path: Path) -> None:
    source, saved = write_deck(tmp_path, [AMARE], {})
    cards(source, saved, "--approve-scope")
    old = next(row for row in export(source, saved) if (row["kind"], row["form"]) == ("explanation", "amō"))
    evidence = tmp_path / "evidence.json"
    evidence.write_text(json.dumps([{"source": s, "reference": "1", "version": "1", "text": "=x"} for s in "ab"]))
    written = ("--value", "-ō", "--evidence", evidence, "--status", "withheld", "--reviewer", "R", "--reason", "x")
    fingerprint = old["fingerprint"].removeprefix("sha256:")
    cli("claims", "record", source, "--profile", saved, "--fingerprint", fingerprint, *written)
    row = next(r for r in export(source, saved, "--all") if r["status"] == "withheld")
    assert (row["proposed_value"], row["evidence"], row["acceptable"]) == ("'-ō", "a: =x\nb: =x", "yes")
    # Only the fingerprint of the written value is current, and it names the same claim as the old row.
    report = fill(source, saved, [row, old], exit_code=1)
    assert [(d["code"], d["line"]) for d in report["diagnostics"]] == [("stale_or_unknown_fingerprint", 4)]
    assert fill(source, saved, [row | {"decision": "reject", "reviewer": "R", "reason": "x"}])["rejected"] == 1


def stale_deck(folder: Path) -> tuple[Path, Path]:
    """A deck with a stale acceptance and a stale rejection on ``amāre``, whose text changed, and two current ones."""
    source, saved = write_deck(folder, [AMARE, DARE], {})
    cards(source, saved, "--approve-scope")
    record(source, saved, {"amātum": "accepted", "dō": "withheld", "amō": "withheld", "datum": "accepted"})
    write_deck(folder, [("amāre", "amāre, amō, amāvī, amātus"), DARE], {})
    return source, saved


def test_stale_entries_block_nothing_and_are_archived_only_as_chosen(tmp_path: Path) -> None:
    source, saved = stale_deck(tmp_path)
    path = Path(f"{source}.claims.json")
    recorded = json.loads(record(source, saved, {"amāre": "accepted"}))
    assert (recorded["recorded"], recorded["stale_rejections"], len(recorded["stale_entries"])) == (1, 1, 2)
    sheet = export(source, saved)
    new = next(row for row in sheet if row["form"] == "amātus" and row["kind"] == "label")
    imported = fill(source, saved, [new | {"decision": "accept", "reviewer": "R"}])
    entries = json.loads(path.read_text())["decisions"]
    assert [entry["decision"]["status"][0] for entry in entries] == ["a", "w", "w", "a", "a", "a"]

    listing = archive(source, saved)
    listed = listing["entries"]
    assert listing["stale_rejections"] == 1
    assert [(e["position"], e["why"], e["status"]) for e in listed] == [
        (0, "stale", "accepted"),
        (2, "stale", "withheld"),
    ]
    assert "--entry" in listed[1]["note"]
    shown = cli("preview", "--input", source, "--profile", saved)
    for entry, reported in zip(listed, imported["stale_entries"], strict=True):
        assert entry["entry_sha256"] in shown and entry["entry_sha256"] in reported["message"]

    before, made = path.read_bytes(), cards(source, saved)
    done = archive(source, saved, "--all")
    digest = hashlib.sha256(before).hexdigest()
    assert done["previous_file"] == {"name": f"{path.name}.{digest}.json", "sha256": digest}
    copy = path.with_name(done["previous_file"]["name"])
    assert copy.read_bytes() == before
    stored = json.loads(path.read_text())
    assert (stored["version"], stored["decisions"]) == (4, entries[1:])
    (archived,) = stored["archived"]
    assert (archived["entry"], archived["reason"]) == (entries[0], "stale")
    assert cards(source, saved) == made
    after = path.read_bytes()
    assert archive(source, saved, "--all")["archived"] == [] and path.read_bytes() == after

    # Counting, archived and unknown entries cannot be archived, and one wrong name stops the others.
    stale_rejection = listed[1]["entry_sha256"]
    assert "No stale" in str(
        archive(source, saved, "--entry", stale_rejection, "--entry", listed[0]["entry_sha256"], exit_code=1)
    )
    assert path.read_bytes() == after
    archive(source, saved, "--entry", stale_rejection)
    record(source, saved, {"dedī": "accepted"})
    stored = json.loads(path.read_text())
    assert [a["entry"] for a in stored["archived"]] == [entries[0], entries[2]] and len(stored["decisions"]) == 5
    assert path.with_name(stored["previous_file"]["name"]).read_bytes() == after

    # The old text returns, but its archived decisions do not.
    write_deck(tmp_path, [AMARE, DARE], {})
    assert {label(source, saved, form)["review_status"] for form in ("amō", "amātum")} == {"open"}

    # Neither the copies nor the decision file can be replaced by an output.
    for target in (copy, path):
        kept = target.read_bytes()
        out = ("claims", "export-review", source, "--profile", saved, "--out", target)
        assert "protected" in cli(*out, exit_code=1)
        cli("preview", "--input", source, "--profile", saved, "--report-csv", target, exit_code=2)
        assert target.read_bytes() == kept
    for _ in range(2):  # Another file beside the decision file can be replaced as before.
        cli("preview", "--input", source, "--profile", saved, "--report-csv", f"{path}.report.json")


@pytest.mark.skipif(os.geteuid() == 0, reason="root can open every folder")
def test_a_sheet_that_is_reported_as_failed_is_not_there(tmp_path: Path) -> None:
    source, saved = stale_deck(tmp_path)
    folder = tmp_path / "wx"
    folder.mkdir()
    folder.chmod(0o333)
    try:
        out = ("claims", "export-review", source, "--profile", saved, "--all", "--out", folder / "sheet.csv")
        assert "Permission denied" in cli(*out, exit_code=1)
    finally:
        folder.chmod(0o755)
    assert not list(folder.iterdir())


def test_an_existing_sheet_is_refused_before_the_deck_is_read(tmp_path: Path) -> None:
    source, saved = stale_deck(tmp_path)
    source.write_bytes(b"not a deck")
    sheet = tmp_path / "sheet.csv"
    sheet.write_bytes(b"mine")
    shown = cli("claims", "export-review", source, "--profile", saved, "--out", sheet, exit_code=1)
    assert "The output already exists and may hold decisions" in shown and sheet.read_bytes() == b"mine"


def test_every_entry_is_listed_before_a_write(tmp_path: Path) -> None:
    source, saved = stale_deck(tmp_path)
    base = ["claims", "archive-stale", str(source), "--profile", str(saved)]
    digests = [entry["entry_sha256"] for entry in archive(source, saved)["entries"]]
    unknown = CliRunner().invoke(app, [*base, "--entry", "0" * 64, "--json"])
    assert unknown.exit_code == 1 and list(json.loads(unknown.stdout)) == ["diagnostics"]
    assert [entry["entry_sha256"] for entry in json.loads(unknown.stderr)["entries"]] == digests
    text = CliRunner().invoke(app, [*base, "--all"])
    assert text.exit_code == 0 and text.stdout.index(digests[1]) < text.stdout.index("archived:")


@pytest.mark.parametrize("fault", ["identity", "id", "tag"])
def test_nothing_is_archived_while_a_note_cannot_be_read(tmp_path: Path, fault: str) -> None:
    """The decisions of such a note only look stale."""
    if fault == "tag":
        deck = profile({}, **GUID, include_source_tag="Verb")
        source, saved = package(tmp_path, [("n0", "Verb", *AMARE)], deck)
    else:
        source, saved = write_deck(tmp_path, [AMARE], {})
        if fault == "identity":
            profile({}, source_identity={"strategy": "manifest"}).save(saved)
            cards(source, saved, "--approve-scope", "--approve-allocation", "0")
        else:
            cards(source, saved, "--approve-scope")
    record(source, saved, {"amātum": "accepted", "amō": "withheld"})
    if fault == "tag":
        package(tmp_path, [("n0", "Cicero&Livius", *AMARE)], deck)
    else:
        old, new = ("Bedeutung", "lieben") if fault == "identity" else ("n0,", ",")
        source.write_text(source.read_text().replace(old, new))
    path = Path(f"{source}.claims.json")
    before = path.read_bytes()
    expected = {"identity": "identity decision", "id": "row 2", "tag": "note 2"}[fault]
    for options in ((), ("--all",)):
        assert expected in str(archive(source, saved, *options, exit_code=1))
    assert path.read_bytes() == before


@pytest.mark.parametrize("tag", [None, "Verb"])
def test_a_verb_that_loses_its_word_class_keeps_its_decisions(tmp_path: Path, tag: str | None) -> None:
    deck = profile({}, **GUID, include_source_tag=tag, nominal=NOMINAL)
    source, saved = package(tmp_path, [("n0", "Verb", *AMARE), ("n1", "Verb", *DARE)], deck)
    record(source, saved, {"amātum": "accepted", "datum": "accepted"})
    package(tmp_path, [("n0", "Alt", *AMARE), ("n1", "Verb", *DARE)], deck)
    path = Path(f"{source}.claims.json")
    before = path.read_bytes()
    assert archive(source, saved, "--all")["entries"] == [] and path.read_bytes() == before


def test_decisions_on_a_hidden_noun_or_adjective_are_not_archived(tmp_path: Path) -> None:
    deck, insula = profile({}, **GUID, nominal=NOMINAL), ("īnsula", "īnsula, īnsulae f.")

    def write(noun: str, adjective: str, deck: DeckProfile, first: tuple[str, str] = insula) -> tuple[Path, Path]:
        others = [("n1", noun, "mit", "mit, mitis f."), ("n2", adjective, "fortis", "fortis, forte")]
        return package(tmp_path, [("n0", noun, *first), *others, ("n3", "Grammatik", "Ablativ", "")], deck)

    source, saved = write("Substantiv", "Adjektiv", deck)
    record(source, saved, {"īnsulae": "accepted", "mit": "withheld", "forte": "accepted"})
    path = Path(f"{source}.claims.json")
    before = path.read_bytes()
    # No word class, nominal cards off, and usage notes, which refuse the second noun.
    for noun, adjective, changed in (
        ("Alt", "Alt", deck),
        ("Substantiv", "Adjektiv", profile({}, **GUID)),
        ("Substantiv", "Adjektiv", profile(**GUID, nominal=NOMINAL)),
    ):
        write(noun, adjective, changed)
        assert archive(source, saved, "--all")["entries"] == [] and path.read_bytes() == before
    write("Substantiv", "Adjektiv", deck, ("īnsula", "īnsula, īnsulārum f."))
    assert len(archive(source, saved, "--all")["archived"]) == 1


@pytest.mark.parametrize("changed", ["deck", "profile"])
def test_nothing_is_archived_if_the_deck_changes_meanwhile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    source, saved = stale_deck(tmp_path)
    path = Path(f"{source}.claims.json")
    before = path.read_bytes()

    def change() -> None:
        if changed == "profile":
            profile().save(saved)
        else:
            write_deck(tmp_path, [AMARE, DARE], {})

    def read(result: PrincipalPartExportResult) -> tuple[ReviewState, ...]:
        states = readings(result)
        change()
        return states

    monkeypatch.setattr("latinitas_cards.commands.claims.readings", read)
    assert "changed" in str(archive(source, saved, "--all", exit_code=1))
    assert path.read_bytes() == before


@pytest.mark.parametrize("failing", ["copy", "decisions"])
def test_an_interrupted_archive_leaves_the_decision_file_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    source, saved = stale_deck(tmp_path)
    path = Path(f"{source}.claims.json")
    before, move = path.read_bytes(), os.replace

    def interrupted(staged: Path, target: Path) -> None:
        if (Path(target) == path) == (failing == "decisions"):
            raise OSError("disk full")
        move(staged, target)

    monkeypatch.setattr("latinitas_cards.atomic_io.os.replace", interrupted)
    assert "disk full" in str(archive(source, saved, "--all", exit_code=1))
    assert path.read_bytes() == before
    assert not [name for name in tmp_path.iterdir() if name.name.startswith(".")]


def test_duplicates_are_archived_one_at_a_time_and_only_by_name(tmp_path: Path) -> None:
    source, saved = write_deck(tmp_path, [AMARE], {})
    cards(source, saved, "--approve-scope")
    record(source, saved, {"amō": "withheld"})
    path = Path(f"{source}.claims.json")
    (rejection,) = json.loads(path.read_text())["decisions"]
    acceptance = {**rejection, "decision": {**rejection["decision"], "status": "accepted"}}
    path.write_text(json.dumps({"version": 4, "decisions": [rejection, acceptance, rejection]}))
    listing = archive(source, saved)
    listed = listing["entries"]
    assert listing["stale_rejections"] == 0
    assert [(e["why"], e["form"], e["counts"]) for e in listed] == [
        ("duplicate", "amō", False),
        ("duplicate", "amō", False),
        ("duplicate", "amō", True),
    ]
    assert "cards can return" in listed[2]["note"] and "Another entry decides" in listed[1]["note"]
    assert archive(source, saved, "--all")["archived"] == []
    name, other = listed[0]["entry_sha256"], listed[1]["entry_sha256"]
    for kept in ([acceptance, rejection], [acceptance]):  # One of two identical entries stays at first.
        assert archive(source, saved, "--entry", name)["archived"] == [name]
        assert json.loads(path.read_text())["decisions"] == kept
    assert label(source, saved, "amō")["review_status"] == "accepted"

    assert {entry["reason"] for entry in json.loads(path.read_text())["archived"]} == {"duplicate"}

    path.write_text(json.dumps({"version": 4, "decisions": [rejection, acceptance]}))
    before = path.read_bytes()
    assert "must stay" in str(archive(source, saved, "--entry", name, "--entry", other, exit_code=1))
    assert path.read_bytes() == before


def test_a_decision_that_only_the_tag_filter_hides_is_not_archived(tmp_path: Path) -> None:
    deck = {**GUID, "target_deck": "Eigenes Deck", "include_source_tag": "Verb"}
    texts = (AMARE, DARE, ("legere", "legere, legō, lēgī, lēctum (selten)"))
    source, saved = package(tmp_path, [(f"n{i}", "Verb", *text) for i, text in enumerate(texts)], profile({}, **deck))
    # v0.5.0 stored this fingerprint, which contains the deck name and the filter.
    stored = {label(source, saved, form)["fingerprint"]: status for form, status in HIDDEN.items()}
    entries = [
        {"base_fingerprint": f, "decision": {"claim_fingerprint": f, "status": s, "reviewer": "R", "reason": "x"}}
        for f, s in stored.items()
    ]
    path = Path(f"{source}.claims.json")
    path.write_text(json.dumps({"version": 1, "decisions": entries}))
    # The filter now leaves both notes out, and usage notes also refuse the second one.
    tags = ("Verb", "Alt", "Alt")
    notes = [(f"n{i}", tag, *text) for i, (tag, text) in enumerate(zip(tags, texts, strict=True))]
    package(tmp_path, notes, profile(**deck))
    listed = json.loads(cli("claims", "list", source, "--profile", saved, "--json"))
    assert [d["code"] for d in listed["diagnostics"]] == ["stale", "stale"]
    before = path.read_bytes()
    assert archive(source, saved, "--all")["entries"] == [] and path.read_bytes() == before


@pytest.mark.parametrize("name,decisions", [("claim-archive.json", 1), ("claim-decisions.json", 2)])
def test_the_contract_files_are_read_and_written_as_they_are(name: str, decisions: int) -> None:
    path = CONTRACT / name
    sidecar = load_sidecar(path)
    assert json.loads(sidecar.model_dump_json()) == json.loads(path.read_text())
    assert len(sidecar.decisions) == decisions
