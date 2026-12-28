"""Packages in Anki's newer format, damaged packages and hostile names, through the public commands."""

import json
import re
import shutil
import sqlite3
import subprocess
import sys
import tracemalloc
import zipfile
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import click
import pytest
import zstandard
from nominal_cards_test import NOMINAL
from skip_report_test import GUID, Note, package, profile
from typer.testing import CliRunner
from verb_parsing_test import record

from latinitas_cards import sources
from latinitas_cards.cli import app

NOTES: list[Note] = [
    ("g1", "Verb", "amāre", "amāre, amō, amāvī, amātum"),
    ("g2", "Verb", "dare", "dare, dō, dedī, datum"),
    ("g3", "Substantiv", "rosa", "rosa, rosae f."),
    ("g4", "Grammatik", "Kasus", "x"),
]
COMPRESS = zstandard.ZstdCompressor().compress
FRESH = ("--approve-fresh-import", "--approve-fresh-nominal-import")
# Shaped like Anki's own tables: without the collation, newer SQLite cannot read ``fields``.
NEWER_TABLES = """
CREATE TABLE notetypes (id INTEGER NOT NULL PRIMARY KEY, name TEXT NOT NULL COLLATE unicase, config BLOB NOT NULL);
CREATE TABLE fields (ntid INTEGER NOT NULL, ord INTEGER NOT NULL, name TEXT NOT NULL COLLATE unicase,
  config BLOB NOT NULL, PRIMARY KEY (ntid, ord)) WITHOUT ROWID;
CREATE UNIQUE INDEX idx_fields_name_ntid ON fields (name, ntid);
"""


def invoke(*arguments: object) -> tuple[int, str, str]:
    result = CliRunner().invoke(app, [str(argument) for argument in arguments])
    assert result.exception is None or isinstance(result.exception, SystemExit), repr(result.exception)
    return result.exit_code, click.unstyle(result.stdout), click.unstyle(result.stderr)


def older(folder: Path) -> Path:
    folder.mkdir(exist_ok=True)
    settings = profile(**GUID, nominal={**NOMINAL, "recipes": ["nominal_completion"]})
    return package(folder, NOTES, settings)[0]


def changed(database: bytes, folder: Path, edit: Callable[[sqlite3.Connection], object]) -> bytes:
    path = folder / "changed.anki2"
    path.write_bytes(database)
    with closing(sqlite3.connect(path)) as con, con:
        con.create_collation("unicase", lambda left, right: (left > right) - (left < right))
        edit(con)
    data = path.read_bytes()
    path.unlink()
    return data


def collection_of(source: Path) -> bytes:
    with zipfile.ZipFile(source) as archive:
        return archive.read("collection.anki2")


def newer_collection(source: Path) -> bytes:
    def convert(con: sqlite3.Connection) -> None:
        con.execute("PRAGMA journal_mode = wal")  # As in Anki's own file, so that changes wait outside it.
        models = json.loads(con.execute("SELECT models FROM col").fetchone()[0])
        con.executescript("UPDATE col SET models = '';" + NEWER_TABLES)
        for identity, model in models.items():
            con.execute("INSERT INTO notetypes VALUES (?, ?, X'')", (identity, model["name"]))
            fields = [(identity, order, field["name"]) for order, field in enumerate(model["flds"])]
            con.executemany("INSERT INTO fields VALUES (?, ?, ?, X'')", fields)
        # A deck export keeps the fields of note types that it leaves out.
        con.execute("INSERT INTO fields VALUES (99, 0, 'Vorderseite', X'')")

    return changed(collection_of(source), source.parent, convert)


def placeholder(source: Path) -> bytes:
    """What Anki puts next to the collection, so that old versions ask people to update."""
    note = "Please update to the latest Anki version\x1f\x1f"
    return changed(collection_of(source), source.parent, lambda con: con.execute("UPDATE notes SET flds = ?", (note,)))


def write(path: Path, *members: tuple[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members:
            archive.writestr(name, data)
    return path


def make_newer(source: Path, frame: bytes | None = None) -> Path:
    """Replace a package by the same deck in the newer format, with the placeholder in front."""
    if frame is None:  # Anki does not declare the size.
        packer = zstandard.ZstdCompressor().compressobj()
        frame = packer.compress(newer_collection(source)) + packer.flush()
    return write(
        source,
        ("collection.anki2", placeholder(source)),
        ("meta", b"\x08\x03"),
        ("collection.anki21b", frame),
        ("media", b""),
    )


def test_both_formats_of_a_deck_give_the_same_notes_cards_and_bytes(tmp_path: Path) -> None:
    outputs = []
    for folder, convert in ((tmp_path / "older", False), (tmp_path / "newer", True)):
        source = older(folder)
        if convert:
            make_newer(source)
        before = source.read_bytes()
        saved, output = folder / "profile.json", folder / "out.csv"
        note_type = json.loads(saved.read_bytes())["note_type"]
        fields = (
            "--note-type",
            note_type,
            "--lexical-entry-field",
            "Latein",
            "--principal-parts-field",
            "Konstruktion_Hinweise",
        )
        seen = [
            invoke("setup", "--input", source, "--profile", folder / "new.json", *fields, "--non-interactive"),
            invoke("preview", "--input", source, "--profile", saved),
            invoke("preview", "--input", source, "--profile", saved, "--json"),
            invoke("inspect", "--input", source),
            invoke("generate", "--input", source, "--profile", saved, "--output", output, *FRESH),
        ]
        assert [code for code, _, _ in seen] == [0] * len(seen), seen
        assert source.read_bytes() == before
        texts = [text.replace(str(folder), "FOLDER") for _, *streams in seen for text in streams]
        written = {
            path.name: path.read_bytes() for path in folder.iterdir() if path != source and path.suffix != ".lock"
        }
        outputs.append((texts, written))
    assert outputs[0] == outputs[1]
    exported = outputs[1][1]
    assert "amāvī" in exported["out.csv"].decode() and "rosae" in exported["out.nominal.csv"].decode()
    assert "latest Anki version" not in "".join(outputs[1][0])


def test_decisions_on_the_older_package_count_after_a_newer_export_replaces_it(tmp_path: Path) -> None:
    source, saved = older(tmp_path), tmp_path / "profile.json"
    record(source, saved, {"amātum": "accepted", "dedī": "withheld"})
    listed = invoke("claims", "list", source, "--profile", saved, "--json")
    arguments = ("generate", "--input", source, "--profile", saved, "--output", tmp_path / "out.csv")
    assert invoke(*arguments, *FRESH)[0] == 0
    first = (tmp_path / "out.csv").read_bytes()
    make_newer(source)
    assert invoke("claims", "list", source, "--profile", saved, "--json") == listed
    assert invoke(*arguments)[0] == 0
    assert (tmp_path / "out.csv").read_bytes() == first


def test_the_older_collection_is_read_whatever_the_order_in_the_package(tmp_path: Path) -> None:
    source = older(tmp_path)
    members = (("collection.anki2", placeholder(source)), ("collection.anki21", collection_of(source)))
    write(source, *members, ("meta", b"\x08\x02"))
    _, shown, _ = invoke("inspect", "--input", source)
    assert "amāvī" in shown and "latest Anki version" not in shown


def test_helper_files_of_macos_and_damage_in_unused_columns_do_not_stop_inspect(tmp_path: Path) -> None:
    source = older(tmp_path)
    data = changed(
        collection_of(source), tmp_path, lambda con: con.execute("UPDATE notes SET tags = CAST(X'FF' AS TEXT)")
    )
    for helper in ("__MACOSX/._collection.anki2", "._collection.anki2"):
        write(source, (helper, b"Mac OS X"), ("collection.anki2", data))
        code, shown, _ = invoke("inspect", "--input", source)
        assert code == 0 and "amāvī" in shown


def test_unused_views_do_not_delay_a_command(tmp_path: Path) -> None:
    source = older(tmp_path)
    # SQLite needs minutes to list the columns of these views.
    views = "".join(f"CREATE VIEW v{n + 1} AS SELECT a.x FROM v{n} a, v{n} b;" for n in range(400))
    script = "CREATE VIEW v0 AS SELECT 1 AS x;" + views
    write(source, ("collection.anki2", changed(collection_of(source), tmp_path, lambda con: con.executescript(script))))
    command = [sys.executable, "-m", "latinitas_cards", "inspect", "--input", str(source)]
    assert subprocess.run(command, capture_output=True, timeout=25, check=False).returncode == 0


def damaged(source: Path, kind: str) -> None:
    whole, folder = source.read_bytes(), source.parent
    legacy, modern = collection_of(source), newer_collection(source)
    frame = COMPRESS(modern)
    # A frame of this length declares its size, less 256, in the two bytes after its fifth.
    assert int.from_bytes(frame[5:7], "little") + 256 == len(modern)
    if kind in {"empty", "text", "cut", "nearly whole"}:
        source.write_bytes({"empty": b"", "text": b"no package", "cut": whole[:200], "nearly whole": whole[:-10]}[kind])
    elif kind == "wrong position of the file list":
        end = whole.rindex(b"PK\5\6")
        source.write_bytes(whole[: end + 16] + (len(whole) * 2).to_bytes(4, "little") + whole[end + 20 :])
    elif kind == "no collection":
        write(source, ("media", b"{}"))
    elif kind == "only placeholder":
        write(source, ("meta", b"\x08\x03"), ("collection.anki2", placeholder(source)))
    elif kind == "byte in a table definition":
        write(source, ("collection.anki2", legacy.replace(b"TABLE notes (", b"TABLE notes \xbf")))
    elif kind.startswith("frame"):
        wrong = {
            "frame cut": COMPRESS(modern + bytes(256 * 1024))[:-1],
            "frame with a wrong size": frame[:5] + (len(modern) - 247).to_bytes(2, "little") + frame[7:],
            "frame without a database": COMPRESS(b"no database" * 99),
        }
        make_newer(source, wrong[kind])
    else:
        sql, database = {
            "no notes": ("DROP TABLE notes", legacy),
            "no note types": ("DROP TABLE notetypes", modern),
            "binary fields": ("UPDATE notes SET flds = X'FF00'", legacy),
            "missing fields": ("UPDATE notes SET flds = NULL", legacy),
            "text as note type ID": ("UPDATE notes SET mid = 'abc'", legacy),
            "binary name": ("UPDATE notetypes SET name = CAST(name AS BLOB)", modern),
            "view as table": ("ALTER TABLE notes RENAME TO kept; CREATE VIEW notes AS SELECT * FROM kept", legacy),
            "view in capitals": (
                "ALTER TABLE notes RENAME TO kept; CREATE VIEW notes AS SELECT * FROM kept; PRAGMA writable_schema = 1;"
                "UPDATE sqlite_master SET type = 'VIEW' WHERE type = 'view'",
                legacy,
            ),
            "computed column": ("ALTER TABLE notes ADD COLUMN more AS (hex(zeroblob(9)))", legacy),
            "list as models": ("UPDATE col SET models = '[]'", legacy),
            "endless brackets": (f"UPDATE col SET models = '{'[' * 100_000}'", legacy),
            "endless number": (f"UPDATE col SET models = '{'9' * 5_000}'", legacy),
        }[kind]
        edited = changed(database, folder, lambda con: con.executescript(sql))
        if database is modern:
            make_newer(source, COMPRESS(edited))
        else:
            write(source, ("collection.anki2", edited))


KINDS = (
    *("empty", "text", "cut", "nearly whole", "wrong position of the file list", "no collection", "only placeholder"),
    *("frame cut", "frame with a wrong size", "frame without a database"),
    *("no notes", "no note types", "binary fields", "missing fields", "text as note type ID", "binary name"),
    *(
        "view as table",
        "view in capitals",
        "computed column",
        "list as models",
        "endless brackets",
        "endless number",
        "byte in a table definition",
    ),
)


@pytest.mark.parametrize("kind", KINDS)
def test_every_kind_of_damage_gives_one_message(tmp_path: Path, kind: str) -> None:
    source = older(tmp_path)
    damaged(source, kind)
    code, shown, error = invoke("inspect", "--input", source)
    assert (code, shown, error.count("\n")) == (2, "", 1) and f"'{source.name}'" in error
    assert "this computer" not in error
    assert invoke("setup", "--input", source, "--profile", tmp_path / "new.json", "--non-interactive") == (2, "", error)


@pytest.mark.parametrize("kind", ["cut", "text as note type ID"])
def test_a_damaged_package_gives_one_message_in_every_command(tmp_path: Path, kind: str) -> None:
    source, saved = older(tmp_path), tmp_path / "profile.json"
    damaged(source, kind)
    corpus = tmp_path / "corpus.xml"
    corpus.write_text("<usfx><book id='GEN'/><c n='1'/><v n='1'>In principio erat verbum</v><ve/></usfx>")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    given, deck, out = ("--input", source), ("--profile", saved), ("--output", tmp_path / "out.apkg")
    field = ("--source-field", "Latein")

    _, _, error = invoke("inspect", *given)
    for command in (
        ("preview", *given, *deck),
        ("generate", *given, *deck, *out),
        ("split", *given, *out, *field),
        ("split", *given, *out, *field, "--output-format", "apkg"),
    ):
        assert invoke(*command) == (2, "", error), command
    for clozes in (("preview", *given), ("generate", *given, *out)):
        code, shown, text = invoke(*clozes, "--usfx", corpus)
        assert (code, shown) == (2, "") and text.endswith(error)
    code, shown, _ = invoke("validate", *given, "--usfx", corpus)
    assert code == 1 and source.name in shown

    message = error.removeprefix("Error: ").rstrip("\n")
    for machine in (
        ("setup", *given, "--profile", tmp_path / "new.json", "--non-interactive"),
        ("preview", *given, *deck),
    ):
        code, shown, error = invoke(*machine, "--json")
        assert (code, shown, json.loads(error)) == (2, "", {"status": "error", "message": message})
    code, shown, _ = invoke("claims", "inspect", source, "--json")
    assert code == 1 and json.loads(shown)["diagnostics"][0]["message"] == message
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_claims_inspect_refuses_a_damaged_cards_table_and_names_the_newer_format(tmp_path: Path) -> None:
    source = older(tmp_path)

    def complete(con: sqlite3.Connection) -> None:
        models = json.loads(con.execute("SELECT models FROM col").fetchone()[0])
        models = {identity: {**model, "tmpls": []} for identity, model in models.items()}
        con.execute("UPDATE col SET models = ?", (json.dumps(models),))

    write(source, ("collection.anki2", changed(collection_of(source), tmp_path, complete)))
    code, shown, _ = invoke("claims", "inspect", source, "--json")  # The synthetic package has no cards table.
    assert code == 1 and source.name in json.loads(shown)["diagnostics"][0]["message"]
    make_newer(source)
    code, shown, _ = invoke("claims", "inspect", source, "--check", "--json")
    assert code == 1 and "Support older Anki versions" in json.loads(shown)["diagnostics"][-1]["message"]
    nested = f"UPDATE col SET models = '{'[' * 100_000}'"
    edited = changed(newer_collection(older(tmp_path)), tmp_path, lambda con: con.executescript(nested))
    make_newer(source, COMPRESS(edited))
    code, shown, _ = invoke("claims", "inspect", source, "--check", "--json")
    assert code == 1 and json.loads(shown)["diagnostics"]


HOSTILE = "\x1b[31mrot\x1b[0m\x07\x9b2J\r‮ [bold]fett[/bold] [/nope] \ud800"


def test_no_name_or_value_controls_the_terminal_or_acts_as_markup(tmp_path: Path) -> None:
    source = older(tmp_path)

    def rename(con: sqlite3.Connection) -> None:
        fields = [{"name": f"{name}{HOSTILE}"} for name in ("Latein", "Hinweise", "Deutsch")]
        model = {"name": f"Typ{HOSTILE}", "flds": fields, "tmpls": [{"name": f"Karte{HOSTILE}"}], "css": HOSTILE}
        con.execute("UPDATE col SET models = ?", (json.dumps({"1": model}),))
        con.execute("DELETE FROM notes WHERE mid = 2")
        con.execute("UPDATE notes SET flds = ?", (HOSTILE.replace("\ud800", "") + "\x1fb\x1fc",))

    data = changed(collection_of(source), tmp_path, rename)
    hostile = write(tmp_path / "Deck \x1b[31m\x9b[bold][_nope].apkg", ("collection.anki2", data))
    table = tmp_path / "Tabelle \x1b[31m[bold].csv"
    table.write_text(f'"Kopf {HOSTILE[:-1]}",B\n"Wert {HOSTILE[:-1]}",b\n', newline="")
    broken = tmp_path / "Kaputt\n\x1b[31m\x9b[bold][_nope].apkg"
    broken.write_bytes(b"")
    controls = re.compile("[\x00-\x09\x0b-\x1f\x7f-\x9f‮]")
    field = f"Latein{HOSTILE}"
    for arguments, expected in (
        ((hostile,), 0),
        ((hostile, "--fields", field), 0),
        ((table,), 0),
        ((broken,), 2),
    ):
        result = CliRunner().invoke(app, ["inspect", "--input", *map(str, arguments)], env={"COLUMNS": "400"})
        assert result.exit_code == expected, result.output + repr(result.exception)
        shown = click.unstyle(result.output)
        assert not controls.search(shown), repr(shown)
        assert "\\x1b[31m" in shown and "[bold]" in shown
        if expected == 0:
            assert "--fields" not in arguments or shown.count("Latein") == 3
            assert "[/bold] [/nope]" in shown and "\\x07\\x9b2J" in shown and "\\u202e" in shown
    # A profile cannot store such a name. As for an unreadable file, that is one line with the file name.
    for source in (hostile, broken):
        code, _, error = invoke("setup", "--input", source, "--profile", tmp_path / "new.json", "--non-interactive")
        assert code == 2 and error.count("\n") == 1 and not controls.search(error) and "\\x1b[31m" in error


def test_a_repeated_or_empty_field_name_stops_only_the_commands_that_need_names(tmp_path: Path) -> None:
    source = older(tmp_path)

    def add_type(con: sqlite3.Connection) -> None:
        models = json.loads(con.execute("SELECT models FROM col").fetchone()[0])
        models["99"] = {"name": "Doppelt", "flds": [{"name": "Wort"}, {"name": "Wort"}, {"name": ""}]}
        con.execute("UPDATE col SET models = ?", (json.dumps(models),))

    write(source, ("collection.anki2", changed(collection_of(source), tmp_path, add_type)))
    code, shown, _ = invoke("inspect", "--input", source)
    assert code == 0 and "Doppelt" in shown and "amāvī" in shown
    assert "duplicate field names" in invoke("preview", "--input", source, "--profile", tmp_path / "profile.json")[2]


def test_a_full_disk_is_not_reported_as_a_damaged_package(tmp_path: Path) -> None:
    source = older(tmp_path)
    refused = pytest.raises(sources.CanonicalSourceError, match="this computer .*full")
    with refused, sources.open_collection(source) as collection:
        collection.con.execute("PRAGMA max_page_count = 1")
        collection.con.execute("CREATE TABLE more AS SELECT zeroblob(1000000)")


def test_unpacking_stops_at_its_limit_without_holding_more(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, limit, whole = older(tmp_path), 1024 * 1024, 64 * 1024 * 1024
    monkeypatch.setattr(sources, "_MAX_COLLECTION_BYTES", limit)
    streaming = zstandard.ZstdCompressor(write_content_size=False).compressobj()
    frames = (COMPRESS(bytes(whole)), streaming.compress(bytes(whole)) + streaming.flush())
    packages = [write(tmp_path / f"{number}.apkg", ("collection.anki21b", f)) for number, f in enumerate(frames)]
    # Python unpacks each bzip2 chunk whole, before it cuts it to the size that the package declares.
    with zipfile.ZipFile(source, "w", zipfile.ZIP_BZIP2) as archive:
        archive.writestr("collection.anki2", bytes(whole))
    source.write_bytes(source.read_bytes().replace(whole.to_bytes(4, "little"), (4096).to_bytes(4, "little")))
    packages.append(source)
    for source, reason in zip(packages, ("too large", "too large", "unusual compression"), strict=True):
        for command in (
            ("inspect", "--input", source),
            ("setup", "--input", source, "--non-interactive", "--profile", tmp_path / "new.json"),
            ("split", "--input", source, "--output", tmp_path / "out.csv", "--source-field", "Latein"),
        ):
            tracemalloc.start()
            code, _, error = invoke(*command)
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            assert code == 2 and reason in error
            assert peak < whole / 2, command


def shifted(package: bytes, distance: int) -> bytes:
    """Move the listed positions of all files but the last, so that they stay right after a moved list."""
    entries = [match.start() for match in re.finditer(b"PK\1\2", package)][:-1]
    for entry in entries:
        position = int.from_bytes(package[entry + 42 : entry + 46], "little") + distance
        package = package[: entry + 42] + position.to_bytes(4, "little") + package[entry + 46 :]
    return package


def test_a_newer_package_can_be_rewritten_and_a_damaged_member_keeps_the_earlier_output(tmp_path: Path) -> None:
    source, output = older(tmp_path), tmp_path / "out.apkg"

    def complete(con: sqlite3.Connection) -> None:
        for column in ("usn", "csum", "flags", "mod", "sfld", "data"):
            con.execute(f"ALTER TABLE notes ADD COLUMN {column} DEFAULT 0")
        con.execute(
            "CREATE TABLE cards (id INTEGER PRIMARY KEY, nid, did, ord, mod, usn, type, queue, due, ivl, factor, reps,"
            " lapses, left, odue, odid, flags, data)"
        )
        con.execute("DELETE FROM notes WHERE mid = 2")
        # Anki keeps a trigger that somebody added to the collection.
        con.execute("CREATE TRIGGER added AFTER INSERT ON notes BEGIN UPDATE notes SET tags = 'fired'; END")

    make_newer(source, COMPRESS(changed(newer_collection(source), tmp_path, complete)))
    arguments = ("--input", source, "--output", output, "--source-field", "Konstruktion_Hinweise")
    assert invoke("split", *arguments, "--output-format", "apkg")[0] == 0
    _, shown, _ = invoke("inspect", "--input", output, "--head", "20")
    assert "amātum" in shown and "latest Anki version" not in shown and shown.count("latinitas") == 0
    # Other programs read only this file, so no change may wait outside it.
    database = tmp_path / "rewritten.anki2"
    with zipfile.ZipFile(output) as archive:
        frame = archive.read("collection.anki21b")
    database.write_bytes(zstandard.ZstdDecompressor().decompressobj().decompress(frame))
    with closing(sqlite3.connect(database)) as con:
        assert con.execute("SELECT count(*) FROM notes").fetchone()[0] > 3
        assert con.execute("SELECT count(*) FROM notes WHERE tags = 'fired'").fetchone()[0] == 0

    # Change one stored byte of a media file, so that only its checksum is wrong.
    whole = shutil.copyfile(output, tmp_path / "whole.apkg")
    shutil.copyfile(whole, source)
    with zipfile.ZipFile(source, "a") as archive:
        archive.writestr("0", b"sound of a word")
    source.write_bytes(source.read_bytes().replace(b"sound of a word", b"sound of a wurd"))
    output.write_bytes(b"earlier export")
    before = sorted(tmp_path.iterdir())
    code, _, error = invoke("split", *arguments, "--output-format", "apkg")
    assert code == 2 and source.name in error
    assert output.read_bytes() == b"earlier export" and sorted(tmp_path.iterdir()) == before
    # Python unpacks bzip2 without a limit, so such a member is refused unread.
    shutil.copyfile(whole, source)
    with zipfile.ZipFile(source, "a") as archive:
        archive.writestr("0", b"sound", zipfile.ZIP_BZIP2)
    code, _, error = invoke("split", *arguments, "--output-format", "apkg")
    assert code == 2 and "unusual compression" in error and output.read_bytes() == b"earlier export"
    # Only the media file has a position before the start of the package.
    with zipfile.ZipFile(whole, "a") as archive:
        archive.writestr("0", b"sound")
    data = whole.read_bytes()
    entry, end = data.rindex(b"PK\1\2"), data.rindex(b"PK\5\6")
    listed = int.from_bytes(data[end + 16 : end + 20], "little") + 4096
    moved = (
        data[: entry + 42] + bytes(4) + data[entry + 46 : end + 16] + listed.to_bytes(4, "little") + data[end + 20 :]
    )
    source.write_bytes(shifted(moved, 4096))
    code, _, error = invoke("split", *arguments, "--output-format", "apkg")
    assert code == 2 and "is damaged" in error and output.read_bytes() == b"earlier export"


@pytest.mark.parametrize("command", ["split to CSV", "split", "generate"])
def test_the_source_package_is_never_the_output(tmp_path: Path, command: str) -> None:
    source, corpus, link = older(tmp_path), tmp_path / "corpus.xml", tmp_path / "link.apkg"
    corpus.write_text("<usfx><book id='GEN'/><c n='1'/><v n='1'>In principio erat verbum</v><ve/></usfx>")
    link.symlink_to(source)
    before = source.read_bytes()
    arguments = {
        "split to CSV": ("split", "--source-field", "Latein"),
        "split": ("split", "--source-field", "Latein", "--output-format", "apkg"),
        "generate": ("generate", "--usfx", corpus, "--anki-front", "Latein", "--new-field", "Deutsch"),
    }[command]
    for output in (source, link):
        code, _, error = invoke(*arguments, "--input", source, "--output", output)
        assert code == 2 and "source deck" in error and source.read_bytes() == before


def test_a_rewritten_package_replaces_the_file_behind_a_link_and_keeps_its_mode(tmp_path: Path) -> None:
    source, target, link = older(tmp_path), tmp_path / "target.apkg", tmp_path / "link.apkg"
    corpus = tmp_path / "corpus.xml"
    corpus.write_text("<usfx><book id='GEN'/><c n='1'/><v n='1'>In principio rosa erat</v><ve/></usfx>")
    target.write_bytes(b"earlier export")
    target.chmod(0o640)
    link.symlink_to(target)
    arguments = ("--input", source, "--usfx", corpus, "--anki-front", "Latein")
    assert invoke("generate", *arguments, "--new-field", "Deutsch", "--output", link)[0] == 0
    assert link.is_symlink() and zipfile.is_zipfile(target) and target.stat().st_mode & 0o777 == 0o640


def test_the_cloze_preview_shows_controls_of_a_deck_as_text(tmp_path: Path) -> None:
    source, corpus = older(tmp_path), tmp_path / "corpus.xml"
    corpus.write_text("<usfx><book id='GEN'/><c n='1'/><v n='1'>In principio rosa erat</v><ve/></usfx>")
    data = changed(
        collection_of(source),
        tmp_path,
        lambda con: con.execute("UPDATE notes SET flds = replace(flds, 'rosa', 'rosa' || char(0x85))"),
    )
    write(source, ("collection.anki2", data))
    code, shown, _ = invoke("preview", "--input", source, "--usfx", corpus, "--anki-front", "Latein")
    assert code == 0 and "rosa\\x85" in shown and "\x85" not in shown
