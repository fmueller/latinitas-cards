"""Closed synthetic SQLite acquisition; native decoder evidence is a separate recipe."""

import hashlib
import json
import sqlite3
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from card_lifecycle_test import generated
from typer.testing import CliRunner

from latinitas_cards.cli import app
from latinitas_cards.destination_state import load_state, schema_contract
from latinitas_cards.identity import derive_latinitas_id
from latinitas_cards.reference_templates import (
    REFERENCE_BACK_VARIANTS,
    REFERENCE_CARD_CSS,
    REFERENCE_CARD_TEMPLATES,
    REFERENCE_NOTE_TYPE_FIELDS,
)

EMPTY_FILTERED_DECK = (
    "INSERT INTO decks(id,name,common,kind) VALUES (2,'Custom Study','{}','{\"kind\":\"filtered\",\"config_id\":0}');"
)


@pytest.fixture
def backup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, str]:
    from latinitas_cards import destination_capture

    def decode(module: str, message: str, value: bytes) -> Any:
        try:
            data = json.loads(value)
        except ValueError as exc:
            raise ValueError("invalid native protobuf config") from exc
        if message == "Deck.KindContainer":
            return SimpleNamespace(
                WhichOneof=lambda name: data["kind"], normal=SimpleNamespace(config_id=data["config_id"])
            )
        return SimpleNamespace(**data)

    monkeypatch.setattr(destination_capture, "_decode", decode)
    path = tmp_path / "closed backup ? ü.anki2"
    note = generated()
    fields = dict(note.to_anki_fields())
    fields["Personal Notes"] = "private ü"
    with sqlite3.connect(path) as db:
        db.executescript(
            "CREATE TABLE col (id INTEGER PRIMARY KEY, ver INTEGER); INSERT INTO col VALUES (1,18);"
            "CREATE TABLE notetypes (id INTEGER PRIMARY KEY,name TEXT,config BLOB);"
            "CREATE TABLE fields (ntid INTEGER,ord INTEGER,name TEXT,config BLOB);"
            "CREATE TABLE templates (ntid INTEGER,ord INTEGER,name TEXT,config BLOB);"
            "CREATE TABLE notes (id INTEGER PRIMARY KEY,guid TEXT,mid INTEGER,flds TEXT,tags TEXT);"
            "CREATE TABLE cards (id INTEGER PRIMARY KEY,nid INTEGER,did INTEGER,ord INTEGER,queue INTEGER,due INTEGER);"
            "CREATE TABLE revlog (id INTEGER PRIMARY KEY,cid INTEGER,ivl INTEGER);"
            "CREATE TABLE decks (id INTEGER PRIMARY KEY,name TEXT,common BLOB,kind BLOB);"
            "CREATE TABLE deck_config (id INTEGER PRIMARY KEY,name TEXT,config BLOB);"
            "CREATE TABLE config (key TEXT,val BLOB);"
        )
        db.execute(
            "INSERT INTO notetypes VALUES (10,'Latinitas',?)",
            (json.dumps({"css": REFERENCE_CARD_CSS, "kind": 0}).encode(),),
        )
        db.executemany(
            "INSERT INTO fields VALUES (10,?,?,?)",
            [(i, name, b"{}") for i, name in enumerate(REFERENCE_NOTE_TYPE_FIELDS)],
        )
        db.executemany(
            "INSERT INTO templates VALUES (10,?,?,?)",
            [
                (t.slot.ordinal, t.slot.template_name, json.dumps({"q_format": t.front, "a_format": t.back}).encode())
                for t in REFERENCE_CARD_TEMPLATES
            ],
        )
        db.execute(
            "INSERT INTO notes VALUES (20,'native-guid',10,?,' source manual ')",
            ("\x1f".join(fields[n] for n in REFERENCE_NOTE_TYPE_FIELDS),),
        )
        db.execute("INSERT INTO cards VALUES (30,20,1,0,-1,987)")
        db.execute("INSERT INTO revlog VALUES (40,30,23)")
        db.execute("INSERT INTO decks VALUES (1,'Latin',?,?)", (b"{}", b'{"kind":"normal","config_id":1}'))
        db.execute("INSERT INTO deck_config VALUES (1,'Default',?)", (b"{}",))
        for table, names in {
            "col": "crt mod scm dty usn ls conf models decks dconf tags",
            "config": "usn mtime_secs",
            "notes": "mod usn sfld csum flags data",
            "cards": "mod usn type ivl factor reps lapses left odue odid flags data",
            "revlog": "usn ease lastIvl factor time type",
            "notetypes": "mtime_secs usn",
            "templates": "mtime_secs usn",
            "decks": "mtime_secs usn",
            "deck_config": "mtime_secs usn",
        }.items():
            for name in names.split():
                db.execute(f'ALTER TABLE {table} ADD COLUMN "{name}" DEFAULT 0')
    request = tmp_path / "selection.json"
    request.write_text(
        json.dumps(
            {
                "destination": "attested-original",
                "profile": "fixture-profile",
                "note_type_id": "10",
                "managed_set": {
                    "scope": "scope",
                    "members": [[note.latinitas_id, "scope", "entry", note.object_key]],
                },
            }
        )
    )
    return path, request, note.latinitas_id


def capture(backup: tuple[Path, Path, str], *extra: str) -> Any:
    path, request, _ = backup
    return CliRunner().invoke(app, ["managed", "capture", str(path), "--selection", str(request), *extra])


@pytest.mark.parametrize(
    ("version", "backs"), [("phrase-v1", ""), ("parsing-v1", ""), ("nominal-v1", "Card backs: inline-1\n")]
)
def test_capture_known_appended_and_parsing_layouts(backup: tuple[Path, Path, str], version: str, backs: str) -> None:
    from latinitas_cards.managed_layouts import layout_version

    path, _, _ = backup
    layout = layout_version(version)
    with sqlite3.connect(path) as db:
        previous = dict(
            zip(
                REFERENCE_NOTE_TYPE_FIELDS,
                db.execute("SELECT flds FROM notes").fetchone()[0].split("\x1f"),
                strict=True,
            )
        )
        fields = {name: previous.get(name, "") for name in layout.fields}
        if "Note Schema" in fields:
            fields["Note Schema"] = version
        db.execute("DELETE FROM fields")
        db.executemany(
            "INSERT INTO fields VALUES (10,?,?,?)", [(i, name, b"{}") for i, name in enumerate(layout.fields)]
        )
        db.execute("DELETE FROM templates")
        db.executemany(
            "INSERT INTO templates (ntid,ord,name,config) VALUES (10,?,?,?)",
            [
                (s.ordinal, s.template_name, json.dumps({"q_format": front, "a_format": back}).encode())
                for s, (front, back) in zip(layout.slots, layout.templates, strict=True)
            ],
        )
        db.execute("UPDATE notes SET flds=?", ("\x1f".join(fields[n] for n in layout.fields),))
        if version == "parsing-v1":
            db.execute("UPDATE cards SET ord=0")
            db.execute("DELETE FROM cards WHERE id != (SELECT MIN(id) FROM cards)")
    result = capture(backup, "--closed-backup", "--interval-confirmed")
    assert result.exit_code == 0, result.output
    # A layout with one published set of backs has no name to report.
    assert result.stderr == backs
    data = json.loads(result.stdout)
    assert data["schema"] == schema_contract("10", version)
    assert data["notes"][0]["guid"] == "native-guid"
    assert set(data["notes"][0]["fields"]) == set(layout.managed_fields)


def test_capture_names_the_published_backs(backup: tuple[Path, Path, str]) -> None:
    german, english = REFERENCE_BACK_VARIANTS["disclosure-de-1"], REFERENCE_BACK_VARIANTS["disclosure-en-1"]
    before = json.loads(capture(backup, "--closed-backup", "--interval-confirmed").stdout)
    for backs, name in (
        (REFERENCE_BACK_VARIANTS["inline-1"], "inline-1"),
        (german, "disclosure-de-1"),
        (english, "disclosure-en-1"),
        # One back that was missed by hand is no published set.
        ((*german[:9], REFERENCE_BACK_VARIANTS["inline-1"][9]), "custom"),
    ):
        with sqlite3.connect(backup[0]) as db:
            for template, back in zip(REFERENCE_CARD_TEMPLATES, backs, strict=True):
                config = json.dumps({"q_format": template.front, "a_format": back}).encode()
                db.execute("UPDATE templates SET config=? WHERE ord=?", (config, template.slot.ordinal))
        result = capture(backup, "--closed-backup", "--interval-confirmed")
        assert result.exit_code == 0, result.output
        assert result.stderr == f"Card backs: {name}\n"
        data = json.loads(result.stdout)
        assert [t["back_digest"] for t in data["schema"]["templates"]] == [
            hashlib.sha256(back.encode()).hexdigest() for back in backs
        ]
        assert data["notes"] == before["notes"]


def test_capture_requires_closed_fresh_attestations(backup: tuple[Path, Path, str]) -> None:
    result = capture(backup)
    assert result.exit_code == 1
    assert "closed backup" in result.output
    result = capture(backup, "--closed-backup")
    assert result.exit_code == 1
    assert "interval" in result.output


def test_capture_and_adopt_actual_rows(backup: tuple[Path, Path, str], tmp_path: Path) -> None:
    path, _, identity = backup
    before = path.read_bytes()
    result = capture(backup, "--closed-backup", "--interval-confirmed")
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["schema"] == schema_contract("10")
    assert data["artifact_sha256"] == hashlib.sha256(before).hexdigest()
    note = data["notes"][0]
    assert note["identity"] == identity
    assert note["guid"] == "native-guid" and note["local_id"] == "20"
    assert note["cards"]["rows"] == [
        {
            "id": "30",
            "nid": 20,
            "did": 1,
            "ord": 0,
            "queue": -1,
            "due": 987,
            "ordinal": 0,
            "template_name": "Completion Present",
            "semantic_key": "principal_part_completion:present_1s",
            "suspended": True,
            **dict.fromkeys(
                ["mod", "usn", "type", "ivl", "factor", "reps", "lapses", "left", "odue", "odid", "flags", "data"], 0
            ),
        }
    ]
    assert note["history"]["rows"] == [
        {"id": "40", "cid": 30, "ivl": 23, **dict.fromkeys(["usn", "ease", "lastIvl", "factor", "time", "type"], 0)}
    ]
    assert "Personal Notes" not in note["fields"]
    assert note["personal_digest"] == hashlib.sha256("private ü".encode()).hexdigest()
    assert path.read_bytes() == before
    assert set(data["export_options"]["tables"]) == {
        "col",
        "config",
        "notes",
        "cards",
        "revlog",
        "notetypes",
        "fields",
        "templates",
        "decks",
        "deck_config",
    }
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(result.stdout)
    ownership = tmp_path / "ownership.json"
    ownership.write_text(
        json.dumps(
            {identity: {"source_tags": ["source"], "configured_tags": [], "keep_tags": ["manual"], "keep_fields": []}}
        )
    )
    state = tmp_path / "baseline.json"
    runner = CliRunner()
    args = [
        "managed",
        "adopt",
        str(snapshot),
        "--ownership",
        str(ownership),
        "--review",
        "per-note origins reviewed",
        "--state",
        str(state),
    ]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    baseline = load_state(state)
    assert baseline["anchors"][identity]["source_tags"] == ["source"]
    assert baseline["anchors"][identity]["keep_tags"] == ["manual"]
    assert baseline["plans"] == {}
    original = state.read_bytes()
    result = runner.invoke(app, args)
    assert result.exit_code == 1 and "is a managed state file" in result.output
    assert state.read_bytes() == original


@pytest.mark.parametrize(
    "sql, error",
    [
        ("UPDATE col SET ver=11", "schema 18"),
        ("DROP TABLE revlog", "revlog"),
        ("ALTER TABLE cards DROP COLUMN factor", "columns"),
        ("DELETE FROM deck_config", "config"),
        ("UPDATE deck_config SET config='invalid'", "config"),
        ("DELETE FROM fields WHERE ord=0", "field"),
        ("UPDATE templates SET name='repurposed' WHERE ord=0", "schema"),
        ("UPDATE notetypes SET config='{}'", "kind"),
        ("UPDATE notes SET flds='visible amo'", "field"),
        ("UPDATE notes SET guid=''", "identity"),
        ("INSERT INTO notes(id,guid,mid,flds,tags) SELECT 21,guid,mid,flds,tags FROM notes", "duplicate"),
        ("UPDATE cards SET ord=999", "template ordinal 999 in the note latinitas-v2-"),
        (
            "INSERT INTO cards(id,nid,did,ord,queue,due) SELECT 31,nid,did,ord,queue,due FROM cards",
            "ambiguous card set binding, in the note latinitas-v2-",
        ),
        ("UPDATE cards SET nid=999", "orphan"),
        ("UPDATE cards SET odid=1", "filtered"),
        (
            EMPTY_FILTERED_DECK + "UPDATE cards SET did=2",
            "filtered",
        ),
    ],
)
def test_capture_rejects_unsafe_backup(backup: tuple[Path, Path, str], sql: str, error: str) -> None:
    with sqlite3.connect(backup[0]) as db:
        db.executescript(sql)
    result = capture(backup, "--closed-backup", "--interval-confirmed")
    assert result.exit_code == 1, result.output
    assert error in result.output.lower()


def test_capture_reads_native_collation_and_ordinary_collection_leftovers(backup: tuple[Path, Path, str]) -> None:
    expected = json.loads(capture(backup, "--closed-backup", "--interval-confirmed").stdout)
    with sqlite3.connect(backup[0]) as db:
        # Anki's own definitions; newer SQLite cannot even scan them without the collation.
        db.create_collation(
            "unicase", lambda left, right: (left.lower() > right.lower()) - (left.lower() < right.lower())
        )
        db.executescript(
            "ALTER TABLE fields RENAME TO plain_fields;"
            "CREATE TABLE fields (ntid integer NOT NULL, ord integer NOT NULL, name text NOT NULL COLLATE unicase,"
            " config blob NOT NULL, PRIMARY KEY (ntid, ord)) without rowid;"
            "CREATE UNIQUE INDEX idx_fields_name_ntid ON fields (name, ntid);"
            "INSERT INTO fields SELECT * FROM plain_fields; DROP TABLE plain_fields;"
            # Anki keeps deleted cards' reviews and empty custom-study decks.
            "INSERT INTO revlog(id,cid,ivl) VALUES (41,999,5);" + EMPTY_FILTERED_DECK
        )
    result = capture(backup, "--closed-backup", "--interval-confirmed")
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["notes"] == expected["notes"]
    assert data["export_options"]["tables"]["fields"] == expected["export_options"]["tables"]["fields"]
    assert [row["cid"] for row in data["export_options"]["tables"]["revlog"]] == [30, 999]


def test_capture_absence_and_unknown_identity(backup: tuple[Path, Path, str]) -> None:
    with sqlite3.connect(backup[0]) as db:
        db.execute("DELETE FROM revlog")
        db.execute("DELETE FROM cards")
        db.execute("DELETE FROM notes")
    result = capture(backup, "--closed-backup", "--interval-confirmed")
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["notes"] == []
    assert len(json.loads(result.stdout)["managed_set"]["members"]) == 1


@pytest.mark.parametrize("review, ownership", [("", "valid"), ("reviewed", "missing"), ("reviewed", "conflict")])
def test_adoption_rejects_unreviewed_ownership(
    backup: tuple[Path, Path, str], tmp_path: Path, review: str, ownership: str
) -> None:
    result = capture(backup, "--closed-backup", "--interval-confirmed")
    assert result.exit_code == 0, result.output
    path = tmp_path / "snapshot.json"
    path.write_text(result.stdout)
    claims = tmp_path / "ownership.json"
    claims.write_text(
        json.dumps(
            {}
            if ownership == "missing"
            else {
                backup[2]: {
                    "source_tags": ["source"],
                    "configured_tags": [],
                    "keep_tags": [] if ownership == "conflict" else ["manual"],
                    "keep_fields": [],
                }
            }
        )
    )
    state = tmp_path / "new.json"
    result = CliRunner().invoke(
        app, ["managed", "adopt", str(path), "--ownership", str(claims), "--review", review, "--state", str(state)]
    )
    assert result.exit_code == 1
    assert not state.exists()


# The raw scope and ID of the member, the fields that Anki stores, and whether they are the same source.
@pytest.mark.parametrize(
    ("member", "stored", "same"),
    [
        (("scope", "entry"), ("scope", "different-source"), False),
        (("s&<1>", "a&b\"c'<d>"), ("s&amp;&lt;1&gt;", "a&amp;b&quot;c&#x27;&lt;d&gt;"), True),
        # Anki's editor stores quotes plainly once it has shown the note.
        (('s"1', "a&b\"c'"), ('s"1', "a&amp;b\"c'"), True),
        (("scope", "a&quot;b"), ("scope", "a&quot;b"), False),
        (("", "a&amp;b"), ("", "a&amp;amp;b"), True),
        # Unescaping both sides would take these for the same source.
        (("scope", "a&amp;b"), ("scope", "a&amp;b"), False),
        (("s&amp;1", "entry"), ("s&amp;1", "entry"), False),
        (("scope", "a&b"), ("scope", "a&b"), False),
        (("scope", "a\tb"), ("scope", "a\\x09b"), True),
    ],
)
def test_capture_compares_the_source_as_the_export_stores_it(
    backup: tuple[Path, Path, str], member: tuple[str, str], stored: tuple[str, str], same: bool
) -> None:
    path, request, _ = backup
    scope, source_id = member
    selection = json.loads(request.read_text())
    key = selection["managed_set"]["members"][0][3]
    identity = derive_latinitas_id(source_id, key, source_scope=scope or None)
    selection["managed_set"] = {"scope": scope, "members": [[identity, scope, source_id, key]]}
    request.write_text(json.dumps(selection))
    with sqlite3.connect(path) as db:
        row = db.execute("SELECT flds FROM notes").fetchone()[0].split("\x1f")
        fields = dict(zip(REFERENCE_NOTE_TYPE_FIELDS, row, strict=True))
        fields.update({"LatinitasID": identity, "Source Scope": stored[0], "Source ID": stored[1]})
        db.execute("UPDATE notes SET flds=?", ("\x1f".join(fields.values()),))
    result = capture(backup, "--closed-backup", "--interval-confirmed")
    if same:
        assert result.exit_code == 0, result.output
        (note,) = json.loads(result.stdout)["notes"]
        assert note["source"] == [scope, source_id, key]
        assert (note["fields"]["Source Scope"], note["fields"]["Source ID"]) == stored
    else:
        assert result.exit_code == 1
        assert "stored source provenance differs" in result.output and identity in result.output
        assert all(repr(value) in result.output for value in stored)


@pytest.mark.parametrize(("source_id", "stored", "same"), [("a&b", "a&amp;b", True), ("a\tb", "a\\x09b", False)])
def test_capture_without_an_object_key_refuses_an_ambiguous_source(
    backup: tuple[Path, Path, str], source_id: str, stored: str, same: bool
) -> None:
    """A tab and the text \\x09 are stored alike, and only an object key ties the raw ID to the LatinitasID."""
    path, request, identity = backup
    selection = json.loads(request.read_text())
    selection["managed_set"]["members"] = [[identity, "scope", source_id]]
    request.write_text(json.dumps(selection))
    with sqlite3.connect(path) as db:
        fields = db.execute("SELECT flds FROM notes").fetchone()[0].split("\x1f")
        fields[REFERENCE_NOTE_TYPE_FIELDS.index("Source ID")] = stored
        db.execute("UPDATE notes SET flds=?", ("\x1f".join(fields),))
    result = capture(backup, "--closed-backup", "--interval-confirmed")
    assert result.exit_code == (0 if same else 1), result.output
    assert same or (identity in result.output and "Add the object key" in result.output)


def test_capture_names_decomposed_letters_as_the_cause(backup: tuple[Path, Path, str]) -> None:
    """Both spellings look alike, so the message says why they differ."""
    path, request, _ = backup
    selection = json.loads(request.read_text())
    key, source_id = selection["managed_set"]["members"][0][3], "a\u0304"
    identity = derive_latinitas_id(source_id, key, source_scope="scope")
    selection["managed_set"]["members"] = [[identity, "scope", source_id, key]]
    request.write_text(json.dumps(selection))
    with sqlite3.connect(path) as db:
        fields = db.execute("SELECT flds FROM notes").fetchone()[0].split("\x1f")
        for name, value in (("LatinitasID", identity), ("Source ID", "\u0101")):
            fields[REFERENCE_NOTE_TYPE_FIELDS.index(name)] = value
        db.execute("UPDATE notes SET flds=?", ("\x1f".join(fields),))
    result = capture(backup, "--closed-backup", "--interval-confirmed")
    assert result.exit_code == 1 and identity in result.output and "decomposed letters" in result.output


def test_first_journal_write_failure_does_not_publish_partial_state(
    backup: tuple[Path, Path, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from latinitas_cards.destination_capture import save_adoption
    from latinitas_cards.destination_state import DestinationSnapshot, adopt

    result = capture(backup, "--closed-backup", "--interval-confirmed")
    snapshot = DestinationSnapshot(result.stdout)
    state = adopt(
        snapshot,
        {backup[2]: {"source_tags": ["source"], "configured_tags": [], "keep_tags": ["manual"], "keep_fields": []}},
        "reviewed",
    )
    path = tmp_path / "journal.json"

    def fail(descriptor: int) -> None:
        raise OSError("disk failure")

    monkeypatch.setattr("latinitas_cards.destination_capture.os.fsync", fail)
    with pytest.raises(OSError, match="disk failure"):
        save_adoption(path, state)
    assert not path.exists()
    assert not list(tmp_path.glob(".journal.json.*"))


@pytest.mark.parametrize("change", ["missing", "unknown", "wrong-model", "stale", "duplicate-membership"])
def test_capture_identity_selection_and_freshness_rejections(backup: tuple[Path, Path, str], change: str) -> None:
    if change == "stale":
        Path(f"{backup[0]}-wal").write_bytes(b"uncheckpointed")
    elif change == "duplicate-membership":
        data = json.loads(backup[1].read_text())
        data["managed_set"]["members"] *= 2
        backup[1].write_text(json.dumps(data))
    else:
        with sqlite3.connect(backup[0]) as db:
            fields = db.execute("SELECT flds FROM notes").fetchone()[0].split("\x1f")
            if change == "wrong-model":
                db.execute("UPDATE notes SET mid=99")
            else:
                fields[0] = "" if change == "missing" else "unknown-identity"
                db.execute("UPDATE notes SET flds=?", ("\x1f".join(fields),))
    result = capture(backup, "--closed-backup", "--interval-confirmed")
    assert result.exit_code == 1
    assert "Managed error:" in result.output


def test_optional_decoder_absence_is_actionable(monkeypatch: pytest.MonkeyPatch) -> None:
    from importlib.metadata import PackageNotFoundError

    from latinitas_cards.destination_capture import _decode
    from latinitas_cards.destination_state import ReconciliationRequired

    def missing(name: str) -> str:
        raise PackageNotFoundError(name)

    monkeypatch.setattr("latinitas_cards.destination_capture.version", missing)
    with pytest.raises(ReconciliationRequired, match="uv run --with anki==26.9.3"):
        _decode("notetypes", "Notetype.Config", b"")


def test_foreign_model_identity_in_later_field_is_not_absent(backup: tuple[Path, Path, str]) -> None:
    with sqlite3.connect(backup[0]) as db:
        db.execute("UPDATE notes SET mid=99,flds=?", (f"visible amo\x1f{backup[2]}",))
        db.execute("INSERT INTO fields VALUES (99,0,'Lemma',?)", (b"{}",))
        db.execute("INSERT INTO fields VALUES (99,1,'LatinitasID',?)", (b"{}",))
    result = capture(backup, "--closed-backup", "--interval-confirmed")
    assert result.exit_code == 1
    assert "different note type" in result.output


@pytest.mark.parametrize("change", ["late-sidecar", "replaced-and-restored"])
def test_capture_is_bound_to_stable_sidecar_free_file(
    backup: tuple[Path, Path, str], monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    import shutil

    path = backup[0]
    connect: Callable[..., sqlite3.Connection] = sqlite3.connect
    replacement = path.with_name("different.anki2")
    retained = path.with_name("retained.anki2")
    shutil.copyfile(path, replacement)
    with connect(replacement) as db:
        db.execute("UPDATE notes SET tags='different'")

    def changing_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        if change == "late-sidecar":
            Path(f"{path}-wal").write_bytes(b"late WAL state")
            return connect(*args, **kwargs)
        path.rename(retained)
        replacement.rename(path)
        connection = connect(*args, **kwargs)
        path.rename(replacement)
        retained.rename(path)
        return connection

    monkeypatch.setattr("latinitas_cards.destination_capture.sqlite3.connect", changing_connect)
    result = capture(backup, "--closed-backup", "--interval-confirmed")
    assert result.exit_code == 1
    assert "recapture" in result.output or "sidecar" in result.output
