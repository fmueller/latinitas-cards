"""Immutable canonical records for CSV and Anki deck sources.

This module is the adapter boundary for profile setup and generation: it reads a
source without writing it and turns each row or note into the same typed record
shape.  It also unpacks and opens Anki packages for every other command.
"""

from __future__ import annotations

import csv
import errno
import hashlib
import io
import json
import sqlite3
import tempfile
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import IO, Literal, cast

import zstandard

SourceKind = Literal["csv", "apkg", "colpkg"]

_CSV_FALLBACK_ENCODINGS = ("utf-8-sig", "utf-8", "utf-16", "utf-16-le", "utf-16-be", "cp1252", "latin-1")
_ANKI_DATABASE_SUFFIXES = (".anki21b", ".anki21", ".anki2")
_MAX_COLLECTION_BYTES = 512 * 1024 * 1024
# zstd can turn 4 bytes into 128 KiB, so one step of this size never unpacks to more than 8 MiB.
_ZSTD_STEP_BYTES = 256
_EXPORT_AGAIN = "; export it from Anki again"
# What SQLite reports when this computer has a problem, such as a full disk, and not the package.
_COMPUTER_ERRORS = (sqlite3.SQLITE_FULL, sqlite3.SQLITE_IOERR, sqlite3.SQLITE_CANTOPEN)


@dataclass(frozen=True, slots=True)
class SourceProvenance:
    """Safe source location and reconciliation metadata for one record."""

    source_path: Path
    location: str
    row_number: int | None = None
    note_id: int | None = None
    encoding: str | None = None
    delimiter: str | None = None
    content_hash: str = ""


@dataclass(frozen=True, slots=True)
class CanonicalSourceRecord:
    """One immutable source row or Anki note with named fields."""

    source_kind: SourceKind
    note_type: str | None
    fields: Mapping[str, str]
    provenance: SourceProvenance
    source_identity: str | None
    note_guid: str | None = None
    source_tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        copied_fields = MappingProxyType(dict(self.fields))
        object.__setattr__(self, "fields", cast(Mapping[str, str], copied_fields))
        object.__setattr__(self, "source_tags", tuple(self.source_tags))

    @property
    def available_note_type(self) -> str | None:
        """Return the note type when the source exposes one."""

        return self.note_type

    @property
    def source_id(self) -> str | None:
        """Return the configured or native immutable source identity."""

        return self.source_identity

    def __hash__(self) -> int:
        return hash(
            (
                self.source_kind,
                self.note_type,
                tuple(sorted(self.fields.items())),
                self.provenance,
                self.source_identity,
                self.note_guid,
                self.source_tags,
            )
        )


@dataclass(frozen=True, slots=True)
class SourceInspection:
    """Deterministic schema summary and records for an inspected source."""

    records: tuple[CanonicalSourceRecord, ...]
    note_types: tuple[str, ...]
    fields_by_note_type: Mapping[str, tuple[str, ...]]

    def __post_init__(self) -> None:
        object.__setattr__(self, "records", tuple(self.records))
        frozen_fields = {name: tuple(fields) for name, fields in self.fields_by_note_type.items()}
        object.__setattr__(self, "fields_by_note_type", MappingProxyType(frozen_fields))


class CanonicalSourceError(ValueError):
    """Raised when a source violates an adapter's structural assumptions."""

    def __init__(self, source_path: Path, assumption: str) -> None:
        self.source_path = source_path
        self.assumption = assumption
        super().__init__(f"Cannot inspect source '{source_path.name}': {assumption}")


def read_source_records(
    source_path: str | Path,
    *,
    source_id_field: str | None = None,
    encoding: str | None = None,
    note_type: str | None = None,
    on_record_error: Callable[[str, str], None] | None = None,
) -> tuple[CanonicalSourceRecord, ...]:
    """Read CSV, APKG, or COLPKG input into deterministic canonical records.

    With ``on_record_error``, skip individually unreadable rows/notes and
    report their location and reason. Whole-source structural failures remain
    fatal. Without the callback, all record failures remain fatal too.
    """

    path = Path(source_path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return read_csv_records(
            path,
            source_id_field=source_id_field,
            encoding=encoding,
            note_type=note_type,
            on_record_error=on_record_error,
        )
    if suffix == ".apkg":
        return read_apkg_records(path, note_type=note_type, on_record_error=on_record_error)
    if suffix == ".colpkg":
        return read_colpkg_records(path, note_type=note_type, on_record_error=on_record_error)
    raise CanonicalSourceError(path, "expected a .csv, .apkg, or .colpkg source")


def read_csv_records(
    source_path: str | Path,
    *,
    source_id_field: str | None = None,
    encoding: str | None = None,
    note_type: str | None = None,
    on_record_error: Callable[[str, str], None] | None = None,
) -> tuple[CanonicalSourceRecord, ...]:
    """Read a headered CSV while preserving arbitrary named fields and row order."""

    path = Path(source_path)
    raw = _read_source_bytes(path)
    text, selected_encoding = _decode_csv(raw, path, encoding)
    rows, headers, delimiter = _parse_csv(text, path, on_record_error)
    if source_id_field is not None and source_id_field not in headers:
        raise CanonicalSourceError(path, f"configured source-ID column '{source_id_field}' is missing")

    records: list[CanonicalSourceRecord] = []
    for row_number, row in rows:
        fields = dict(zip(headers, row, strict=True))
        source_identity = None
        if source_id_field is not None and fields[source_id_field] != "":
            source_identity = fields[source_id_field]
        records.append(
            CanonicalSourceRecord(
                source_kind="csv",
                note_type=note_type,
                fields=fields,
                provenance=SourceProvenance(
                    source_path=path,
                    location=f"row {row_number}",
                    row_number=row_number,
                    encoding=selected_encoding,
                    delimiter=delimiter,
                    content_hash=_hash_fields(fields),
                ),
                source_identity=source_identity,
            )
        )
    if source_id_field is not None:
        identities = [record.source_identity for record in records if record.source_identity is not None]
        if len(set(identities)) != len(identities):
            raise CanonicalSourceError(path, "configured source-ID column contains duplicate stable identities")
    return tuple(records)


def read_apkg_records(
    source_path: str | Path,
    *,
    note_type: str | None = None,
    on_record_error: Callable[[str, str], None] | None = None,
) -> tuple[CanonicalSourceRecord, ...]:
    """Read an Anki package while retaining native note GUIDs."""

    return _read_anki_records(Path(source_path), "apkg", note_type, on_record_error)


def read_colpkg_records(
    source_path: str | Path,
    *,
    note_type: str | None = None,
    on_record_error: Callable[[str, str], None] | None = None,
) -> tuple[CanonicalSourceRecord, ...]:
    """Read an Anki collection package while retaining native note GUIDs."""

    return _read_anki_records(Path(source_path), "colpkg", note_type, on_record_error)


def inspect_source(
    source_path: str | Path,
    *,
    source_id_field: str | None = None,
    encoding: str | None = None,
) -> SourceInspection:
    """Return records and a sorted note-type/field schema summary."""

    records = read_source_records(source_path, source_id_field=source_id_field, encoding=encoding)
    note_types = tuple(sorted({record.note_type for record in records if record.note_type is not None}))
    fields_by_note_type: dict[str, set[str]] = {name: set() for name in note_types}
    for record in records:
        if record.note_type is not None:
            fields_by_note_type[record.note_type].update(record.fields)
    sorted_fields = {name: tuple(sorted(fields)) for name, fields in sorted(fields_by_note_type.items())}
    return SourceInspection(records=records, note_types=note_types, fields_by_note_type=sorted_fields)


def _read_source_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise CanonicalSourceError(path, "source bytes could not be read") from error


def _decode_csv(raw: bytes, path: Path, requested_encoding: str | None) -> tuple[str, str]:
    encodings = (requested_encoding,) if requested_encoding is not None else _candidate_encodings(raw)
    for selected_encoding in encodings:
        try:
            return raw.decode(selected_encoding), selected_encoding
        except (LookupError, UnicodeDecodeError):
            continue
    raise CanonicalSourceError(path, "CSV bytes do not match a supported text encoding")


def _candidate_encodings(raw: bytes) -> tuple[str, ...]:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return ("utf-16",) + tuple(encoding for encoding in _CSV_FALLBACK_ENCODINGS if encoding != "utf-16")
    if raw.startswith(b"\xef\xbb\xbf"):
        return ("utf-8-sig",) + tuple(encoding for encoding in _CSV_FALLBACK_ENCODINGS if encoding != "utf-8-sig")
    if len(raw) >= 4:
        sample = raw[:4096]
        odd_nulls = sum(byte == 0 for byte in sample[1::2])
        even_nulls = sum(byte == 0 for byte in sample[::2])
        half = max(1, len(sample) // 4)
        if odd_nulls >= half:
            return ("utf-16-le",) + tuple(encoding for encoding in _CSV_FALLBACK_ENCODINGS if encoding != "utf-16-le")
        if even_nulls >= half:
            return ("utf-16-be",) + tuple(encoding for encoding in _CSV_FALLBACK_ENCODINGS if encoding != "utf-16-be")
    return _CSV_FALLBACK_ENCODINGS


def _parse_csv(
    text: str,
    path: Path,
    on_record_error: Callable[[str, str], None] | None = None,
) -> tuple[list[tuple[int, list[str]]], list[str], str]:
    sample = text[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","

    try:
        parsed_rows = list(csv.reader(io.StringIO(text), delimiter=delimiter, strict=True))
    except csv.Error as error:
        raise CanonicalSourceError(path, "CSV structure is malformed") from error
    if not parsed_rows or not any(parsed_rows[0]):
        raise CanonicalSourceError(path, "CSV must contain a non-empty header row")

    headers = parsed_rows[0]
    if any(not header for header in headers):
        raise CanonicalSourceError(path, "CSV header contains an empty field name")
    if len(set(headers)) != len(headers):
        raise CanonicalSourceError(path, "CSV header contains duplicate field names")

    rows: list[tuple[int, list[str]]] = []
    for row_number, row in enumerate(parsed_rows[1:], start=2):
        if not row:
            continue
        if len(row) != len(headers):
            row_error = CanonicalSourceError(path, "CSV row has a different number of fields than its header")
            if on_record_error is None:
                raise row_error
            on_record_error(f"row {row_number}", row_error.assumption)
            continue
        rows.append((row_number, row))
    return rows, headers, delimiter


def _hash_fields(fields: Mapping[str, str]) -> str:
    canonical = json.dumps(list(fields.items()), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class OpenCollection:
    """The unpacked collection of a package: a temporary copy, so writing to it never changes the package."""

    con: sqlite3.Connection
    database: Path
    member: str
    compressed: bool


@contextmanager
def open_collection(path: Path) -> Iterator[OpenCollection]:
    """Unpack and open the collection of an Anki package in either format.

    A package that cannot be unpacked becomes a ``CanonicalSourceError``, and so does an SQLite error in the
    ``with`` block. The caller checks the values that it reads.
    """
    try:
        folder = tempfile.TemporaryDirectory()
    except OSError as error:
        raise _not_opened(path, error) from error
    try:
        with folder as directory:
            database = Path(directory) / "collection.anki2"
            member, compressed = _unpack_collection(path, database)
            with closing(sqlite3.connect(database)) as con:
                con.row_factory = sqlite3.Row
                # Newer SQLite cannot read Anki's newer tables without their collation. No query sorts by it.
                con.create_collation("unicase", lambda left, right: (left > right) - (left < right))
                # A crafted view can run without an end, even when SQLite only lists its columns.
                con.setconfig(sqlite3.SQLITE_DBCONFIG_ENABLE_VIEW, False)
                con.setconfig(sqlite3.SQLITE_DBCONFIG_ENABLE_TRIGGER, False)
                _refuse_programs(con, path)
                yield OpenCollection(con, database, member, compressed)
    except (sqlite3.Error, UnicodeDecodeError, OverflowError) as error:
        if getattr(error, "sqlite_errorcode", 0) & 0xFF in _COMPUTER_ERRORS:
            failure = OSError(str(error))
            raise _not_opened(path, failure) from failure
        # Python itself raises the last two, for a damaged table definition and a number that SQLite cannot hold.
        raise CanonicalSourceError(path, f"collection database is damaged or incomplete{_EXPORT_AGAIN}") from error


def _refuse_programs(con: sqlite3.Connection, path: Path) -> None:
    # A crafted view, trigger or computed column can run without an end or fill the memory. Anki stores plain tables.
    tables = {"col", "notes", "cards", "notetypes", "fields", "templates"}
    # The statement and not the function of the same name, which a table in the file can replace.
    kinds = [(row["name"].lower(), row["type"]) for row in con.execute("PRAGMA table_list")]
    triggers = con.execute("SELECT lower(tbl_name) FROM sqlite_master WHERE lower(type) = 'trigger'")
    if (
        any(name in tables and kind != "table" for name, kind in kinds)
        or any(name in tables for (name,) in triggers)
        or any(column["hidden"] for table in tables for column in con.execute(f"PRAGMA table_xinfo({table})"))
    ):
        raise CanonicalSourceError(path, "collection database computes data, which Anki's own files never do")


def _not_opened(path: Path, error: OSError) -> CanonicalSourceError:
    return CanonicalSourceError(path, f"this computer could not open or unpack it: {error.strerror or error}")


def _unpack_collection(path: Path, database: Path) -> tuple[str, bool]:
    try:
        with zipfile.ZipFile(path) as archive:
            member, compressed = _pick_collection_member(archive, path)
            if archive.getinfo(member).file_size > _MAX_COLLECTION_BYTES:
                raise CanonicalSourceError(path, "collection database member is too large to inspect safely")
            with open_member(archive, member, path) as packed, database.open("wb") as target:
                _copy_collection(packed, target, path, compressed=compressed)
            return member, compressed
    except CanonicalSourceError:
        raise
    except OSError as error:
        raise _not_opened(path, error) from error
    except zipfile.BadZipFile as error:
        raise CanonicalSourceError(path, f"source is not a complete ZIP archive{_EXPORT_AGAIN}") from error
    except zstandard.ZstdError as error:
        raise CanonicalSourceError(path, f"collection database is not valid zstd data{_EXPORT_AGAIN}") from error
    except Exception as error:  # The file is untrusted, and each compression method has errors of its own.
        raise CanonicalSourceError(path, f"collection database could not be unpacked{_EXPORT_AGAIN}") from error


def open_member(archive: zipfile.ZipFile, name: str, path: Path) -> IO[bytes]:
    # Python unpacks other methods without a limit. Anki uses only these two.
    if archive.getinfo(name).compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise CanonicalSourceError(path, f"package uses an unusual compression method{_EXPORT_AGAIN}")
    try:
        return archive.open(name)
    except OSError as error:
        if error.errno != errno.EINVAL:
            raise
        raise zipfile.BadZipFile("a file has a position before the start of the package") from error


def _pick_collection_member(archive: zipfile.ZipFile, path: Path) -> tuple[str, bool]:
    names = archive.namelist()
    for suffix in _ANKI_DATABASE_SUFFIXES:
        # macOS adds helper files with this prefix.
        matches = sorted(name for name in names if name.endswith(suffix) and not Path(name).name.startswith("._"))
        if not matches:
            continue
        if suffix == ".anki2" and "meta" in names:
            with open_member(archive, "meta", path) as stream:
                version = stream.read(2)
            # From package version 2 on, this member only asks people to update Anki.
            if version[:1] == b"\x08" and version[1:] > b"\x01":
                raise CanonicalSourceError(
                    path, f"package contains only Anki's placeholder, not the collection{_EXPORT_AGAIN}"
                )
        return matches[0], suffix == ".anki21b"
    raise CanonicalSourceError(path, "package does not contain a collection database")


def _copy_collection(packed: IO[bytes], target: IO[bytes], path: Path, *, compressed: bool) -> None:
    """Copy in small steps, because ``max_output_size`` does not limit data that declares its own size."""
    decoder = zstandard.ZstdDecompressor().decompressobj()
    size = 0
    while chunk := packed.read(64 * 1024):
        view = memoryview(chunk)
        step = _ZSTD_STEP_BYTES if compressed else len(chunk)
        for start in range(0, len(chunk), step):
            if decoder.eof:
                break
            piece = decoder.decompress(view[start : start + step]) if compressed else chunk
            size += len(piece)
            if size > _MAX_COLLECTION_BYTES:
                raise CanonicalSourceError(path, "collection database is too large to inspect safely")
            target.write(piece)
    if compressed and not decoder.eof:
        raise CanonicalSourceError(path, f"collection database is cut off{_EXPORT_AGAIN}")


def _read_anki_records(
    path: Path,
    source_kind: Literal["apkg", "colpkg"],
    requested_note_type: str | None,
    on_record_error: Callable[[str, str], None] | None = None,
) -> tuple[CanonicalSourceRecord, ...]:
    with open_collection(path) as collection:
        con = collection.con
        require_note_columns(con, path)
        note_columns = table_columns(con, "notes")
        if "guid" not in note_columns:
            raise CanonicalSourceError(path, "collection notes table is missing the required GUID column")
        if "tags" not in note_columns:
            raise CanonicalSourceError(path, "collection notes table is missing the required tags column")
        note_types, field_names = load_note_types(con, path)
        for names in field_names.values():
            if len(names) != len(set(names)):
                raise CanonicalSourceError(path, "note type metadata contains duplicate field names")
            if not all(names):
                raise CanonicalSourceError(path, "note type metadata contains an unnamed field")
        rows = con.execute("SELECT id, mid, flds, guid, tags FROM notes").fetchall()
    records: list[CanonicalSourceRecord] = []
    seen_guids: set[str] = set()
    for row in rows:
        try:
            record = _build_anki_record(path, source_kind, row, note_types, field_names)
        except CanonicalSourceError as error:
            if on_record_error is None:
                raise
            on_record_error(f"note {row['id']}", error.assumption)
            continue
        if requested_note_type is None or record.note_type == requested_note_type:
            if record.source_identity in seen_guids:
                raise CanonicalSourceError(path, "collection notes table contains duplicate source note GUIDs")
            if record.source_identity is not None:
                seen_guids.add(record.source_identity)
            records.append(record)
    records.sort(
        key=lambda record: (
            record.note_type or "",
            record.source_identity or "",
            record.provenance.note_id if record.provenance.note_id is not None else -1,
        )
    )
    return tuple(records)


def require_note_columns(con: sqlite3.Connection, path: Path) -> None:
    if not {"id", "mid", "flds"} <= table_columns(con, "notes"):
        raise CanonicalSourceError(path, "collection notes table is missing a required structural column")


def table_columns(con: sqlite3.Connection, table_name: str) -> set[str]:
    rows = con.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {str(row[1]) for row in rows}


def load_note_types(
    con: sqlite3.Connection,
    source_path: Path,
) -> tuple[dict[int, str | None], dict[int, list[str]]]:
    """The names and the ordered fields of all note types by their ID, from the tables of either format."""
    note_types: dict[int, str | None] = {}
    field_names: dict[int, list[str]] = {}

    if table_columns(con, "notetypes") >= {"id", "name"}:
        for row in con.execute("SELECT id, name FROM notetypes ORDER BY id"):
            note_types[whole_number(row[0], source_path)] = _name(row[1], source_path)
    if table_columns(con, "fields") >= {"ntid", "ord", "name"}:
        for row in con.execute("SELECT ntid, ord, name FROM fields ORDER BY ntid, ord"):
            field_names.setdefault(whole_number(row[0], source_path), []).append(_name(row[2], source_path) or "")

    if not note_types or not field_names:
        legacy_models = _load_legacy_models(con, source_path)
        for mid, model in legacy_models.items():
            note_types.setdefault(mid, model[0])
            field_names.setdefault(mid, model[1])

    return note_types, field_names


def whole_number(value: object, source_path: Path) -> int:
    if not isinstance(value, int):
        raise CanonicalSourceError(source_path, "collection contains an identifier that is not a whole number")
    return value


def _name(value: object, source_path: Path) -> str | None:
    if value is not None and not isinstance(value, str):
        raise CanonicalSourceError(source_path, "note type metadata contains a name that is not text")
    return value


def _load_legacy_models(
    con: sqlite3.Connection,
    source_path: Path,
) -> dict[int, tuple[str | None, list[str]]]:
    if not table_columns(con, "col"):
        return {}
    row = con.execute("SELECT models FROM col ORDER BY id LIMIT 1").fetchone()
    if row is None or not row[0]:
        return {}
    try:
        decoded = json.loads(str(row[0]))
    except (ValueError, RecursionError) as error:
        raise CanonicalSourceError(source_path, "legacy note type metadata is not valid JSON") from error
    if not isinstance(decoded, dict):
        raise CanonicalSourceError(source_path, "legacy note type metadata is not an object")

    models: dict[int, tuple[str | None, list[str]]] = {}
    for raw_mid, raw_model in decoded.items():
        if not isinstance(raw_model, dict):
            raise CanonicalSourceError(source_path, "legacy note type metadata has an invalid model")
        try:
            mid = int(raw_mid)
        except (TypeError, ValueError) as error:
            raise CanonicalSourceError(source_path, "legacy note type metadata has an invalid model ID") from error
        raw_fields = raw_model.get("flds", [])
        if not isinstance(raw_fields, list):
            raise CanonicalSourceError(source_path, "legacy note type metadata has invalid fields")
        names: list[str] = []
        for raw_field in raw_fields:
            if not isinstance(raw_field, dict):
                raise CanonicalSourceError(source_path, "legacy note type metadata has an invalid field")
            names.append(_name(raw_field.get("name"), source_path) or "")
        models[mid] = (_name(raw_model.get("name"), source_path), names)
    return models


def read_note(row: sqlite3.Row, source_path: Path) -> tuple[int, int, list[str]]:
    """The ID, the note type ID and the field values of a row of the notes table."""
    note_id, mid, fields = row["id"], row["mid"], row["flds"]
    if not isinstance(note_id, int) or not isinstance(mid, int):
        raise CanonicalSourceError(source_path, "notes table contains an invalid note identifier")
    try:
        text = fields.decode("utf-8") if isinstance(fields, bytes) else fields
    except UnicodeDecodeError as error:
        raise CanonicalSourceError(source_path, "notes table contains invalid field text") from error
    if not isinstance(text, str):
        raise CanonicalSourceError(source_path, "notes table contains invalid field text")
    return note_id, mid, text.split("\x1f")


def _build_anki_record(
    source_path: Path,
    source_kind: Literal["apkg", "colpkg"],
    row: sqlite3.Row,
    note_types: Mapping[int, str | None],
    field_names: Mapping[int, Sequence[str]],
) -> CanonicalSourceRecord:
    note_id, mid, values = read_note(row, source_path)
    note_type = note_types.get(mid)
    if note_type is None:
        raise CanonicalSourceError(source_path, "notes table refers to missing note type metadata")
    names = list(field_names.get(mid, ()))
    if not names:
        raise CanonicalSourceError(source_path, "notes table refers to missing field metadata")
    if len(values) > len(names):
        raise CanonicalSourceError(source_path, "notes table contains values without named fields")
    field_count = len(names)
    fields = {
        names[index] if index < len(names) else f"field_{index}": values[index] if index < len(values) else ""
        for index in range(field_count)
    }
    raw_guid = row["guid"]
    if isinstance(raw_guid, bytes):
        try:
            note_guid = raw_guid.decode("utf-8")
        except UnicodeDecodeError as error:
            raise CanonicalSourceError(source_path, "notes table contains an invalid GUID") from error
    else:
        note_guid = str(raw_guid) if raw_guid is not None else ""
    if not note_guid.strip():
        raise CanonicalSourceError(source_path, "notes table contains a missing or empty GUID")
    raw_tags = row["tags"]
    if isinstance(raw_tags, bytes):
        try:
            tags_text = raw_tags.decode("utf-8")
        except UnicodeDecodeError as error:
            raise CanonicalSourceError(source_path, "notes table contains invalid tag text") from error
    else:
        tags_text = "" if raw_tags is None else str(raw_tags)
    source_tags = tuple(tag for tag in tags_text.split(" ") if tag)
    try:
        content_hash = _hash_fields(fields)
    except UnicodeEncodeError as error:
        raise CanonicalSourceError(source_path, "note type metadata contains a field name with invalid text") from error
    return CanonicalSourceRecord(
        source_kind=source_kind,
        note_type=note_type,
        fields=fields,
        provenance=SourceProvenance(
            source_path=source_path,
            location=f"note {note_id}",
            note_id=note_id,
            content_hash=content_hash,
        ),
        source_identity=note_guid,
        note_guid=note_guid,
        source_tags=source_tags,
    )


load_source_records = read_source_records
load_csv_records = read_csv_records
load_apkg_records = read_apkg_records
load_colpkg_records = read_colpkg_records

__all__ = [
    "CanonicalSourceError",
    "CanonicalSourceRecord",
    "SourceInspection",
    "SourceKind",
    "SourceProvenance",
    "inspect_source",
    "load_apkg_records",
    "load_colpkg_records",
    "load_csv_records",
    "load_source_records",
    "read_apkg_records",
    "read_colpkg_records",
    "read_csv_records",
    "read_source_records",
]
