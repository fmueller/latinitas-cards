"""Compare the reference note types inside a supplied Anki package with the published setup.

This is information about one file. It reads no installed collection, changes nothing and never fails: whatever
cannot be read becomes the result ``unavailable`` with its reason.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import time
import zipfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal

import zstandard

from . import destination_capture
from .managed_layouts import known_layouts
from .reference_templates import (
    PUBLISHED_CSS_SHA256,
    REFERENCE_LAYOUTS,
    REFERENCE_STYLE_VERSION,
    LayoutName,
    ReferenceLayout,
)
from .sources import CanonicalSourceError, _pick_collection_database_name, _read_zip_member

Result = Literal["not_present", "unavailable", "templates_differ", "current", "recognized_old", "custom_or_unknown"]
_MAX_DATABASE_BYTES = 512 * 1024 * 1024
_MAX_SECONDS = 10
_CAPTURE_AGAIN = (
    "With managed updates, then capture your collection again and adopt it into a new journal before the next plan."
)


@dataclass(frozen=True, slots=True)
class Finding:
    """One result, for one note type or for the whole file, and what the learner can do about it."""

    result: Result
    explanation: str
    advice: str = ""
    note_type: str | None = None
    cards: str = ""


@dataclass(frozen=True, slots=True)
class _Content:
    templates: tuple[tuple[str, str, str], ...]  # name, front, back
    css: str


@dataclass(frozen=True, slots=True)
class _NoteType:
    name: str
    fields: tuple[str, ...]
    read: Callable[[], _Content]


class _NeedsAnki(Exception):
    """The templates and the styling are stored in a format that only the ``anki`` package can decode."""


def compare_reference_note_types(path: Path) -> tuple[Finding, ...]:
    """One finding for each reference note type in the file, or one that says why there is none."""
    if path.suffix.lower() not in {".apkg", ".colpkg"}:
        return (
            Finding(
                "unavailable",
                "A CSV file contains no card templates and no styling.",
                "To compare them, export the deck with your generated Latinitas cards from Anki, not the source deck. "
                'Save it as an .apkg file with "Support older Anki versions" turned on, and run '
                "`latinitas-cards inspect --input FILE` with the name of that file.",
            ),
        )
    try:
        findings = _compare_package(path)
    except OSError as error:
        return (
            Finding(
                "unavailable",
                f"This computer could not open or unpack the package: {error.strerror or error}.",
                "Check the free disk space and the permissions of the file.",
            ),
        )
    except Exception as error:  # The file is untrusted, and this information must never stop a command.
        reason = "its contents cannot be read"
        if isinstance(error, CanonicalSourceError):
            reason = error.assumption
        elif isinstance(error, zipfile.BadZipFile):
            reason = "it is not a complete .apkg or .colpkg file"
        return (
            Finding(
                "unavailable",
                f"This package cannot be compared: {reason}.",
                "Export it from Anki again. The deck with your cards is enough.",
            ),
        )
    return findings or (
        Finding(
            "not_present",
            "This file contains no note type for verb cards or for noun and adjective cards. That is normal for a "
            "source deck. Note types for other cards, such as phrases, are not compared.",
            "Nothing for a source deck. If `preview` cannot read the deck, export it from Anki again with "
            '"Support older Anki versions" turned on. '
            "If you expected a note type that you have just built: an .apkg file contains "
            "only note types that have notes. Export the whole collection as a .colpkg file with "
            '"Support older Anki versions" turned on.',
        ),
    )


def _compare_package(path: Path) -> tuple[Finding, ...]:
    with zipfile.ZipFile(path) as archive, tempfile.TemporaryDirectory() as directory:
        member, compressed = _pick_collection_database_name(archive.namelist(), path)
        payload = _read_zip_member(archive, member, path)
        database = Path(directory) / "collection.anki2"
        if compressed:
            _decompress(payload, database, path)
        else:
            database.write_bytes(payload)
        with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as con:
            # A crafted file can replace a table with a view that never ends.
            deadline = time.monotonic() + _MAX_SECONDS
            con.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
            # Newer SQLite cannot even open Anki's newer tables without their collation. No query sorts by it.
            con.create_collation("unicase", lambda left, right: (left > right) - (left < right))
            return tuple(
                _compare(note_type, name)
                for note_type in _note_types(con)
                if (name := _layout_of(note_type)) is not None
            )


def _decompress(payload: bytes, database: Path, path: Path) -> None:
    # In chunks, because ``max_output_size`` does not limit data that declares its own size.
    size = 0
    with zstandard.ZstdDecompressor().stream_reader(payload) as reader, database.open("wb") as target:
        while chunk := reader.read(1024 * 1024):
            size += len(chunk)
            if size > _MAX_DATABASE_BYTES:
                raise CanonicalSourceError(path, "collection database is too large to inspect safely")
            target.write(chunk)


def _note_types(con: sqlite3.Connection) -> Iterator[_NoteType]:
    newer = con.execute("SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = 'notetypes'").fetchone()[0]
    if newer and (rows := con.execute("SELECT id, name, config FROM notetypes ORDER BY id").fetchall()):
        fields: dict[int, list[str]] = {}
        for identity, field in con.execute("SELECT ntid, name FROM fields ORDER BY ntid, ord"):
            fields.setdefault(identity, []).append(str(field))
        for identity, name, config in rows:
            yield _NoteType(str(name), tuple(fields.get(identity, ())), partial(_decoded, con, identity, config))
        return
    row = con.execute("SELECT models FROM col ORDER BY id LIMIT 1").fetchone()
    if newer and not (row and row[0]):
        return
    for model in json.loads(row[0]).values():
        yield _NoteType(
            str(model.get("name", "")),
            tuple(str(field.get("name", "")) for field in model.get("flds", ())),
            partial(_legacy_content, model),
        )


def _legacy_content(model: dict[str, Any]) -> _Content:
    return _Content(tuple((t["name"], t["qfmt"], t["afmt"]) for t in model["tmpls"]), model["css"])


def _decoded(con: sqlite3.Connection, identity: int, config: bytes) -> _Content:
    try:
        usable = version("anki") == destination_capture.DECODER_VERSION
    except PackageNotFoundError:
        usable = False
    if not usable:
        raise _NeedsAnki
    rows = con.execute("SELECT name, config FROM templates WHERE ntid = ? ORDER BY ord", (identity,)).fetchall()
    cards = [(name, destination_capture._decode("notetypes", "Notetype.Template.Config", raw)) for name, raw in rows]
    css = destination_capture._decode("notetypes", "Notetype.Config", config).css
    return _Content(tuple((name, card.q_format, card.a_format) for name, card in cards), css)


def _layout_of(note_type: _NoteType) -> LayoutName | None:
    """The layout whose fields a note type has, in any order, or whose published name it carries."""
    for name, layout in REFERENCE_LAYOUTS.items():
        if sorted(note_type.fields) == sorted(layout.fields):
            return name
    # An export of phrase, parsing, corpus or grammar cards can use the same name, but has a setup of its own.
    # Grammar fields start with the phrase fields.
    ours = [layout.fields for layout in REFERENCE_LAYOUTS.values()]
    others = [layout.fields for layout in known_layouts() if layout.fields not in ours]
    if any(note_type.fields[: len(fields)] == fields for fields in others):
        return None
    return next((name for name, layout in REFERENCE_LAYOUTS.items() if note_type.name == layout.note_type), None)


def _compare(note_type: _NoteType, name: LayoutName) -> Finding:
    layout = REFERENCE_LAYOUTS[name]

    def found(result: Result, explanation: str, advice: str = "") -> Finding:
        return Finding(result, explanation, advice, note_type.name, layout.cards)

    try:
        content = note_type.read()
        style = _css_version(content.css)
        variant = _nearest_backs(content.templates, layout)
    except _NeedsAnki:
        return found(
            "unavailable",
            "This package has Anki's newer file format, in which its card templates and styling cannot be read here.",
            'Export it from Anki again with "Support older Anki versions" turned on. Or, in a checkout of this '
            f"project, run `uv run --with anki=={destination_capture.DECODER_VERSION} latinitas-cards inspect "
            "--input FILE` with the name of this file.",
        )
    except Exception:  # As above; the other note types of the file can still be compared.
        return found("unavailable", "Its card templates or its styling cannot be read.", "Export it from Anki again.")
    command = _setup_command(name, variant)
    if differences := _differences(note_type.fields, content.templates, layout, variant):
        only_backs = all(difference.startswith("the back of ") for difference in differences)
        if only_backs and (sets := _mixed_sets(content.templates, layout)):
            shown = {"inline-1": "shown at once"}
            counts = ", ".join(
                f"{count} from `{published}` (meaning {shown.get(published, 'behind a control')})"
                for published, count in sets.items()
            )
            commands = ", ".join(f"`{_setup_command(name, published)}` for `{published}`" for published in sets)
            return found(
                "templates_differ",
                f"Different from the published setup: {'; '.join(differences)}. The backs are mixed from {len(sets)} "
                f"published sets: {counts}. The styling was not compared for that reason.",
                "Finish the switch, so that all cards show the meaning in the same way. If a managed plan is pending, "
                "finish it first, with the backs that you had when you made it. Back up your collection. Choose one "
                f"set, print it ({commands}), and replace every back with the printed one. {_CAPTURE_AGAIN}",
            )
        if only_backs:
            advice = (
                "If you changed the backs yourself, keep them: generated cards can be imported and updated with your "
                "own backs. Even an extra space counts as a difference."
            )
        else:
            advice = (
                "Do not import generated cards into this note type before you have checked the difference, and "
                "back up your collection before you change a note type that has cards."
            )
        return found(
            "templates_differ",
            f"Different from the published setup: {'; '.join(differences)}. "
            "The styling was not compared for that reason.",
            f"{advice} To compare, print the published setup with `{command}`.",
        )
    current = str(REFERENCE_STYLE_VERSION)
    if style == current:
        return found(
            "current",
            f"Its fields, card templates and styling (version {current}) are the published ones. Nothing to do.",
        )
    if style is None:
        return found(
            "custom_or_unknown",
            "Its fields and card templates are the published ones. Its styling matches no published version.",
            "If it is your own styling, leave it as it is. If you never added the published one, run "
            f"`{command}` and look under Styling.",
        )
    return found(
        "recognized_old",
        f"Its fields and card templates are the published ones. Its styling is version {style}, an older published "
        f"one; the current one is version {current}.",
        "If you want the current styling, back up your collection. If you use managed updates, finish every pending "
        f"plan first. Then run `{command}`. In Anki, open Tools > Manage Note Types, select this note type, choose "
        f"Cards, save the old text under Styling in a file, and replace it with the printed one. {_CAPTURE_AGAIN}",
    )


def _setup_command(name: LayoutName, variant: str) -> str:
    command = "latinitas-cards reference-setup" + (" --layout nominal" if name == "nominal" else "")
    if variant == "inline-1":
        return command
    return f"{command} --meaning-back disclosure --language {variant.split('-')[1]}"


def _css_version(css: str) -> str | None:
    digest = hashlib.sha256((css.replace("\r\n", "\n").rstrip("\n") + "\n").encode()).hexdigest()
    return next((style for style, published in PUBLISHED_CSS_SHA256.items() if published == digest), None)


def _nearest_backs(templates: Sequence[tuple[str, str, str]], layout: ReferenceLayout) -> str:
    """The published set that shares most backs, so that one changed back is not reported as ten."""
    backs = [back for _, _, back in templates]

    def shared(name: str) -> tuple[int, int]:
        # If every back was edited, the language of the control still tells the sets apart; inline backs have none.
        control = f'<details class="latinitas-context" lang="{name.split("-")[1]}"'
        return sum(back in layout.back_variants[name] for back in backs), sum(control in back for back in backs)

    return max(layout.back_variants, key=shared)


def _mixed_sets(templates: Sequence[tuple[str, str, str]], layout: ReferenceLayout) -> dict[str, int]:
    """How many backs come from each published set, or nothing if any back is not the published one of its card."""
    # No back belongs to two sets, because the control and its language differ.
    shared = {
        name: sum(back == published for (_, _, back), published in zip(templates, backs, strict=True))
        for name, backs in layout.back_variants.items()
    }
    if sum(shared.values()) != len(templates):
        return {}
    return {name: count for name, count in shared.items() if count}


def _differences(
    fields: tuple[str, ...], templates: Sequence[tuple[str, str, str]], layout: ReferenceLayout, variant: str
) -> list[str]:
    """What a learner has to look at, in the order of Anki's dialogs; empty for a published setup."""
    found = [] if fields == layout.fields else ["the fields or their order"]
    names = [template.slot.template_name for template in layout.templates]
    if [name for name, _, _ in templates] != names:
        return [*found, "the names or the order of the card templates"]
    pairs = list(zip(templates, layout.with_backs(variant), strict=True))
    fronts = [name for (name, front, _), published in pairs if front != published.front]
    backs = [name for (name, _, back), published in pairs if back != published.back]
    for side, changed in (("front", fronts), ("back", backs)):
        if changed:
            more = f" and {len(changed) - 1} more" if len(changed) > 1 else ""
            found.append(f'the {side} of "{changed[0]}"{more}')
    return found


__all__ = ["Finding", "compare_reference_note_types"]
