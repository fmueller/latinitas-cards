"""The one rule that keeps a file the user names from replacing or joining this tool's own state files.

A state file is known by its content, whatever its name is and whichever deck it belongs to. One that is
damaged from its start on is known only by its usual name. Reading stops after the first bytes of any file
that is not JSON, so a large CSV or package costs nothing.
"""

from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path
from typing import Literal

from .checkpoint import CHECKPOINT_SUFFIX, NOMINAL_CHECKPOINT, NOMINAL_CHECKPOINT_SUFFIX
from .source_streams import FREE_NAME, OutputRefused, folders_on_the_way, link_chain, reject_streams

type StateKind = Literal[
    "decisions", "identity", "checkpoint", "nominal-checkpoint", "managed", "mandate", "revocation", "review",
    "receipt", "stream", "run",
]  # fmt: skip

DEFAULT_DIRECTORY = (".latinitas", "delegation")
REVIEW_SUFFIX = ".latinitas-review"
DECISIONS_PLACE = "the place for decisions"
_MANDATE_FOLDERS = ("mandates", "revocations")

_DESCRIPTIONS: dict[StateKind, str] = {
    "decisions": "a file with recorded decisions",
    "identity": "the identity file of a deck",
    "checkpoint": "a verb checkpoint of an earlier export",
    "nominal-checkpoint": "a nominal checkpoint of an earlier export",
    "managed": "a managed state file",
    "mandate": "a delegation mandate",
    "revocation": "the revocation of a delegation mandate",
    "review": "a review record",
    "receipt": "the receipt of an earlier export",
    "stream": "the record of a source stream",
    "run": "the record of a pipeline run",
}
_FORMATS: dict[str, StateKind] = {
    "latinitas-observed-baseline": "managed",
    "latinitas-review-mandate": "mandate",
    "latinitas-mandate-revocation": "revocation",
    "latinitas-acceptance": "review",
    "latinitas-curated-approval": "review",
    "latinitas-human-review-provenance": "review",
    "latinitas-export-receipt": "receipt",
    "latinitas-selection-receipt": "receipt",
    "latinitas-selection-index": "receipt",
    "latinitas-source-stream": "stream",
    "latinitas-grammar-run": "run",
}
# Keys at the top, or in the first level of objects below a key. They tell the files without a format name, and
# those whose format name comes after content that can fill many megabytes or can be cut off before it.
_SHAPES: tuple[tuple[StateKind, str | None, frozenset[str]], ...] = (
    ("decisions", "decisions", frozenset({"base_fingerprint"})),
    ("decisions", "archived", frozenset({"entry", "archived_at"})),
    ("identity", "entries", frozenset({"source_identity", "fingerprint"})),
    ("identity", None, frozenset({"source_columns", "entries"})),
    ("checkpoint", None, frozenset({"checkpoint_version"})),
    ("checkpoint", None, frozenset({"source_scope", "note_schema", "template_registry_digest"})),
    ("managed", "anchors", frozenset({"approval", "fields"})),
    ("review", None, frozenset({"assertions", "binding", "checks"})),
    ("review", "author", frozenset({"configuration_sha256", "session_id"})),
    ("review", None, frozenset({"attestation", "check_input_sha256s"})),
    ("receipt", "cards", frozenset({"decision_ids", "owned_fields"})),
    ("receipt", "emitted_cards", frozenset({"note_id", "card_key"})),
)
_NAMES: dict[str, StateKind] = {
    ".latinitas.json": "identity",
    CHECKPOINT_SUFFIX: "checkpoint",
    NOMINAL_CHECKPOINT_SUFFIX: "nominal-checkpoint",
    ".claims.json": "decisions",
    ".streams": "stream",
    REVIEW_SUFFIX: "review",
}
_ARCHIVED = re.compile(r"\.claims\.json\.[0-9a-f]{64}\.json\Z")
_RECORD_FILE = re.compile(r"[0-9a-f]{64}\.json", re.IGNORECASE)
# Where a pipeline run keeps its reviews, what they rest on, and its receipts.
_RUN_FOLDERS = ("decisions", "stages", "artifacts", "analyses", "selection")

_BLANK = b"\xef\xbb\xbf \t\r\n"
_FIRST_READ = 4096
_MOST_READ = 256 * 1024
# A string can also end where the text was cut. Otherwise the search would start again at every quote in it.
_TOKEN = re.compile(r'"[^"\\]*+(?:\\.[^"\\]*+)*+(?:"|\\?\Z)|[{}\[\],:]|[^\s{}\[\],:"]++', re.DOTALL)


# Content ---------------------------------------------------------------------------------------------


def state_kind(path: Path) -> StateKind | None:
    """What kind of state file this is by its content, also if it is damaged further on or from a newer version."""
    if not os.path.isfile(path):
        return None
    with path.open("rb") as stream:
        head = b""
        while not head and stream.tell() < _MOST_READ:
            block = stream.read(_FIRST_READ)
            if not block:
                return None
            head = block.lstrip(_BLANK)
        if not head.startswith((b"{", b"[")):
            return None
        head += stream.read(_MOST_READ - len(head))
    return _kind(head.decode("utf-8", errors="replace"))


def _kind(text: str) -> StateKind | None:
    found: StateKind | None = None
    seen: dict[str | None, set[str]] = {}
    values: dict[str, str] = {}
    for parent, key, value in _keys(text):
        if value is not None:
            values.setdefault(key, value)
            if key == "format" and value.startswith('"'):
                return _FORMATS.get(value.strip('"'))
        keys = seen.setdefault(parent, set())
        keys.add(key)
        if found is None:
            found = next((kind for kind, below, shape in _SHAPES if below == parent and shape <= keys), None)
        if found == "checkpoint" and "note_family" in values:
            nominal = values["note_family"].strip('"') == NOMINAL_CHECKPOINT.note_family
            return "nominal-checkpoint" if nominal else found
        if found not in (None, "checkpoint"):
            return found
    if found is None and "decisions" in values and values.get("version", "")[:1].isdigit():
        # Damaged entries, or none at all. Other programs also write these two keys.
        empty = values["decisions"] == "[" and "decisions" not in seen
        return "decisions" if empty or '_fingerprint"' in text else None
    return found


def _keys(text: str) -> Iterator[tuple[str | None, str, str | None]]:
    """The keys of the first object, and of the objects one level below each of them, in the order of the text.

    The text can stop or be damaged anywhere. A key at the top comes again with the first token of its value, and
    an entry of a list below it that is no object counts as an object with an empty key.
    """
    containers: list[str] = []
    top = ""
    expects_key = False
    for match in _TOKEN.finditer(text, max(text.find("{"), 0)):
        token = match[0]
        if len(containers) == 1 and not expects_key and token not in "}],:":
            yield None, top, token
        if token in ("{", "["):
            containers.append(token)
            expects_key = token == "{"
        elif token in ("}", "]"):
            containers.pop()
            if not containers:
                return
            expects_key = False
        elif token == ",":
            expects_key = containers[-1] == "{"
        elif token[0] == '"' and expects_key:
            if len(containers) == 1:
                top = token[1:-1]
                yield None, top, None
            elif len(containers) == 3:
                yield top, token[1:-1], None
            expects_key = False
        elif token != ":" and len(containers) == 2 and containers[-1] == "[":
            yield top, "", None


# Names and folders -----------------------------------------------------------------------------------


def _named_kind(path: Path) -> StateKind | None:
    """What a file of this name is read as, also if it does not exist, and for a lock the file it belongs to."""
    # On a disk that ignores case, as on most Macs, another spelling is the same file.
    name = path.name.casefold().removesuffix(".lock")
    if _ARCHIVED.search(name):
        return "decisions"
    return next((kind for ending, kind in _NAMES.items() if name.endswith(ending)), None)


def _spellings(path: Path) -> list[Path]:
    """The path, every path that it leads through as a link, and the real one."""
    return [*(step.absolute() for step in link_chain(path)), path.resolve()]


def _folded(path: Path) -> tuple[str, ...]:
    return tuple(unicodedata.normalize("NFC", part).casefold() for part in path.parts)


def same_place(first: Path, second: Path) -> bool:
    """Whether two paths differ at most in letter case while one of them does not exist yet."""
    if first.exists() and second.exists():
        return False
    return _folded(first.resolve()) == _folded(second.resolve())


def _holds_records(folder: Path) -> bool:
    with suppress(OSError):
        return any(map(_RECORD_FILE.fullmatch, os.listdir(folder)))
    return False


def _leads_to(path: Path) -> tuple[Path, ...]:
    """The path itself, every folder on the way, and what the path is a link to, because a writer could replace it."""
    return (path.absolute(), *folders_on_the_way(path), path.resolve())


def among_mandates(path: Path, *directories: Path) -> bool:
    """Whether a path lies among the mandates in one of these directories or in any that can be recognized.

    That is the default directory of any file, and a folder with one of the two names if either holds a record. A
    directory named with ``--delegation`` can also hold other files, for example those of the whole project.
    """
    real = _folded(path.resolve())
    # Each folder can be a link to one with another name.
    named = [_folded((directory / name).resolve()) for directory in directories for name in _MANDATE_FOLDERS]
    if any(real[: len(folder)] == folder for folder in named):
        return True
    for folder in _leads_to(path):
        parts = _folded(folder)
        if parts[-2:] == DEFAULT_DIRECTORY:
            return True
        siblings = (folder, *(folder.parent / name for name in _MANDATE_FOLDERS))
        if parts[-1] in _MANDATE_FOLDERS and any(map(_holds_records, siblings)):
            return True
    return False


def _is_pipeline_run(folder: Path) -> bool:
    """Whether a pipeline run keeps its files here, also if its ``run.json`` is damaged or missing."""
    if os.path.lexists(folder / "accounting-custody.json"):
        return True
    try:
        return state_kind(folder / "run.json") == "run"
    except OSError:
        return True


def _among_reviews(path: Path) -> bool:
    """Whether a path is or lies in a review directory, approval history, or a run's reviews or receipts."""
    for folder in _leads_to(path):
        name = _folded(folder)[-1]
        if name.endswith(REVIEW_SUFFIX) or name == "curated-history":
            return True
        if name in _RUN_FOLDERS and _is_pipeline_run(folder.parent):
            return True
        # A curated run keeps its receipts in a folder. A selection of `corpus-cards` can have this name too.
        if name == "selection" and os.path.lexists(folder.parent / "curated-history") and not os.path.isfile(folder):
            return True
    return False


# Refusals --------------------------------------------------------------------------------------------


def _reject_mandates(output: Path, written: Path) -> None:
    if among_mandates(written):
        raise OutputRefused(output, "lies among the delegation mandates; choose another folder")


def _reject_folders(output: Path, written: Path) -> None:
    if _among_reviews(written):
        raise OutputRefused(output, "lies among reviews or receipts of cards; choose another folder")
    # Some commands create the folders of a path. One with the name of a state file would be read as a damaged one.
    if any(_named_kind(folder) and not os.path.lexists(folder) for folder in folders_on_the_way(written)):
        raise OutputRefused(output, "needs a new folder with a name for this tool's own files; choose another name")


def _reject_records(output: Path, written: Path) -> None:
    _reject_mandates(output, written)
    _reject_folders(output, written)


def reject_new_store(directory: Path) -> None:
    """Refuse a directory for new mandates that lies among those of another one or among other state."""
    reject_streams(directory=directory)
    for spelling in _spellings(directory):
        _reject_mandates(directory, spelling.parent / "file")
    _reject_folders(directory, directory / "file")


def reject_state(
    *outputs: Path | None, directory: Path | None = None, below_streams: bool = False, any_name: bool = False
) -> None:
    """Refuse every output that is a state file, has the name of one, or lies among them.

    Call it with all outputs of a command before its first write. ``directory`` is one in which the command
    creates folders. ``below_streams`` also closes every folder below a name that ends in ``.streams``, not only
    the streams. ``any_name`` is for a file that the command reads first and that only its content can rule out.
    """
    reject_streams(*outputs, directory=directory)
    if directory is not None:
        _reject_records(directory, directory / "file")
    for output in filter(None, outputs):
        spellings = _spellings(output)
        if below_streams and any(part.endswith(".streams") for path in spellings for part in _folded(path)):
            raise OutputRefused(output, "lies in a directory for source streams; choose a path outside of it")
        _reject_records(output, output)
        kind = _existing_kind(output)
        if kind is not None:
            raise OutputRefused(output, f"is {_DESCRIPTIONS[kind]}; choose another path")
        if not any_name and any(map(_named_kind, spellings)):
            raise OutputRefused(output, "has a name for this tool's own files about a deck; choose another name")


def other_state(path: Path, kind: StateKind) -> str | None:
    """What a file is, if it is another kind of state than ``kind``."""
    found = _existing_kind(path)
    return None if found in (None, kind) else f"is {_DESCRIPTIONS[found]}, not {_DESCRIPTIONS[kind]}"


def holds_decisions(path: Path) -> bool:
    """Whether a file holds recorded decisions; one that cannot be opened does not count."""
    try:
        return state_kind(path) == "decisions"
    except OSError:
        return False


def misplaced_state(path: Path, kind: StateKind, decisions: Path | None) -> tuple[str, str] | None:
    """What a file is that no run may replace at the place of ``kind``, and the name that it should get.

    ``decisions`` is where decisions of this source count, if that is known. They must not replace others there. A
    checkpoint at the place of the other one is no such file, because an approval may replace a wrong checkpoint.
    """
    found = _existing_kind(path)
    if found in (None, kind) or {found, kind} == {"checkpoint", "nominal-checkpoint"}:
        return None
    back = found == "decisions" and decisions is not None and not os.path.lexists(decisions)
    return f"The file {path} {other_state(path, kind)}", f"{decisions}, {DECISIONS_PLACE}" if back else FREE_NAME


def reject_other_state(path: Path, kind: StateKind) -> None:
    """Refuse a file that a command reads and writes again as one kind of state, but that is another kind."""
    if (other := other_state(path, kind)) is not None:
        raise OutputRefused(path, f"{other}; name another file", is_option=True)
    found = _existing_kind(path)
    named = next(filter(None, map(_named_kind, _spellings(path))), None)
    if found is None and named not in (None, kind):
        reason = f"has a name that is reserved for this tool's own files, but not for {_DESCRIPTIONS[kind]}"
        raise OutputRefused(path, f"{reason}; name another file", is_option=True)
    if not path.exists():
        _reject_records(path, path)


def _existing_kind(path: Path) -> StateKind | None:
    try:
        return state_kind(path)
    except OSError as error:
        raise OutputRefused(path, "cannot be read, so it may be a state file; choose another path") from error
