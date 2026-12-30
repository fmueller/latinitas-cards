"""Source streams: the learner's recorded statement that several files are exports of one collection.

A stream keeps one verb checkpoint, one nominal checkpoint and one decision file for all of its
exports, in ``<profile>.streams/<stream-id>/``. Only a confirmation puts a file into a stream: equal
note GUIDs, file names and the profile path never do. This module finds the stream of a run, decides
which state files count, and writes them so that an interrupted write can be undone.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import tempfile
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from itertools import takewhile
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .atomic_io import atomic_replace
from .canonical import digest
from .checkpoint import (
    CHECKPOINT_SUFFIX,
    GLOBAL_SOURCE_SCOPE,
    NOMINAL_CHECKPOINT,
    NOMINAL_CHECKPOINT_SUFFIX,
    VERB_CHECKPOINT,
    CheckpointError,
    PriorExportCheckpoint,
)
from .claim_sidecar import Sidecar, StoredDecision, decisions_lock, load_sidecar, parse_sidecar, sidecar_path
from .cli_contract import Code, ContractError
from .profile import DeckProfile

type CheckpointKind = Literal["checkpoint", "nominal-checkpoint"]
type StateKind = Literal["checkpoint", "nominal-checkpoint", "claims"]
type Disposition = Literal["adopted", "replaced", "ignored"]
KINDS: tuple[StateKind, ...] = ("checkpoint", "nominal-checkpoint", "claims")
LAYOUTS = {"checkpoint": VERB_CHECKPOINT, "nominal-checkpoint": NOMINAL_CHECKPOINT}
STREAM_FILE, PENDING_FILE, BACKUP_DIRECTORY = "stream.json", "pending.json", "backup"
# Lies in the ``*.streams`` directory itself, next to the streams.
STREAMS_LOCK = ".lock"
_SUFFIX = ".streams"
ID_PREFIX = "stream-"
_GENERATED_ID = re.compile(rf"{ID_PREFIX}[0-9a-f]{{32}}", re.IGNORECASE)
_STAGED = ".staged"
_MAX_LINKS = 40  # Linux follows no more either, so a loop ends here.
_Text = Annotated[str, Field(min_length=1)]
_Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


# Between the lines of a message that has one for each situation. No path can hold it, so none can forge a line.
LINE_BREAK = "\0"
FREE_NAME = "a name that no file has yet"
FREE_NAMES = "names that no file has yet"
RECORDED_DECISIONS = "is a file with recorded decisions, not a nominal checkpoint"


class StreamError(ValueError):
    """A refusal that names the file it is about and the next step."""

    def __init__(self, code: str, message: str, path: Path | None = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.path = path


class OutputRefused(ContractError, ValueError):
    """An output among files that this tool keeps. Some commands report one base class, some the other."""

    def __init__(self, output: Path, reason: str, *, is_option: bool = False) -> None:
        # The file of an option such as --checkpoint is read too, so it is not called an output.
        message = f"{output} {reason}" if is_option else f"The output {reason}: {output}"
        super().__init__(Code.ALIAS, message, path=str(output))


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    def to_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"


class ConfirmedSource(_Record):
    sha256: _Sha256
    name: _Text
    confirmed_at: _Text


class MigratedFile(_Record):
    """What the learner chose for a state file next to an input; the newest entry of a hash counts."""

    name: _Text
    sha256: _Sha256
    kind: StateKind
    disposition: Disposition


class StreamRecord(_Record):
    format: Literal["latinitas-source-stream"] = "latinitas-source-stream"
    version: Literal[1] = 1
    stream_id: _Text
    name: _Text
    source_scope: _Text
    identity_config_sha256: _Sha256
    confirmed_by: _Text
    # The confirmed packages. A CSV belongs to a stream by its scope alone.
    sources: tuple[ConfirmedSource, ...] = ()
    migrated_from: tuple[MigratedFile, ...] = ()
    # Kinds of files that the stream has had, so that a lost one is noticed.
    holds: tuple[StateKind, ...] = ()


class PendingFile(_Record):
    """One file of an interrupted write; paths inside the stream directory are relative to it."""

    path: _Text
    old_sha256: _Sha256 | None
    new_sha256: _Sha256 | None
    backup: _Text | None
    staged: _Text | None


class Pending(_Record):
    stream_id: _Text
    name: _Text
    files: tuple[PendingFile, ...]


def link_chain(path: Path) -> tuple[Path, ...]:
    """The path and every path that it leads through as a symbolic link."""
    paths = [path]
    # Unlike ``Path.is_symlink`` of Python 3.13, this never raises for a path that cannot be looked up.
    while os.path.islink(paths[-1]) and len(paths) <= _MAX_LINKS:
        paths.append(paths[-1].parent / paths[-1].readlink())
    return tuple(paths)


def content_sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def file_sha256(path: Path) -> str | None:
    """The hash of the content, or None if there is no file."""
    try:
        return content_sha256(path.read_bytes())
    except FileNotFoundError:
        return None


def identity_config_sha256(profile: DeckProfile) -> str:
    value = {"note_type": profile.note_type, "source_identity": profile.source_identity.model_dump(mode="json")}
    return digest(value).removeprefix("sha256:")


def adjacent_file(source: Path, kind: StateKind) -> Path:
    """Where a state file lies without a stream."""
    if kind == "claims":
        return sidecar_path(source)
    return Path(f"{source}{CHECKPOINT_SUFFIX if kind == 'checkpoint' else NOMINAL_CHECKPOINT_SUFFIX}")


def streams_command(*arguments: object) -> str:
    """A command for a message, quoted so that it can be pasted."""
    return f"`latinitas-cards streams {shlex.join(map(str, arguments))}`"


def and_list(items: Sequence[str]) -> str:
    *before, last = items
    return f"{', '.join(before)} and {last}" if before else last


def manifest_option(source: Path | str, manifest: Path | None) -> tuple[str, ...]:
    """The option that a command for this source needs if its identity file is not at the default place."""
    default = manifest is None or manifest == Path(f"{source}.latinitas.json")
    return () if default else ("--manifest", str(manifest))


def decision_steps(
    source: Path, stream: Stream | None = None, *, input_is_earlier: bool = False
) -> tuple[tuple[str, ...], str]:
    """How the decisions of an earlier export come along: the steps before its other files are taken over, and what
    to say after them.

    ``input_is_earlier`` says that the command after the steps has that export, FILE, as its input.
    """
    own = sidecar_path(source)
    counting = own if stream is None else stream.file("claims")
    if counting.exists():
        return (), (
            f"If {counting} does not hold the decisions of the earlier export, those do not count here, also no "
            "rejection: record them here again before you export."
        )
    lost = "your earlier decisions do not count here, also no rejection."
    if input_is_earlier:
        return (
            (),
            f"If FILE has a decision file next to it, add `--adopt-state claims` to that command. Without it, {lost}",
        )
    # Following an advice must never replace a file.
    exists = f" (first rename the file there to {FREE_NAME} if it is another one)" if own.exists() else ""
    # The command asks only about a file that the stream does not know yet, and passes over any other in silence.
    option = "" if stream is None else ", then add `--adopt-state claims` to the next command"
    return (
        f"copy the decision file EARLIER.claims.json to {own}{exists}{option}",
    ), f"Without that decision file, {lost}"


def one_way_per_line(problem: str, *ways: str) -> str:
    """A message with a line for each situation."""
    return LINE_BREAK.join((problem, *ways))


def in_one_line(message: str) -> str:
    """The same message for a list or a JSON string, which cannot show lines."""
    return message.replace(LINE_BREAK, " - ")


def take_over_package(
    source: Path,
    profile: Path | str,
    kind: StateKind,
    checkpoint: Path | str,
    *,
    before: tuple[str, ...] = (),
    decisions_are_back: bool = False,
) -> tuple[str, str]:
    """The ways to continue an earlier export of a package in a new stream; ``before`` are steps for both.

    ``decisions_are_back`` says that an earlier step of the message has put them next to the source.
    """

    def confirm(file: Path | str, *options: object) -> str:
        return "run " + streams_command("confirm", "--input", file, "--profile", profile, *options)

    earlier = (confirm("EARLIER", "--new", "NAME", "--adopt-state"), confirm(source, "--continue", "NAME"))
    steps, after = ((), "") if decisions_are_back else decision_steps(source)
    copy = confirm(source, "--new", "NAME", f"--{kind}", checkpoint, "--adopt-state")
    return (
        "This is a later export under a new name, and the earlier file EARLIER is still there, with its other files "
        f"next to it: {', then '.join((*before, *earlier))}. NAME is a name that you choose. This also keeps your "
        "decisions.",
        f"You only have a copy of the checkpoint of an earlier export EARLIER, {checkpoint}: "
        f"{', then '.join((*before, *steps, copy))}. {after}".rstrip(),
    )


def free_link(place: Path) -> str:
    """The step before a file can get to a place where a link leads nowhere."""
    return f"rename the link {place} to {FREE_NAME}, then " if os.path.islink(place) and not place.exists() else ""


def damaged_other(kind: CheckpointKind) -> str:
    """The way on if a command of ``take_over_package`` stops at the checkpoint of the other cards."""
    other = "noun and adjective" if kind == "checkpoint" else "verb"
    return (
        f"A command stops because the checkpoint for the {other} cards is damaged: restore that file from a backup, or "
        f"rename it to {FREE_NAME}, then repeat the command."
    )


def folders_on_the_way(path: Path) -> list[Path]:
    """Every folder that a path leads through, also as a symbolic link to another one."""
    current, rest, links = Path("/"), list(path.absolute().parts[1:]), 0
    folders: list[Path] = []
    kept = 0
    while rest:
        part = rest.pop(0)
        if part == "..":
            # The path leaves this folder again. One that holds a link still counts, because a writer could replace
            # the link, and so does a missing one, because creating the parent folders of the path creates it.
            if len(folders) > kept and os.path.lexists(folders[-1]):
                folders.pop()
            current = current.parent
            continue
        step = current / part
        if rest:
            folders.append(step)
        if os.path.islink(step) and links < _MAX_LINKS:
            links += 1
            kept = len(folders)
            rest[:0] = step.readlink().parts
        else:
            current = step
    # Python resolves more links than Linux does.
    return [*folders, *path.resolve().parents]


def _named_like_streams(path: Path) -> bool:
    """On a file system that ignores letter case, another spelling is the same directory."""
    return path.name.casefold().endswith(_SUFFIX)


def containing_stream(path: Path) -> Path | None:
    """The stream directory, of any profile, that a path leads into or through."""

    def found(folder: Path) -> bool:
        if _named_like_streams(folder.parent) and (
            folder.name.casefold().startswith(ID_PREFIX)
            or _is_stream(folder)
            # A command that creates this folder would leave a damaged stream behind.
            or not os.path.lexists(folder)
        ):
            return True
        # Links can give a ``*.streams`` directory or a stream in it another name.
        if _GENERATED_ID.fullmatch(folder.name):
            return True
        try:
            content = json.loads((folder / STREAM_FILE).read_bytes())
        except (OSError, ValueError, RecursionError):
            return False
        return isinstance(content, dict) and content.get("format") == StreamRecord.model_fields["format"].default

    return next((folder.resolve() for folder in folders_on_the_way(path) if found(folder)), None)


def _is_streams_lock(path: Path) -> bool:
    """Whether this is the lock of a ``*.streams`` directory, which can have another name behind a link."""

    def holds_streams(folder: Path) -> bool:
        if _named_like_streams(folder):
            return True
        with suppress(OSError):
            return any(_GENERATED_ID.fullmatch(child.name) for child in folder.iterdir())
        return False

    return any(p.name.casefold() == STREAMS_LOCK and holds_streams(p.parent) for p in (path.absolute(), path.resolve()))


def leads_to_streams(path: Path) -> bool:
    """Whether a path lies in a stream directory or is a link to one, which a writer would replace.

    The target of the link can be out of reach for a while, for example on a disk that is not mounted.
    """
    if containing_stream(path) is not None or _is_streams_lock(path):
        return True
    if not os.path.islink(path) or os.path.isfile(path):
        return False
    return any(map(_named_like_streams, link_chain(path))) or containing_stream(path / STREAM_FILE) is not None


def reject_streams(*outputs: Path | None, directory: Path | None = None) -> None:
    """Refuse outputs that lead to a stream of any profile. Call it before the first write of a command.

    ``directory`` is one in which the command creates folders. In a ``*.streams`` directory they would count as streams.
    """
    paths = [(output, output) for output in outputs if output is not None]
    if directory is not None:
        paths.append((directory, directory / ID_PREFIX / "file"))
    for output, written in paths:
        if leads_to_streams(written):
            folder = containing_stream(written)
            if folder is not None and _named_like_streams(folder.parent) and not os.path.lexists(folder):
                place = "needs a new folder in a directory whose name ends in .streams"
                raise OutputRefused(output, f"{place}; such names are reserved for source streams, choose another path")
            raise OutputRefused(output, "lies in a source stream directory; choose a path outside of it")


# Writing ---------------------------------------------------------------------------------------------


@contextmanager
def file_lock(path: Path) -> Iterator[None]:
    with path.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def flush_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def stage(target: Path, payload: bytes, mode: int | None = None) -> Path:
    """Write and flush a hidden file beside ``target``."""
    descriptor, name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=_STAGED, dir=target.parent)
    staged = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if mode is not None:
            staged.chmod(mode)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    return staged


def _replace(staged: Path, target: Path) -> None:
    os.replace(staged, target)
    flush_directory(target.parent)


def _remove(path: Path) -> None:
    path.unlink(missing_ok=True)
    flush_directory(path.parent)


def _discard_leftovers(directory: Path) -> None:
    """Remove what an interruption can leave behind while nothing is pending."""
    shutil.rmtree(directory / BACKUP_DIRECTORY, ignore_errors=True)
    for staged in directory.glob(f".*{_STAGED}"):
        staged.unlink(missing_ok=True)


def write_files(directory: Path, stream_id: str, name: str, files: Mapping[Path, bytes | None]) -> None:
    """Replace or remove several files so that ``recover`` can undo an interrupted write.

    The caller holds the lock of the stream. ``commit_csv_artifacts`` cannot do this: it undoes its work
    after an error, but not after the process was killed.
    """
    if (directory / PENDING_FILE).exists():
        raise _incomplete(directory, name)
    _discard_leftovers(directory)
    backups = directory / BACKUP_DIRECTORY
    entries: list[PendingFile] = []
    try:
        backups.mkdir()
        for index, (path, payload) in enumerate(files.items()):
            # A link stays a link: the file it leads to is replaced, and its old content can come back. If that is gone,
            # a state file replaces the link, because its old folder can belong to something else now.
            dead = path.parent == directory and not os.path.exists(path)
            target = directory.resolve() / path.name if dead else path.resolve()
            old = target.read_bytes() if target.exists() else None
            if payload is None and old is not None and old not in files.values():
                # The file was missing when this write was planned, so nobody has chosen to give it up.
                raise changed_meanwhile(str(path))
            backup = backups / f"{index}.old"
            if old is not None:
                _replace(stage(backup, old, target.stat().st_mode & 0o777), backup)
            elif dead and path.is_symlink():
                os.symlink(os.readlink(path), backup)
            staged = None if payload is None else stage(target, payload)
            entries.append(
                PendingFile(
                    path=_recorded(target, directory),
                    old_sha256=None if old is None else content_sha256(old),
                    new_sha256=None if payload is None else content_sha256(payload),
                    backup=str(backup.relative_to(directory)) if os.path.lexists(backup) else None,
                    staged=None if staged is None else _recorded(staged, directory),
                )
            )
        flush_directory(backups)
        flush_directory(directory)
        pending = Pending(stream_id=stream_id, name=name, files=tuple(entries))
        _replace(stage(directory / PENDING_FILE, pending.to_json().encode()), directory / PENDING_FILE)
        for entry in entries:
            if entry.staged is None:
                _remove(directory / entry.path)
            else:
                _replace(directory / entry.staged, directory / entry.path)
        (directory / PENDING_FILE).unlink()
    except BaseException as error:
        _undo_failed_write(directory, name, entries, error)
        if isinstance(error, OSError):
            message = f"No output or state was changed, because a file could not be written: {error}"
            raise StreamError("stream_write_failed", message) from error
        raise
    # The write is complete; what is left cannot count any more.
    with suppress(OSError):
        flush_directory(directory)
        _discard_leftovers(directory)


def _undo_failed_write(directory: Path, name: str, entries: Iterable[PendingFile], error: BaseException) -> None:
    try:
        if (directory / PENDING_FILE).exists():
            recover(directory)
        for entry in entries:
            if entry.staged is not None:
                (directory / entry.staged).unlink(missing_ok=True)
        _discard_leftovers(directory)
    except (OSError, ValueError):
        if (directory / PENDING_FILE).exists():
            raise _incomplete(directory, name) from error


def _recorded(path: Path, directory: Path) -> str:
    inside = directory.resolve()
    return str(path.relative_to(inside) if path.is_relative_to(inside) else path)


def _check_pending(directory: Path, pending: Pending) -> None:
    """Accept only the staged files and backups that ``write_files`` makes, because recovery deletes them."""
    if pending.stream_id != directory.name:
        raise ValueError("it belongs to another stream")
    for entry in pending.files:
        target = directory / entry.path
        if entry.backup is not None and (directory / entry.backup).parent != directory / BACKUP_DIRECTORY:
            raise ValueError("a backup lies elsewhere")
        if entry.staged is not None:
            staged = directory / entry.staged
            if staged.parent != target.parent or not (
                staged.name.startswith(f".{target.name}.") and staged.name.endswith(_STAGED)
            ):
                raise ValueError("a staged file lies elsewhere")


def _is_gone(path: Path) -> bool:
    try:
        path.lstat()
    except FileNotFoundError:
        return True
    except OSError:
        pass
    return False


def _folder_missing(target: Path) -> StreamError:
    """``pending.json`` holds absolute paths, so a moved project no longer has its files where they are recorded."""
    missing = target.parent
    while not os.path.isdir(missing.parent):
        missing = missing.parent
    return StreamError(
        "stream_recovery_conflict",
        f"The folder {missing} no longer exists or cannot be opened, so {target} cannot be restored and nothing was "
        "changed. If you moved or renamed the project, move it back, run this command there, and then move it again. "
        f"If you deleted the folder, create {target.parent} again and repeat the command. If it cannot be opened, "
        "restore the access to it.",
    )


def _folder_restricted(folder: Path, target: Path) -> StreamError:
    return StreamError(
        "stream_recovery_conflict",
        f"The folder {folder} cannot be opened, listed or changed, so {target} cannot be put back or removed, and "
        "nothing was changed. Restore the access to that folder and repeat the command.",
    )


def recover(directory: Path) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    """Put back every file of an interrupted write; checks all of them before it changes one.

    The caller holds the lock of the stream. Returns the files that were restored or removed, and the new files
    whose folder no longer exists. The contract counts those as removed, but a moved project can still have them.
    """
    try:
        pending = Pending.model_validate_json((directory / PENDING_FILE).read_bytes())
        _check_pending(directory, pending)
    except (OSError, ValueError) as error:
        raise StreamError(
            "stream_recovery_conflict",
            f"{directory / PENDING_FILE} cannot be read or does not describe a write into this stream, so nothing "
            "was changed. Restore it from a backup.",
        ) from error
    # The old content, the backup of a link, or None for a file that was new.
    restored: dict[Path, bytes | Path | None] = {}
    modes: dict[Path, int] = {}
    not_found: list[Path] = []
    for entry in pending.files:
        target = directory / entry.path
        # Unlike ``Path.is_dir`` of Python 3.13, this never raises for a folder that cannot be entered.
        if not os.path.isdir(target.parent):
            # A folder that only cannot be opened can still hold the file.
            if entry.old_sha256 is not None or not _is_gone(target.parent):
                raise _folder_missing(target)
            not_found.append(target)
            continue
        if not os.access(target.parent, os.X_OK):
            raise _folder_restricted(target.parent, target)
        # Only a link whose target was gone has a backup, but no old content. The target can be back by now.
        link = directory / entry.backup if entry.backup is not None and entry.old_sha256 is None else None
        if link is not None and target.is_symlink():
            continue
        try:
            current = file_sha256(target)
        except OSError:
            current = "unreadable"
        if current not in (entry.old_sha256, entry.new_sha256, None):
            raise StreamError(
                "stream_recovery_conflict",
                f"{target} was changed after the interrupted write, so nothing was changed. "
                "Move that file away and repeat the command.",
            )
        if link is None and current == entry.old_sha256:
            continue
        if link is None and entry.old_sha256 is None:
            restored[target] = None
            continue
        backup = directory / (entry.backup or "")
        try:
            content = backup.read_bytes() if link is None else b""
        except OSError:
            content = b""
        intact = content_sha256(content) == entry.old_sha256 if link is None else link.is_symlink()
        if entry.backup is None or not intact:
            again = "Restore one of the two files from a backup of your own and repeat the command."
            if link is not None:
                again = (
                    f"{target} was a link to a missing file: move a file there away, create that link again, even "
                    "if it leads nowhere, and repeat the command."
                )
            raise StreamError(
                "stream_recovery_conflict",
                f"The backup {backup} of {target} is missing or damaged, so nothing was changed. {again}",
            )
        if link is not None:
            restored[target] = link
            continue
        restored[target], modes[target] = content, backup.stat().st_mode & 0o777
    left = [directory / entry.staged for entry in pending.files if entry.staged is not None]
    # To flush a folder, it must be readable too. A folder that only has a staged file left is not flushed.
    flushed = dict.fromkeys((*restored, directory / PENDING_FILE), os.R_OK | os.W_OK | os.X_OK)
    for path, access in (flushed | dict.fromkeys(filter(os.path.lexists, left), os.W_OK | os.X_OK)).items():
        if not os.access(path.parent, access):
            raise _folder_restricted(path.parent, path)
    path = directory
    try:
        for path, payload in restored.items():
            if payload is None:
                _remove(path)
            elif isinstance(payload, Path):
                _replace(payload, path)
            else:
                _replace(stage(path, payload, modes[path]), path)
        for path in left:
            path.unlink(missing_ok=True)
        path = directory / PENDING_FILE
        _remove(path)
    except OSError as error:
        raise StreamError(
            "stream_recovery_conflict",
            f"The recovery could not be finished in the folder {path.parent}: {error}. Make sure that this folder can "
            "be changed and has free space, and repeat the command. It restores what is left.",
        ) from error
    _discard_leftovers(directory)
    return tuple(restored), tuple(not_found)


# Streams of a profile --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Stream:
    directory: Path
    record: StreamRecord
    # The identity file that the run was given with ``--manifest``; the commands in its messages need it too.
    manifest: Path | None = field(default=None, compare=False)

    @classmethod
    def load(cls, directory: Path) -> Stream:
        record = StreamRecord.model_validate_json((directory / STREAM_FILE).read_bytes())
        if record.stream_id != directory.name:
            raise ValueError(f"it belongs to the directory {record.stream_id}")
        return cls(directory, record)

    def file(self, kind: StateKind) -> Path:
        return self.directory / f"{kind}.json"

    def lacks(self, kind: StateKind) -> bool:
        """Whether there is no such file; decisions behind a link are lost with the file that it leads to."""
        try:
            self.file(kind).stat(follow_symlinks=kind == "claims")
        except OSError as error:
            return isinstance(error, FileNotFoundError)
        return False

    def has_decisions(self) -> bool:
        """Whether decisions of the stream count; a file that cannot be read is reported elsewhere."""
        try:
            return bool(load_sidecar(self.file("claims")).decisions)
        except (OSError, ValueError):
            return True

    def confirm_command(self, source: Path | str, *options: str) -> str:
        """The command that adds or changes something for a file of this stream."""
        profile = profile_of(self.directory.parent)
        named = ("--continue", self.record.name, *manifest_option(source, self.manifest))
        return streams_command("confirm", "--input", source, "--profile", profile, *named, *options)

    @property
    def label(self) -> str:
        return f'The stream "{self.record.name}" in {self.directory}'

    def choices(self, kind: StateKind, sha256: str) -> tuple[MigratedFile, ...]:
        """What the learner chose for a file with this content, the newest choice first."""
        return tuple(e for e in reversed(self.record.migrated_from) if (e.kind, e.sha256) == (kind, sha256))

    def choice(self, kind: StateKind, sha256: str) -> Disposition | None:
        return next((entry.disposition for entry in self.choices(kind, sha256)), None)

    def gave_up(self, sha256: str, name: str) -> bool:
        """Whether the learner left out decisions for an input with this name, and has not taken them over since."""
        ignored = takewhile(lambda entry: entry.disposition == "ignored", self.choices("claims", sha256))
        return any(entry.name == name for entry in ignored)

    @contextmanager
    def locked(self) -> Iterator[None]:
        with file_lock(self.directory / f"{STREAM_FILE}.lock"), decisions_lock(self.file("claims")):
            yield

    def write(self, files: Mapping[Path, bytes | None], record: StreamRecord | None = None) -> None:
        """Write files together and record which kinds the stream holds now; the caller holds the lock."""
        if Stream.load(self.directory) != self:
            raise changed_meanwhile(self.label)
        record = record or self.record
        written = {kind for kind in KINDS if files.get(self.file(kind)) is not None}
        if (decisions := self.file("claims")) not in files and decisions.exists():
            # A learner can have copied them here by hand, as some messages advise.
            written.add("claims")
        holds = tuple(kind for kind in KINDS if kind in written or kind in record.holds)
        record = record.model_copy(update={"holds": holds})
        extra = {} if record == self.record else {self.directory / STREAM_FILE: record.to_json().encode()}
        write_files(self.directory, record.stream_id, record.name, {**files, **extra})

    def write_decisions(self, payload: bytes) -> None:
        """Replace the decision file; the first one also changes ``stream.json``. The caller holds the lock."""
        if "claims" in self.record.holds:
            atomic_replace(self.file("claims"), payload)
        else:
            self.write({self.file("claims"): payload})


def changed_meanwhile(what: str) -> StreamError:
    return StreamError("stream_changed", f"{what} changed meanwhile, so nothing was written; run the command again")


@contextmanager
def held_stream(find: Callable[[], Stream | None]) -> Iterator[Stream | None]:
    """Hold the locks of the stream of a run; read any of its state only inside this block."""
    try:
        stream = find()
    except StreamError as error:
        if error.code != "stream_incomplete" or error.path is None:
            raise
        # Another command may still be writing. Once its lock is free, a pending file means an interruption.
        with file_lock(error.path.with_name(f"{STREAM_FILE}.lock")):
            stream = find()
    if stream is None:
        yield None
        return
    with stream.locked():
        current = find()
        if current is None or current.directory != stream.directory:
            raise changed_meanwhile(stream.label)
        yield current


def _dead_link(path: Path) -> str:
    """What is wrong with a link that leads to no folder, for example because a disk is not mounted."""
    if not os.path.islink(path) or os.path.isdir(path):
        return ""
    return f"{path} is a link to {path.resolve()}, but no folder can be opened there."


def check_reachable(directory: Path) -> None:
    """Refuse a link that streams of the profile may lie behind."""
    if problem := _dead_link(directory):
        raise StreamError(
            "stream_corrupt",
            f"{problem} Bring that folder back or, if it has moved, let the link lead to its new place. Then repeat "
            "the command. To go on without it, move the link out of the folder and start a new stream. Decisions "
            "stored only there, also rejections, then no longer count.",
            directory,
        )


def streams_directories(profile_path: Path) -> tuple[Path, ...]:
    """The existing directory of the profile file; a linked profile also has that of the file it leads to."""
    directories = [Path(f"{path}{_SUFFIX}") for path in link_chain(profile_path)]
    for directory in directories:
        check_reachable(directory)
    return tuple(directory for directory in directories if directory.is_dir())


def new_streams_directory(profile_path: Path) -> Path:
    existing = streams_directories(profile_path)
    return existing[0] if existing else Path(f"{link_chain(profile_path)[-1]}{_SUFFIX}")


def stream_directories(directory: Path) -> tuple[Path, ...]:
    """The streams in a ``*.streams`` directory, readable or not; hidden ones are unfinished."""
    visible = (p for p in directory.iterdir() if not p.name.startswith("."))
    return tuple(sorted(p for p in visible if (p.name.startswith(ID_PREFIX) and _dead_link(p)) or p.is_dir()))


def own_stream_directories(profile_path: Path) -> tuple[Path, ...]:
    """The streams of the profile, readable or not."""
    return tuple(stream for d in streams_directories(profile_path) for stream in stream_directories(d))


def profile_of(streams: Path) -> Path:
    """The profile file of a ``*.streams`` directory, which may no longer exist."""
    return streams.parent / streams.name.removesuffix(_SUFFIX)


def _incomplete(directory: Path, name: str) -> StreamError:
    command = streams_command("recover", "--profile", profile_of(directory.parent), "--name", name)
    return StreamError(
        "stream_incomplete",
        f'A write into the stream "{name}" was interrupted, or is still running ({directory / PENDING_FILE}). Undo '
        f"it with {command} and repeat your command.",
        directory / PENDING_FILE,
    )


def pending_name(directory: Path) -> str:
    """The name of a stream with an interrupted write."""
    with suppress(OSError, ValueError):
        return Stream.load(directory).record.name
    with suppress(OSError, ValueError):
        return Pending.model_validate_json((directory / PENDING_FILE).read_bytes()).name
    return directory.name


def load_stream(directory: Path) -> Stream:
    check_reachable(directory)
    if os.path.lexists(directory / PENDING_FILE):
        raise _incomplete(directory, pending_name(directory))
    try:
        return Stream.load(directory)
    except (OSError, ValueError) as error:
        raise StreamError(
            "stream_corrupt",
            f"{directory / STREAM_FILE} cannot be read. Restore that file from a backup, or move the directory "
            f"{directory} out of the folder and start a new stream. Decisions stored only there, also rejections, "
            "then no longer count.",
            directory / STREAM_FILE,
        ) from error


def own_streams(profile_path: Path) -> tuple[Stream, ...]:
    """Every stream of the profile; refuses while one is damaged or half-written."""
    try:
        found = own_stream_directories(profile_path)
    except OSError as error:
        raise StreamError(
            "stream_corrupt",
            f"The streams of {profile_path} cannot be listed: {error}. Restore the access to that directory.",
        ) from error
    return tuple(load_stream(directory) for directory in found)


def _directories_in(folders: Iterable[Path]) -> tuple[Path, ...]:
    """Every ``*.streams`` directory in these folders, of any profile."""
    unique: dict[Path, Path] = {}
    for folder in folders:
        unique.setdefault(folder.resolve(), folder)
    return tuple(d for folder in unique.values() for d in sorted(folder.glob(f"*{_SUFFIX}")) if os.path.isdir(d))


def orphaned_directories(profile_path: Path, *sources: Path) -> tuple[Path, ...]:
    """The ``*.streams`` directories next to the profile or an input whose own profile file no longer exists.

    A profile that was moved alone leaves its directory behind, which can lie next to the input or, because
    ``setup`` saves a profile there by default, in a ``.latinitas`` folder next to the input.
    """
    own = {directory.resolve() for directory in streams_directories(profile_path)}
    folders = [path.parent for file in (profile_path, *sources) for path in link_chain(file)]
    folders += [path.parent / ".latinitas" for source in sources for path in link_chain(source)]
    found = _directories_in(folders)
    return tuple(d for d in found if not os.path.exists(profile_of(d)) and d.resolve() not in own)


def way_back(profile_path: Path, orphan: Path) -> str:
    """How a directory without a profile file and this profile come together again."""
    profile = link_chain(profile_path)[-1]
    expected = Path(f"{profile}{_SUFFIX}")
    # A relative link would lead nowhere from another folder.
    linked = orphan.is_symlink() or any(stream.is_symlink() for stream in orphan.glob("*"))
    if expected.exists():
        if linked:
            return f"Create a link in {expected}, which already exists, to each stream directory in {orphan.resolve()}"
        return (
            f"Move the stream directories in {orphan} into {expected}, which already exists, and delete {orphan} "
            "once no stream directory is left in it. If a stream directory with the same name is already there, one "
            "of the two is an old copy: keep the current one"
        )
    if orphan.parent.resolve() != profile.parent.resolve():
        move = f"Create the link {expected} to {orphan.resolve()}" if linked else f"Move {orphan} to {expected}"
        return f"{move}, or move the profile back to {profile_of(orphan)}"
    return f"Rename {orphan} to {expected}, or give the profile its earlier name {profile_of(orphan).name}"


def similar_streams(profile_path: Path, orphans: Collection[Path]) -> str:
    """What to do about directories that may hold this collection."""
    named = " and ".join(map(str, orphans))
    ways = ". Or, if the other one belongs to this profile: ".join(way_back(profile_path, d) for d in orphans)
    copies = "" if len(orphans) == 1 else "If one of them is an old copy, its decisions can be out of date. "
    return f"There are streams with the same identity settings in {named}, but no profile for them. {copies}{ways}."


@dataclass(frozen=True)
class SourceKey:
    """What ties an input to a stream: the committed scope of a CSV, or the exact file of a package."""

    scope: str
    sha256: str

    def belongs_to(self, record: StreamRecord) -> bool:
        if record.source_scope != self.scope:
            return False
        return self.scope != GLOBAL_SOURCE_SCOPE or self.sha256 in {source.sha256 for source in record.sources}


def check_orphans(
    profile_path: Path, source: Path, key: SourceKey, identity_config: str, *, has_stream: bool, separate: bool = False
) -> tuple[Path, ...]:
    """Refuse an input that streams of a missing profile may belong to.

    Returns the directories that only have the same identity settings, once ``separate`` allows them.
    ``has_stream`` says whether the profile already has a stream with these settings.
    """
    similar: dict[Path, None] = {}
    holding: dict[Path, str] = {}
    seen: set[Path] = set()
    for orphan in orphaned_directories(profile_path, source):
        for directory in _orphaned_streams(orphan):
            # A link and its target are not two copies.
            if directory.resolve() in seen:
                continue
            seen.add(directory.resolve())
            try:
                record = Stream.load(directory).record
            except (OSError, ValueError):
                link = f" {problem}" if (problem := _dead_link(directory)) else ""
                raise StreamError(
                    "stream_profile_missing",
                    f"The profile of {orphan} no longer exists, and {directory / STREAM_FILE} cannot be read, so it "
                    f"may contain this input.{link} Restore that file, or move the directory out of the folder. "
                    "Decisions stored only there, also rejections, then no longer count.",
                    orphan,
                ) from None
            if key.belongs_to(record):
                holding[orphan] = record.name
            if key.scope == GLOBAL_SOURCE_SCOPE and not has_stream and record.identity_config_sha256 == identity_config:
                similar[orphan] = None
    if len(holding) > 1:
        raise StreamError(
            "stream_profile_missing",
            f"This input belongs to streams in {' and '.join(map(str, holding))}, whose profiles no longer exist. If "
            "one of them is an old copy, its decisions can be out of date: keep the current one, move the others out "
            "of the folder, and repeat the command. If one of them belongs to another profile, move it next to that "
            "profile and give it the name of that profile with .streams at the end.",
            next(iter(holding)),
        )
    for orphan, name in holding.items():
        raise StreamError(
            "stream_profile_missing",
            f'This input belongs to the stream "{name}" in {orphan}, whose profile no longer exists. '
            f"{way_back(profile_path, orphan)}.",
            orphan,
        )
    if similar and not separate:
        new = ("--new", "NAME", "--separate-collection")
        command = streams_command("confirm", "--input", source, "--profile", profile_path, *new)
        raise StreamError(
            "stream_profile_missing",
            f"{similar_streams(profile_path, similar)} If this file is another collection, run {command}.",
            next(iter(similar)),
        )
    return tuple(similar)


def _is_stream(directory: Path) -> bool:
    """Whether this is a stream, also a damaged one, and not a folder that only lies in such a place."""
    # The names of the other files say too little: an unrelated folder can hold a checkpoint.json.
    names = (STREAM_FILE, PENDING_FILE, f"{STREAM_FILE}.lock")
    return directory.name.startswith(ID_PREFIX) or any(os.path.lexists(directory / name) for name in names)


def may_hold_streams(orphan: Path) -> bool:
    try:
        return bool(_orphaned_streams(orphan))
    except StreamError:
        return True


def _orphaned_streams(orphan: Path) -> tuple[Path, ...]:
    """The streams of a missing profile; other folders can lie in a directory that only has such a name."""
    try:
        return tuple(d for d in stream_directories(orphan) if _is_stream(d))
    except OSError as error:
        raise StreamError(
            "stream_profile_missing",
            f"The profile of {orphan} no longer exists, and that directory cannot be listed, so it may contain this "
            f"input: {error}. Restore the access to it, or move it out of the folder.",
            orphan,
        ) from error


def source_key(source: Path, scope: str | None) -> SourceKey | None:
    """None for a CSV whose scope is not confirmed."""
    return None if scope is None else SourceKey(scope, file_sha256(source) or "")


def find_stream(
    profile_path: Path,
    profile: DeckProfile,
    source: Path,
    scope: Callable[[], str | None],
    manifest: Path | None = None,
    checkpoints: Mapping[CheckpointKind, Path] | None = None,
) -> Stream | None:
    """The stream of this input, or None if the files next to the input count; steps 1 to 5 of the contract.

    ``checkpoints`` are the files that the run names with options; only the advice of a refusal needs them.
    """
    own = own_streams(profile_path)
    if not own and not orphaned_directories(profile_path, source):
        return None
    key = source_key(source, scope())
    if key is None:
        return None
    config = identity_config_sha256(profile)
    same = [stream for stream in own if stream.record.identity_config_sha256 == config]
    matches = [stream for stream in same if key.belongs_to(stream.record)]
    if len(matches) > 1:
        named = " and ".join(str(stream.directory) for stream in matches)
        raise StreamError(
            "source_stream_conflict",
            f"{source} belongs to two streams: {named}. Move the wrong directory out of the folder; decisions stored "
            "only there then no longer count.",
        )
    if matches:
        return replace(matches[0], manifest=manifest)
    check_orphans(profile_path, source, key, config, has_stream=bool(same))
    if own:
        kinds = [kind for kind in KINDS if kind != "nominal-checkpoint" or profile.nominal is not None]
        given = {kind: path for kind, path in (checkpoints or {}).items() if kind in kinds}
        raise _unconfirmed(profile_path, source, key, own, same, manifest, kinds, given)
    return None


def _unconfirmed(
    profile_path: Path,
    source: Path,
    key: SourceKey,
    own: Collection[Stream],
    same: Collection[Stream],
    manifest: Path | None,
    kinds: Collection[StateKind],
    named: Mapping[CheckpointKind, Path],
) -> StreamError:
    """The refusal of an input in no stream, with only the ways that ``streams confirm`` accepts for it.

    ``same`` are the streams that have the identity settings of the profile, ``kinds`` the state files that this
    profile uses, and ``named`` the checkpoints that count instead of those next to the input.
    """
    from .state_files import DECISIONS_PLACE, holds_decisions, misplaced_state, other_state

    def names(streams: Collection[Stream]) -> str:
        return ", ".join(f'"{stream.record.name}"' for stream in streams)

    def confirm(file: Path | str, *options: str) -> str:
        identity = manifest_option(file, manifest)
        return streams_command("confirm", "--input", file, "--profile", profile_path, *identity, *options)

    problem = f"{source} is not confirmed for any stream of this profile ({names(own)})"
    claims = sidecar_path(source)
    places: dict[CheckpointKind, Path] = {kind: adjacent_file(source, kind) for kind in KINDS if kind != "claims"}
    for checkpoint, place in places.items():
        # A file that cannot be opened is reported by the command that reads it.
        with suppress(OutputRefused):
            if (found := misplaced_state(place, checkpoint, claims)) is not None:
                what, name = found
                rename = f"Rename it to {name}"
                if (free := free_link(claims)) and holds_decisions(place):
                    rename = f"First {free}rename {place} to {claims}, {DECISIONS_PLACE}"
                again = f"{what}. {rename}, then repeat the command: it then says how to go on."
                return StreamError("source_stream_unconfirmed", f"{problem}. {again}")
    taken: dict[CheckpointKind, Path] = {}
    missing = ""
    for checkpoint, path in named.items():
        if not path.is_file():
            missing += f" There is no file {path}, so no command here takes it over."
            continue
        unfit = None
        try:
            if (other := other_state(path, checkpoint)) is not None:
                unfit = f"{path} {other}."
            else:
                writer = check_checkpoint(checkpoint, _read(path, "checkpoint_corrupt"), key.scope, path).source_stream
                owner = containing_stream(path) or containing_stream(path.resolve())
                if any(stream.record.stream_id == writer or stream.directory.resolve() == owner for stream in own):
                    # It fits a later export of that stream, but no new stream.
                    continue
                if writer is not None or owner is not None:
                    unfit = f"The file {path} belongs to another stream."
        except OutputRefused:
            unfit = f"The file {path} cannot be opened."
        except StreamError as error:
            unfit = error.message
        if unfit is not None:
            again = f"{unfit} Name another file with --{checkpoint}, or leave out the option."
            return StreamError("source_stream_unconfirmed", f"{problem}. {again}")
        taken[checkpoint] = path
    options = [part for kind, path in taken.items() for part in (f"--{kind}", str(path))]
    start = confirm(source, "--new", "NAME", *options, "--adopt-state")
    others = "Decisions of other exports then do not count for it, also no rejection."
    fitting = [stream for stream in same if stream.record.source_scope == key.scope]
    changed = [stream for stream in own if stream.record.source_scope == key.scope]
    if changed and not fitting:
        # Files next to the input still need a choice of their own.
        chosen = [part for kind in taken for part in ("--adopt-state", kind)]
        ways = (
            f". The note type or the source identity of the profile changed since the start of {names(changed)}. Undo "
            "that change to go on there. To keep the change, start a new stream: "
            f"{confirm(source, '--new', 'NAME', *options, *chosen)}. {others} If the command stops at a file next "
            "to the input, follow its message."
        )
    elif key.scope == GLOBAL_SOURCE_SCOPE:
        later = confirm(source, "--continue", "NAME")
        ways = "."
        if fitting:
            either = " or ".join(f'"{stream.record.name}"' for stream in fitting)
            ways = f". If it is a later export of {either}, run {later}."
        separate = (
            f"Only if it is another collection, run {start} instead."
            if options
            else "Use --new NAME for this file only if it is another collection."
        )
        ways += (
            " If it continues an export EARLIER that is in no stream, first confirm that one, with its files still "
            f"next to it: {confirm('EARLIER', '--new', 'NAME', '--adopt-state')}, then run "
            f"{'the first command' if fitting else later} with that NAME. This also keeps its decisions. "
            f"{separate} {others}"
        )
    else:
        # A CSV belongs to a stream by its scope alone, so no stream can take one with another scope.
        identity = manifest or Path(f"{source}.latinitas.json")
        # A checkpoint of this scope would be in the way of the one that the stream holds.
        aside = [str(place) for place in places.values() if os.path.lexists(place)]
        if manifest_option(source, manifest):
            # Another deck can use this file, so it stays where it is.
            right_one = "name the identity file of the confirmed CSV with --manifest"
        else:
            aside.insert(0, str(identity))
            right_one = f"copy the identity file of the confirmed CSV to {identity}"
        renamed = f"rename {and_list(aside)} to {FREE_NAME if len(aside) == 1 else FREE_NAMES}, then " if aside else ""
        ways = (
            f", and its identity file {identity} belongs to none of them. If it is a later export of one of them, "
            f"{renamed}{right_one}. "
        )
        copies = [
            f"{adjacent_file(Path('EARLIER'), kind)} to {adjacent_file(source, kind)}"
            for kind in kinds
            if kind not in taken and not os.path.lexists(adjacent_file(source, kind))
        ]
        if copies:
            # Copies also serve if only the state files of EARLIER are left, and one command then takes them all.
            ways += (
                "If it continues an export EARLIER that is in no stream and uses the same identity file, copy "
                f"{and_list(copies)}, as far as they exist. Then, or if it is another collection,"
            )
        else:
            ways += "Otherwise"
        ways += f" start a stream with this file: {start}. {others}"
        if copies and sidecar_path(source).exists():
            ways += f" {decision_steps(source)[1]}"
    return StreamError("source_stream_unconfirmed", f"{problem}{ways}{missing}")


# Which files count -----------------------------------------------------------------------------------


def read_adjacent(kind: StateKind, path: Path) -> bytes | None:
    """The content of a state file next to the input, or None if there is none."""
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as error:
        raise StreamError(
            "review_state_corrupt" if kind == "claims" else "checkpoint_corrupt",
            f"{path} next to the input cannot be read: {error}. Make it readable or restore it from a backup, then "
            "repeat the command.",
            path,
        ) from error


def _reject_unlisted(stream: Stream, source: Path, kind: StateKind, code: str) -> None:
    """Step 8: a file next to the input must not be passed over in silence."""
    adjacent = adjacent_file(source, kind)
    content = read_adjacent(kind, adjacent)
    if content is None or stream.choice(kind, content_sha256(content)) is not None:
        return
    raise StreamError(
        code,
        f'{adjacent} lies next to the input, but the stream "{stream.record.name}" expects its file at '
        f"{stream.file(kind)}, and you have not chosen between them. Run {stream.confirm_command(source)} with "
        f"--adopt-state, --replace-state or --ignore-adjacent-state {kind}.",
        stream.file(kind),
    )


def check_checkpoint(kind: StateKind, payload: bytes, scope: str, path: Path) -> PriorExportCheckpoint:
    """Read a whole checkpoint that must fit this scope and layout."""
    try:
        checkpoint = PriorExportCheckpoint.from_json(payload.decode("utf-8"))
    except (UnicodeDecodeError, CheckpointError) as error:
        raise StreamError("checkpoint_corrupt", f"{path} cannot be read: {error}.", path) from error
    problem = checkpoint.incompatibility(source_scope=scope, layout=LAYOUTS[kind])
    if problem is not None:
        raise StreamError("checkpoint_incompatible", f"{path} does not fit this export: {problem}.", path)
    return checkpoint


def _read(path: Path, code: str) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise StreamError(code, f"{path} cannot be read: {error}.", path) from error


def checkpoint_file(
    kind: CheckpointKind,
    source: Path,
    option: Path | None,
    stream: Stream | None,
    scope: str,
    profile: Path | None,
) -> Path:
    """The checkpoint that counts, which may not exist yet; steps 5 to 13 of the contract."""
    if stream is None:
        if option is None:
            return adjacent_file(source, kind)
        if scope == GLOBAL_SOURCE_SCOPE:
            problem = f"--{kind} needs a source stream for a package. Find your case:"
            ways = take_over_package(source, profile or "PROFILE", kind, option)
            raise StreamError(
                "source_stream_unconfirmed", one_way_per_line(problem, *ways, damaged_other(kind)), option
            )
        if os.path.lexists(option):
            _check_scope(kind, option, scope)
        return option
    _reject_unlisted(stream, source, kind, "checkpoint_conflict")
    if option is not None:
        _check_stream_name(kind, source, option, stream)
        try:
            check_checkpoint(kind, _read(option, "checkpoint_corrupt"), scope, option)
        except StreamError as error:
            hint = f"Leave out --{kind} to use the stream's own file {stream.file(kind)}."
            raise StreamError(error.code, f"{error.message} {hint}", option) from error
        return option
    if (stored := stored_problem(stream, kind)) is not None:
        raise stored
    return stream.file(kind)


def _damage(stream: Stream, kind: StateKind) -> StreamError | None:
    """Steps 10 and 12: the stream's file must be readable, fit, and not be lost."""
    path = stream.file(kind)
    if stream.lacks(kind):
        if kind not in stream.record.holds:
            return None
        link, back = "", "Restore it from a backup."
        if path.is_symlink():
            link, back = f", a link to {path.resolve()}", "Put that file back, for example from a backup."
        return StreamError(
            "review_state_lost" if kind == "claims" else "checkpoint_lost",
            f'The stream "{stream.record.name}" had a file at {path}{link}, which is gone. {back}',
            path,
        )
    try:
        if kind == "claims":
            check_decisions(path)
        else:
            check_checkpoint(kind, _read(path, "checkpoint_corrupt"), stream.record.source_scope, path)
    except StreamError as error:
        return error
    return None


def stored_problem(stream: Stream, kind: StateKind, source: Path | None = None) -> StreamError | None:
    """Why the stream's file cannot be used, and the ways on.

    Decisions at the place of the nominal checkpoint come first, because the commands would set them aside. With a
    ``source``, the place next to it counts too.
    """
    from .state_files import holds_decisions

    problem = _damage(stream, kind)
    if problem is None:
        return None
    first, claims = "", stream.file("claims")
    places = (stream.file("nominal-checkpoint"), source and adjacent_file(source, "nominal-checkpoint"))
    if stream.lacks("claims") and (place := next((p for p in places if p and holds_decisions(p)), None)):
        first = (
            f"The file {place} {RECORDED_DECISIONS}. If they are those of this stream, {free_link(claims)}copy "
            f"{place if claims.is_symlink() else 'it'} to {claims}, then repeat the command. Otherwise: "
        )
    # Another damaged file would stop a command that names only this one.
    named = [k for k in KINDS if k == kind or (not stream.lacks(k) and _damage(stream, k) is not None)]
    combined = " The two options can be combined, each with its own files." if len(named) > 1 else ""
    return StreamError(
        problem.code,
        f"{first}{problem.message} To copy good files, run {stream.confirm_command('FILE', '--replace-state', *named)}."
        " FILE is the export that they lie next to, usually the adopted original. To continue without them, run "
        f"{stream.confirm_command('FILE', '--without-state', *named)}. FILE is then any export of this stream."
        f"{combined}",
        problem.path,
    )


def check_decisions(path: Path) -> None:
    try:
        parse_sidecar(path.read_bytes())
    except (OSError, ValueError) as error:
        raise StreamError("review_state_corrupt", f"{path} cannot be read as a decision file.", path) from error


def _check_scope(kind: str, option: Path, scope: str) -> None:
    try:
        found = PriorExportCheckpoint.load(option).source_scope
    except (OSError, CheckpointError) as error:
        problem = f"cannot be read, so its scope is unknown ({error})"
    else:
        if found == scope:
            return
        problem = "belongs to another source scope"
    raise StreamError(
        "checkpoint_scope_mismatch",
        f"The file {option} {problem}. Name the checkpoint of this source, or leave out --{kind}.",
        option,
    )


def _check_stream_name(kind: StateKind, source: Path, option: Path, stream: Stream) -> None:
    """Step 9: a named file counts only if it names this stream."""
    leave_out = f"Leave out --{kind} to use the stream's own file {stream.file(kind)}."
    try:
        found = PriorExportCheckpoint.load(option).source_stream
    except (OSError, CheckpointError):
        problem = "cannot be read as a checkpoint"
    else:
        if found == stream.record.stream_id:
            return
        problem = "names no stream" if found is None else f"belongs to another stream ({found})"
        if found is None and option.resolve() == stream.file(kind).resolve():
            leave_out += f" --{kind} accepts that file after an export into the stream has written it."
        # An adopted file has nothing to add, and a file in another stream cannot be taken over.
        listed = stream.choice(kind, file_sha256(option) or "")
        if found is None and listed in (None, "ignored") and containing_stream(option) is None:
            command = stream.confirm_command(source, f"--{kind}", str(option), "--replace-state", kind)
            steps, after = decision_steps(source, stream)
            leave_out += (
                " You can also take over this file of an earlier export EARLIER instead: "
                f"{', then '.join((*steps, f'run {command}'))}. {after}"
            )
    raise StreamError("checkpoint_stream_mismatch", f"The file {option} {problem}. {leave_out}", option)


def decision_file(source: Path, stream: Stream | None) -> Path:
    """The decisions that count for this input, checked separately from the checkpoints."""
    if stream is None:
        return sidecar_path(source)
    _reject_unlisted(stream, source, "claims", "review_state_conflict")
    if (problem := stored_problem(stream, "claims", source)) is not None:
        raise problem
    return stream.file("claims")


def uncounted_decisions(stream: Stream, source: Path, used: Mapping[CheckpointKind, Path]) -> str | None:
    """What to say about decisions next to the input that the stream knows but does not have, if they reject a card.

    ``used`` are the checkpoints that an export reads and writes; one without the decisions records rejected cards.
    """
    place = adjacent_file(source, "claims")
    archived: list[StoredDecision] = []
    with suppress(ValueError):
        if not isinstance(kept := load_sidecar(stream.file("claims")), Sidecar):
            # The learner chose that these never count again.
            archived = [each.entry for each in kept.archived]
    try:
        rejections = [entry for entry in load_sidecar(place).decisions if entry.decision.status == "withheld"]
    except ValueError:
        return None
    rejected = sum(entry not in archived for entry in rejections)
    if not rejected:
        return None
    own = [stream.file(kind) for kind in used]
    # An empty file in the stream differs from this one, and adopting never replaces a file.
    option = "--replace-state" if stream.file("claims").exists() else "--adopt-state"
    named = ", or the file that you named with an option," if [*used.values()] == own else ""
    return (
        f"The decisions in {place} do not count, because the stream has none: {rejected} rejection(s). To bring them "
        f"back, run {stream.confirm_command(source, option, 'claims')}. Do not import a CSV file that "
        "`generate` writes without them. If it wrote one, its checkpoints can list cards that you rejected, so then "
        "also bring back those of your last export with these decisions. Either put "
        f"{and_list([str(path) for path in used.values()])}{named} back from a backup. Or, if that export was FILE and "
        f"still has them next to it, run {stream.confirm_command('FILE', '--replace-state', *used)}; leave out a kind "
        "that FILE does not have, and rename that file of the stream as below. Or rename "
        f"{and_list([path.name for path in own])} in {stream.directory}, as far as they exist, to {FREE_NAMES}; the "
        "next run says how to go on. After the last two ways, export without --checkpoint and --nominal-checkpoint. If "
        "these decisions should not count for this file, choose --ignore-adjacent-state claims instead."
    )


def stream_files(profile_path: Path) -> Collection[Path]:
    """Every file of every stream next to the profile, also those that do not exist yet or of other profiles."""
    files: dict[Path, None] = {}
    for directory in _directories_in(path.parent for path in link_chain(profile_path)):
        # The own directory was read before. One of another profile that cannot be read must not stop this run.
        with suppress(PermissionError):
            for stream in filter(_is_stream, stream_directories(directory)):
                files[directory / STREAMS_LOCK] = None
                files |= dict.fromkeys(path for path in stream.rglob("*") if not path.is_dir())
                names = (STREAM_FILE, PENDING_FILE, *(f"{kind}.json" for kind in KINDS))
                files |= dict.fromkeys(stream / f"{name}{end}" for name in names for end in ("", ".lock"))
    return tuple(files)


__all__ = [
    "KINDS",
    "FREE_NAME",
    "RECORDED_DECISIONS",
    "LINE_BREAK",
    "ConfirmedSource",
    "MigratedFile",
    "Pending",
    "SourceKey",
    "StateKind",
    "Stream",
    "StreamError",
    "StreamRecord",
    "adjacent_file",
    "damaged_other",
    "free_link",
    "decision_steps",
    "in_one_line",
    "one_way_per_line",
    "read_adjacent",
    "take_over_package",
    "check_orphans",
    "check_reachable",
    "checkpoint_file",
    "decision_file",
    "find_stream",
    "held_stream",
    "identity_config_sha256",
    "link_chain",
    "orphaned_directories",
    "own_streams",
    "recover",
    "stream_files",
    "stored_problem",
    "uncounted_decisions",
]
