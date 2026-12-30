"""Confirm which exports belong to one source stream, and which state files it takes over.

Everything is planned and checked first, shown to the learner, planned again under the locks and only
then written. Files next to an input are read and never changed, and two files are never merged.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Collection, Mapping
from contextlib import nullcontext, suppress
from dataclasses import dataclass, field, replace
from pathlib import Path

from .checkpoint import GLOBAL_SOURCE_SCOPE, PriorExportCheckpoint
from .claim_sidecar import StoredDecision, parse_sidecar, unreadable_decisions
from .identity import resolve_source_identities
from .preview_export import committed_scope, prepare_principal_part_export, reject_input_as_manifest
from .profile import DeckProfile, load_profile
from .review_adapters import principal_assessments, principal_review
from .source_streams import (
    FREE_NAME,
    KINDS,
    PENDING_FILE,
    STREAM_FILE,
    STREAMS_LOCK,
    CheckpointKind,
    ConfirmedSource,
    Disposition,
    MigratedFile,
    SourceKey,
    StateKind,
    Stream,
    StreamError,
    StreamRecord,
    adjacent_file,
    changed_meanwhile,
    check_checkpoint,
    check_decisions,
    check_orphans,
    check_reachable,
    containing_stream,
    content_sha256,
    file_lock,
    file_sha256,
    flush_directory,
    free_link,
    identity_config_sha256,
    load_stream,
    manifest_option,
    new_streams_directory,
    orphaned_directories,
    own_stream_directories,
    own_streams,
    pending_name,
    read_adjacent,
    recover,
    source_key,
    stage,
    stored_problem,
    streams_command,
    uncounted_decisions,
)
from .sources import read_source_records
from .state_files import DECISIONS_PLACE, holds_decisions, other_state

_UNFINISHED = ".new-"


@dataclass(frozen=True)
class Choices:
    """What to do with state files next to the input: one choice for the unlisted ones, or one per file."""

    general: Disposition | None = None
    named: Mapping[StateKind, Disposition] = field(default_factory=dict)
    without: frozenset[StateKind] = frozenset()


@dataclass(frozen=True)
class Request:
    source: Path
    profile_path: Path
    name: str
    new: bool
    confirmed_by: str
    # Fixed once, so that the plan under the locks can equal the one that the learner saw.
    stream_id: str
    now: str
    choices: Choices = Choices()
    manifest_path: Path | None = None
    checkpoints: Mapping[StateKind, Path] = field(default_factory=dict)


@dataclass(frozen=True)
class Plan:
    directory: Path
    stream: Stream | None
    record: StreamRecord
    files: Mapping[Path, bytes | None]
    effects: Mapping[StateKind, str]
    notices: tuple[str, ...]
    # Directories of a missing profile that may hold this collection; the learner must say that they do not.
    similar: tuple[Path, ...]

    @property
    def changes_anything(self) -> bool:
        return self.stream is None or bool(self.files) or self.record != self.stream.record


def decide_choices(
    adjacent: Mapping[StateKind, str],
    stored: Mapping[StateKind, str],
    listed: Collection[tuple[StateKind, str]],
    choices: Choices,
) -> dict[StateKind, str]:
    """What happens to each file next to the input, given the hashes of both sides."""
    absent = [kind for kind in choices.named if kind not in adjacent]
    if absent:
        raise StreamError("state_file_missing", f"There is no {absent[0]} file next to the input to choose about")
    effects: dict[StateKind, str] = {}
    for kind, sha256 in adjacent.items():
        known = (kind, sha256) in listed
        choice = choices.named.get(kind) or (None if known else choices.general)
        if choice is None and not known:
            raise StreamError(
                "state_choice_required",
                f"The {kind} file next to the input needs a choice: --adopt-state copies it into the stream, "
                "--replace-state also replaces a different file there, and --ignore-adjacent-state leaves it out. "
                f"Add {kind} to the option to choose for this file only",
            )
        if choice == "adopted" and stored.get(kind) not in (None, sha256):
            raise StreamError(
                "stream_state_differs",
                f"The stream already has a different {kind} file, so nothing was copied. Choose --replace-state {kind} "
                f"or --ignore-adjacent-state {kind}",
            )
        effects[kind] = choice or "unchanged"
    return effects


def _unknown(name: str, known: Collection[tuple[str, Path]]) -> StreamError:
    """No stream or several have this name; two directories that were put together can hold equal names."""
    listed = ", ".join(f'"{known_name}" ({directory.name})' for known_name, directory in known) or "none"
    several = sum(known_name == name for known_name, _ in known) > 1
    problem = f'Several streams are named "{name}"; use the ID instead' if several else f'No stream "{name}"'
    return StreamError("source_stream_unknown", f"{problem}. This profile has: {listed}")


def _target(request: Request, own: tuple[Stream, ...], key: SourceKey, config: str) -> Stream | None:
    """The stream to extend, or None for a new one; refuses an input that belongs to another stream."""
    named = [stream for stream in own if request.name in (stream.record.name, stream.record.stream_id)]
    if request.new and named:
        raise StreamError(
            "source_stream_conflict", f'This profile already has a stream "{request.name}"; choose another name'
        )
    same = [stream for stream in own if stream.record.identity_config_sha256 == config]
    if not request.new and not named and not any(key.belongs_to(stream.record) for stream in same):
        # The stream can lie in a directory that a moved or renamed profile left behind.
        check_orphans(request.profile_path, request.source, key, config, has_stream=bool(same))
    if not request.new and len(named) != 1:
        raise _unknown(request.name, [(stream.record.name, stream.directory) for stream in own])
    target = None if request.new else named[0]
    for stream in own:
        if stream != target and stream.record.identity_config_sha256 == config and key.belongs_to(stream.record):
            raise StreamError(
                "source_stream_conflict",
                f'{request.source} already belongs to the stream "{stream.record.name}" ({stream.directory})',
            )
    if target is not None and target.record.identity_config_sha256 != config:
        raise StreamError(
            "source_stream_conflict",
            f'The note type or the source identity of the profile changed since the stream "{request.name}" was '
            "started. Start a new stream with --new NAME; nothing is copied from the old one",
        )
    if target is not None and target.record.source_scope != key.scope:
        raise StreamError(
            "source_stream_conflict",
            f'The stream "{request.name}" belongs to another source scope. Start a new stream with --new NAME',
        )
    return target


def _validated(kind: StateKind, path: Path, payload: bytes, scope: str, stream_id: str) -> None:
    if kind == "claims":
        try:
            parse_sidecar(payload)
        except ValueError as error:
            raise StreamError("review_state_corrupt", str(unreadable_decisions(path, error)), path) from error
        return
    named = check_checkpoint(kind, payload, scope, path).source_stream
    if named not in (None, stream_id):
        raise StreamError("checkpoint_stream_mismatch", f"{path} belongs to another stream ({named}).", path)


def _misplaced_decisions(
    request: Request, kind: CheckpointKind, path: Path, target: Stream | None, effects: Mapping[StateKind, str]
) -> StreamError:
    """Decisions where a checkpoint was expected; a file named by an option can belong to another deck.

    They must not replace decisions that count: those that the stream has, or those that this command copies.
    """
    place, own = adjacent_file(request.source, "claims"), None if target is None else target.file("claims")
    by_option = kind in request.checkpoints
    counting, holder = None, "If it holds"
    copies = effects.get("claims", "ignored") not in ("ignored", "unchanged")
    if copies:
        with suppress(StreamError):
            check_decisions(place)
            counting = place
    if counting is None and target is not None and own is not None and own.exists():
        if (problem := stored_problem(target, "claims")) is not None:
            return problem
        counting = own
    leave_out = f"leave out --{kind} or name another file with it"
    if counting is not None:
        unused = leave_out if by_option else f"choose --ignore-adjacent-state {kind} to leave this file unused"
        way = f"The decisions in {counting} count, so {unused}, then repeat the command."
    elif own is not None and place.exists() and not copies:
        # The learner chose that the file at the usual place does not count.
        way = f"If they are those of this stream, {free_link(own)}copy {path} to {own}, then repeat the command."
    else:
        first, step = free_link(place), "copy" if by_option else "rename"
        again = ""
        if place.exists():
            first = f"rename {place} to {FREE_NAME}, then "
            if copies:
                holder = f"{place} cannot be read as a decision file. If {path} holds"
            else:
                again = " without --ignore-adjacent-state claims"
        if target is not None or kind in request.choices.named:
            # An option for all files passes over decisions that the stream already knows.
            again = ", but choose --adopt-state for claims"
            if not (by_option and adjacent_file(request.source, kind).exists()):
                again += f" and nothing for {kind}"
        way = (
            f"{holder} those of this deck, {first}{step} {path} to {place}, {DECISIONS_PLACE}, then repeat the "
            f"command{again}.{f' In any case {leave_out}.' if by_option else ''}"
        )
    return StreamError("checkpoint_corrupt", f"The file {path} {other_state(path, kind)}. {way}", path)


def _lost_rejections(gone: bytes, kept: bytes) -> str:
    """How many rejections only the first decision file has."""

    def rejections(payload: bytes) -> list[StoredDecision]:
        return [entry for entry in parse_sidecar(payload).decisions if entry.decision.status == "withheld"]

    try:
        lost = rejections(gone)
    except ValueError:
        return "rejections, which cannot be counted because that file is damaged"
    with suppress(ValueError):
        remaining = rejections(kept)
        lost = [entry for entry in lost if entry not in remaining]
    return f"{len(lost)} rejection(s)"


def _notice(
    kind: StateKind, effect: str, path: Path, payload: bytes, old: bytes | None, *, had_file: bool
) -> str | None:
    """What the learner gives up with this choice; ``had_file`` says that the stream once had this kind of file."""
    if effect == "ignored":
        if kind != "claims":
            return f"The export evidence in {path} is not used."
        lost = _lost_rejections(payload, old or b"")
        return f"The decisions in {path} do not count, also these that the stream does not have: {lost}."
    if old == payload or not (had_file or old is not None):
        return None
    if kind != "claims":
        return f"Exports made after {path} was written may be missing from it."
    if old is None:
        return f"Decisions made after {path} was written are missing from it, also rejections."
    return f"The earlier decisions of the stream no longer count, also {_lost_rejections(old, payload)}."


def make_plan(request: Request) -> Plan:
    """Check everything and say what would be written; reads only."""
    profile = load_profile(request.profile_path)
    own = own_streams(request.profile_path)
    reject_input_as_manifest(request.manifest_path, request.source, request.profile_path)
    key = source_key(request.source, committed_scope(request.source, request.manifest_path))
    if key is None:
        raise StreamError(
            "source_scope_unconfirmed",
            f"{request.source} has no confirmed source scope in the identity file "
            f"{request.manifest_path or f'{request.source}.latinitas.json'}. If you run generate with --manifest, add "
            "the same option here. If you exported this CSV before, restore that file. Only for a first export, run "
            "generate with --approve-scope first",
        )
    config = identity_config_sha256(profile)
    target = _target(request, own, key, config)
    if target is not None:
        target = replace(target, manifest=request.manifest_path)
    similar: tuple[Path, ...] = ()
    if target is None or not key.belongs_to(target.record):
        same = any(stream.record.identity_config_sha256 == config for stream in own)
        similar = check_orphans(request.profile_path, request.source, key, config, has_stream=same, separate=True)
    stream_id = request.stream_id if target is None else target.record.stream_id
    root = new_streams_directory(request.profile_path)
    directory = root / stream_id if target is None else target.directory

    paths = {kind: request.checkpoints.get(kind, adjacent_file(request.source, kind)) for kind in KINDS}
    for kind in request.checkpoints:
        if not paths[kind].is_file():
            raise StreamError("state_file_missing", f"{paths[kind]} does not exist")
        # A link in this stream can lead into another one.
        owners = (containing_stream(paths[kind]), containing_stream(paths[kind].resolve()))
        if owner := next((found for found in owners if found not in (None, directory.resolve())), None):
            raise StreamError("checkpoint_stream_mismatch", f"{paths[kind]} belongs to another stream ({owner.name}).")
    adjacent = {kind: found for kind, path in paths.items() if (found := read_adjacent(kind, path)) is not None}
    stored = {k: p.read_bytes() for k in KINDS if target is not None and (p := target.file(k)).exists()}
    choices = request.choices
    hashes = {kind: content_sha256(payload) for kind, payload in adjacent.items()}
    effects = decide_choices(
        hashes,
        {kind: content_sha256(payload) for kind, payload in stored.items()},
        [] if target is None else [(entry.kind, entry.sha256) for entry in target.record.migrated_from],
        choices,
    )
    files: dict[Path, bytes | None] = {}
    notices: list[str] = []
    others = [stream.record.name for stream in own if stream.record.identity_config_sha256 != config]
    if target is None and others:
        notices.append(
            f"The streams {', '.join(others)} use other identity settings. Nothing is copied from them, and files "
            "next to the input may be older than the state in them."
        )
    migrated = list(() if target is None else target.record.migrated_from)
    copied: set[StateKind] = set()
    has_decisions = target is not None and "claims" not in choices.without and target.has_decisions()
    for kind, effect in effects.items():
        path, payload = paths[kind], adjacent[kind]
        entry = MigratedFile.model_validate(
            {
                "name": path.name,
                "sha256": hashes[kind],
                "kind": kind,
                "disposition": "ignored" if effect == "unchanged" else effect,
            }
        )
        earlier = [e for e in migrated if (e.kind, e.sha256) == (entry.kind, entry.sha256)]
        # An export says that these decisions do not count, unless the learner gave them up for this input too.
        given_up = target is not None and target.gave_up(entry.sha256, entry.name)
        unnamed = kind == "claims" and not has_decisions and not given_up
        if effect == "unchanged":
            if kind == "claims" and target is not None and not has_decisions:
                notices += _passed_over(target, request, nominal=profile.nominal is not None)
            if kind in choices.without and unnamed:
                migrated.append(entry)
            continue
        # A learner who ignores decisions at the place of a checkpoint must hear what stops counting.
        said: StateKind = "claims" if effect == "ignored" and holds_decisions(path) else kind
        if effect != "ignored":
            if kind != "claims" and holds_decisions(path):
                raise _misplaced_decisions(request, kind, path, target, effects)
            _validated(kind, path, payload, key.scope, stream_id)
            copied.add(kind)
            if stored.get(kind) != payload:
                files[directory / f"{kind}.json"] = payload
                files |= _kept(directory, kind, stored.get(kind))
        had_file = target is not None and kind in target.record.holds
        old = stored.get(said)
        if said != kind and effects.get("claims", "ignored") not in ("ignored", "unchanged"):
            # This command copies other decisions, and those count then.
            old = adjacent["claims"]
        if text := _notice(said, effect, path, payload, old, had_file=had_file):
            notices.append(text)
        if not earlier or earlier[-1].disposition != entry.disposition or (effect == "ignored" and unnamed):
            migrated.append(entry)
    undecided: list[StateKind] = []
    for kind in request.checkpoints:
        beside = adjacent_file(request.source, kind)
        content = read_adjacent(kind, beside)
        if content is not None and not any((e.kind, e.sha256) == (kind, content_sha256(content)) for e in migrated):
            notices.append(f"{beside} also exists; the next export stops until you choose about it too.")
            undecided.append(kind)
    if any(kind in copied for kind in request.checkpoints) and "claims" not in (*adjacent, *stored):
        notices.append(_no_decisions(request, undecided))
    files |= _left_out(target, choices, copied, stored, notices)
    set_aside = directory / "nominal-checkpoint.json"
    if set_aside in files and "claims" not in (*stored, *copied) and holds_decisions(set_aside):
        old = stored["nominal-checkpoint"]
        notices += filter(None, [_notice("claims", "ignored", set_aside, old, None, had_file=False)])
    _check_kept(target, copied | choices.without)

    record = (
        target.record
        if target
        else StreamRecord(
            stream_id=stream_id,
            name=request.name,
            source_scope=key.scope,
            identity_config_sha256=config,
            confirmed_by=request.confirmed_by,
        )
    )
    sources = record.sources
    if key.scope == GLOBAL_SOURCE_SCOPE and not key.belongs_to(record):
        added = ConfirmedSource(sha256=key.sha256, name=request.source.name, confirmed_at=request.now)
        sources = (*sources, added)
    holds = tuple(k for k in KINDS if k in copied or (k in record.holds and k not in choices.without))
    record = record.model_copy(update={"sources": sources, "migrated_from": tuple(migrated), "holds": holds})
    return Plan(directory, target, record, files, effects, tuple(notices), similar)


def _passed_over(target: Stream, request: Request, *, nominal: bool) -> list[str]:
    """What a command says that leaves decisions next to the input alone while the stream has none."""
    kinds: tuple[CheckpointKind, ...] = ("checkpoint", "nominal-checkpoint") if nominal else ("checkpoint",)
    text = uncounted_decisions(target, request.source, {kind: target.file(kind) for kind in kinds})
    if text is None:
        return []
    # A lost file can have newer decisions than this one, so its own advice comes first.
    lost = None if "claims" in request.choices.without else stored_problem(target, "claims")
    return [text if lost is None else str(lost)]


def _no_decisions(request: Request, undecided: Collection[StateKind]) -> str:
    """A named checkpoint brings no decisions along, because only the place next to the input is read for them."""
    place = adjacent_file(request.source, "claims")
    command = streams_command(
        "confirm", "--input", request.source, "--profile", request.profile_path, "--continue", request.name,
        *manifest_option(request.source, request.manifest_path), "--adopt-state", "claims",
    )  # fmt: skip
    return (
        f"No decisions are taken over, also no rejection, because there is no file {place}. If the export of the named "
        f"checkpoint had decisions, copy its decision file there after this command, then run {command}."
        + "".join(
            f" Add a choice about {adjacent_file(request.source, kind)} to it, such as "
            f"`--ignore-adjacent-state {kind}` to leave that file unused."
            for kind in undecided
        )
    )


def _kept(directory: Path, kind: StateKind, old: bytes | None) -> dict[Path, bytes]:
    """A replaced or removed file stays in the stream directory under its hash."""
    if old is None:
        return {}
    return {directory / f"{kind}.json.{content_sha256(old)}.json": old}


def _left_out(
    target: Stream | None,
    choices: Choices,
    copied: Collection[StateKind],
    stored: Mapping[StateKind, bytes],
    notices: list[str],
) -> dict[Path, bytes | None]:
    """The files that the learner continues without, which must be damaged, unfitting or lost."""
    files: dict[Path, bytes | None] = {}
    for kind in sorted(choices.without):
        if target is None:
            raise ValueError("--without-state needs --continue: a new stream has no file yet")
        if kind in copied:
            raise ValueError(f"--without-state {kind} cannot be combined with copying that file")
        if stored_problem(target, kind) is None:
            state = "is readable and fits" if kind in stored else "never existed"
            raise ValueError(f"The {kind} file of the stream {state}, so --without-state {kind} is refused")
        if kind == "claims":
            notices.append("Earlier decisions of the stream, also its rejections no longer count.")
        else:
            notices.append(f"The next export needs a fresh-import approval, because the stream has no {kind} file.")
        if os.path.lexists(target.file(kind)):
            files |= {target.file(kind): None, **_kept(target.directory, kind, stored.get(kind))}
    return files


def _check_kept(target: Stream | None, handled: Collection[StateKind]) -> None:
    """Files that stay in the stream must be usable too; a lost one stops the next export instead."""
    for kind in KINDS:
        if target is None or kind in handled or target.lacks(kind):
            continue
        problem = stored_problem(target, kind)
        if problem is not None:
            raise problem


def apply_plan(request: Request, plan: Plan) -> None:
    """Write the plan if it still holds under the locks."""
    root = plan.directory.parent
    root.mkdir(exist_ok=True)
    with file_lock(root / STREAMS_LOCK), nullcontext() if plan.stream is None else plan.stream.locked():
        if make_plan(request) != plan:
            raise changed_meanwhile(f"{request.source}, a state file or a stream of {request.profile_path}")
        if plan.stream is not None:
            plan.stream.write(plan.files, plan.record)
            return
        for unfinished in root.glob(f"{_UNFINISHED}*"):
            shutil.rmtree(unfinished, ignore_errors=True)
        temporary = Path(tempfile.mkdtemp(prefix=_UNFINISHED, dir=root))
        try:
            contents = {path.name: payload for path, payload in plan.files.items()}
            for name, payload in {**contents, STREAM_FILE: plan.record.to_json().encode()}.items():
                os.replace(stage(temporary / name, payload or b""), temporary / name)
            flush_directory(temporary)
            os.rename(temporary, plan.directory)
            flush_directory(root)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise


# What the learner sees -------------------------------------------------------------------------------


def compare_notes(request: Request, plan: Plan) -> str:
    """How the input differs from an earlier export: information for the learner, never proof.

    Fails if the input itself cannot be read, because then there is nothing to confirm.
    """
    profile = load_profile(request.profile_path)
    read_source_records(request.source, source_id_field=profile.source_identity.field, note_type=profile.note_type)
    try:
        found = _compare_files(request, plan, profile) or _compare_checkpoints(request, plan, profile)
    except (OSError, ValueError) as error:
        return f"could not be compared with an earlier export: {error}"
    if found is None:
        return "no earlier export to compare with."
    return f"{found}. This is information, not proof that both are one collection."


def _counted(basis: str, earlier: Mapping[str, object], now: Mapping[str, object], changed: int) -> str:
    shared, missing = len(earlier.keys() & now.keys()), len(earlier.keys() - now.keys())
    return f"{shared} shared, {missing} missing, {changed} changed, compared with {basis}"


def _compare_files(request: Request, plan: Plan, profile: DeckProfile) -> str | None:
    """Compare every field with the newest confirmed package that still lies next to the input."""
    if plan.record.source_scope != GLOBAL_SOURCE_SCOPE:
        return None

    def fields(path: Path) -> dict[str, dict[str, str]]:
        records = read_source_records(path, source_id_field=profile.source_identity.field, note_type=profile.note_type)
        identities = resolve_source_identities(records, profile, source_scope=None, manifest_identities=None)
        return {i.value: dict(r.fields) for i, r in zip(identities, records, strict=True)}

    current = file_sha256(request.source)
    for confirmed in reversed(plan.record.sources):
        path = request.source.with_name(Path(confirmed.name).name)
        if confirmed.sha256 == current or not path.is_file() or file_sha256(path) != confirmed.sha256:
            continue
        earlier, now = fields(path), fields(request.source)
        changed = sum(earlier[identity] != now[identity] for identity in earlier.keys() & now.keys())
        return _counted(f"the export {path.name}, all fields", earlier, now, changed)
    return None


def _compare_checkpoints(request: Request, plan: Plan, profile: DeckProfile) -> str | None:
    """Compare the cards with those of the last export that the stream's checkpoints record."""
    earlier: dict[str, tuple[str, ...]] = {}
    for kind in ("checkpoint", "nominal-checkpoint"):
        path = plan.directory / f"{kind}.json"
        payload = plan.files[path] if path in plan.files else path.read_bytes() if path.exists() else None
        if payload is not None:
            earlier |= PriorExportCheckpoint.from_json(payload.decode("utf-8")).object_keys
    if not earlier:
        return None
    result = prepare_principal_part_export(
        request.source, profile, manifest_path=request.manifest_path, read_review_sidecar=plan.stream is None
    )
    if plan.stream is not None:
        state = principal_review(replace(result, stream=plan.stream))
        result = prepare_principal_part_export(
            request.source,
            profile,
            manifest_path=request.manifest_path,
            read_review_sidecar=False,
            claim_assessments=principal_assessments(state),
        )
    now = {note.latinitas_id: tuple(note.card_keys) for note in result.generation.all_notes}
    changed = sum(set(earlier[key]) != set(now[key]) for key in earlier.keys() & now.keys())
    return _counted("the cards of the last recorded export", earlier, now, changed)


def list_streams(profile_path: Path) -> tuple[list[dict[str, object]], list[str]]:
    """Every stream of the profile, also damaged ones, and the directories whose profile is gone."""
    config = identity_config_sha256(load_profile(profile_path))
    listed: list[dict[str, object]] = []
    for directory in own_stream_directories(profile_path):
        try:
            stream = load_stream(directory)
        except StreamError as error:
            name = pending_name(directory)
            listed.append({"name": name, "directory": str(directory), "problem": error.code, "next_step": str(error)})
            continue
        states: dict[str, str] = {}
        for kind in KINDS:
            problem = stored_problem(stream, kind)
            states[kind] = problem.code if problem else "present" if stream.file(kind).exists() else "none"
        record = stream.record.model_dump(mode="json", exclude={"format", "version"})
        same = stream.record.identity_config_sha256 == config
        extra = {"same_identity_settings": same, "files": states, "problem": None}
        listed.append({**record, "directory": str(directory), **extra})
    return listed, [str(directory) for directory in orphaned_directories(profile_path)]


def recover_stream(profile_path: Path, name: str) -> tuple[Path, tuple[Path, ...], tuple[Path, ...]]:
    """Undo the interrupted write of the stream with this name; returns its directory and what ``recover`` does."""
    known = [(pending_name(directory), directory) for directory in own_stream_directories(profile_path)]
    found = [directory for known_name, directory in known if name in (known_name, directory.name)]
    for directory in found or [directory for _, directory in known]:
        # The name of a stream behind such a link is unknown.
        check_reachable(directory)
    if len(found) != 1:
        raise _unknown(name, known)
    (directory,) = found
    with file_lock(directory / f"{STREAM_FILE}.lock"), file_lock(directory / "claims.json.lock"):
        restored, not_found = recover(directory) if os.path.lexists(directory / PENDING_FILE) else ((), ())
        return directory, restored, not_found


__all__ = [
    "Choices",
    "Plan",
    "Request",
    "apply_plan",
    "compare_notes",
    "decide_choices",
    "list_streams",
    "make_plan",
    "recover_stream",
]
