"""Typed preview and deterministic CSV output for generated learning-object notes.

The module owns source/profile/identity-state preparation and file
serialization.  CLI modules render the returned result separately, so terminal
output is not part of the generation or export contract.  CSV sources carry a
persisted, unique source scope: an uninitialized read-only preview reports that
scope confirmation is required, and the first explicitly approved export
allocates the scope and commits it with the source assignments and the output
as one recoverable pair.
"""

from __future__ import annotations

import csv
import glob
import html
import io
import os
import stat
import tempfile
import unicodedata
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from typing import Literal

from .atomic_io import reject_aliases
from .checkpoint import (
    CHECKPOINT_SUFFIX,
    GLOBAL_SOURCE_SCOPE,
    NOMINAL_CHECKPOINT,
    NOMINAL_CHECKPOINT_SUFFIX,
    VERB_CHECKPOINT,
    CardEligibilityReview,
    CheckpointError,
    PriorExportCheckpoint,
    advance_checkpoint,
    compare_export_with_checkpoint,
    export_fingerprint,
)
from .claim_review import ClaimAssessment
from .claim_sidecar import RematchedDecision, sidecar_path
from .cli_contract import Code, ContractError
from .generation import LearningObjectGenerationResult, generate_learning_object_notes
from .legacy_transition import plan_legacy_transition
from .manifest import (
    CsvIdentityManifest,
    ManifestError,
    ManifestReviewItem,
    allocate_source_scope,
    reconcile_csv_manifest,
)
from .nominal_cards import NOMINAL_COLUMNS
from .notes import CSV_EXPORT_FIELD_NAMES, GENERATED_NOTE_FIELD_NAMES, GeneratedNote, NominalNote
from .profile import DeckProfile
from .profile_setup import encode_unsafe_controls
from .source_streams import (
    FREE_NAME,
    FREE_NAMES,
    LINE_BREAK,
    RECORDED_DECISIONS,
    CheckpointKind,
    OutputRefused,
    Stream,
    StreamError,
    adjacent_file,
    and_list,
    changed_meanwhile,
    checkpoint_file,
    damaged_other,
    decision_file,
    decision_steps,
    file_sha256,
    find_stream,
    free_link,
    in_one_line,
    leads_to_streams,
    link_chain,
    manifest_option,
    may_hold_streams,
    one_way_per_line,
    orphaned_directories,
    own_streams,
    reject_streams,
    stream_files,
    streams_command,
    take_over_package,
    uncounted_decisions,
    way_back,
)
from .sources import CanonicalSourceRecord, read_source_records
from .state_files import (
    DECISIONS_PLACE,
    holds_decisions,
    misplaced_state,
    other_state,
    reject_other_state,
    reject_state,
    same_place,
    state_kind,
)

NOT_OVERWRITTEN = "The output path must not overwrite the input, profile, or state"


class PrincipalPartExportError(ValueError):
    """Raised when a generated CSV cannot be prepared or written safely."""


class NotedExportError(PrincipalPartExportError):
    """An export error that names files of source streams and must not be shortened."""


@dataclass(frozen=True, slots=True)
class NominalExportState:
    """The prior-export evidence of the nominal CSV, which its own checkpoint file keeps."""

    checkpoint_path: Path
    checkpoint_scope_binding: str
    loaded_checkpoint: PriorExportCheckpoint | None = None
    withheld_note_ids: frozenset[str] = frozenset()
    card_eligibility_reviews: tuple[CardEligibilityReview, ...] = ()
    # What is wrong with the file at ``checkpoint_path`` while the CSV waits for it.
    checkpoint_problem: str = ""
    approved_prior_checkpoint: PriorExportCheckpoint | None = None
    # Whether this run must not write the nominal CSV.
    withheld: bool = False
    # Why no approval can change that: the source stream refuses the checkpoint.
    refusal: str | None = None
    # Stops the whole run: the decisions lie at the place of the nominal checkpoint, so no rejection counts.
    misplaced_decisions: str = ""


@dataclass(frozen=True, slots=True)
class PrincipalPartExportResult:
    """Structured preview/export data shared by preview and file output."""

    source_path: Path
    profile: DeckProfile
    generation: LearningObjectGenerationResult
    claim_review_diagnostics: tuple[str, ...] = ()
    rematched_decisions: tuple[RematchedDecision, ...] = ()
    stale_rejections: int = 0
    rejected_before_separation: int = 0
    profile_path: Path | None = None
    manifest_path: Path | None = None
    manifest_reviews: tuple[ManifestReviewItem, ...] = ()
    candidate_manifest: CsvIdentityManifest | None = None
    loaded_manifest: CsvIdentityManifest | None = None
    source_scope: str | None = None
    scope_pending: bool = False
    source_entry_count: int = 0
    checkpoint_path: Path | None = None
    loaded_checkpoint: PriorExportCheckpoint | None = None
    checkpoint_scope_binding: str | None = None
    withheld_note_ids: frozenset[str] = frozenset()
    card_eligibility_reviews: tuple[CardEligibilityReview, ...] = ()
    checkpoint_pending: bool = False
    # What is wrong with the file at ``checkpoint_path`` while the export waits for it.
    checkpoint_problem: str = ""
    fresh_import_approved: bool = False
    approved_prior_checkpoint: PriorExportCheckpoint | None = None
    # Absent without nominal cards, and while the source scope is not confirmed.
    nominal: NominalExportState | None = None
    # The confirmed source stream that holds the state of this input; None if it lies next to the input.
    stream: Stream | None = None
    # What the learner must know about streams before going on; empty without any.
    stream_notes: tuple[str, ...] = ()

    @property
    def decisions_path(self) -> Path:
        """The decision file of this input, which may not exist."""
        return sidecar_path(self.source_path) if self.stream is None else self.stream.file("claims")

    @property
    def generated_count(self) -> int:
        return self.generation.generated_count

    @property
    def skipped_count(self) -> int:
        return self.source_entry_count - self.generated_count

    @property
    def ambiguous_count(self) -> int:
        generation_ambiguities = len(
            {
                (skip.source_identity, skip.source_location)
                for skip in self.generation.skips
                if skip.status == "ambiguous"
            }
        )
        # Snapshot/removal reviews have no current source entry; report their
        # events separately rather than inflating the sample denominator.
        manifest_entries = {review.row_index for review in self.manifest_reviews if review.row_index is not None}
        return generation_ambiguities + len(manifest_entries)

    @property
    def object_count(self) -> int:
        """Learning objects that were confirmed and generated as notes."""

        return self.generation.generated_count

    @property
    def zero_card_notes(self) -> tuple[GeneratedNote | NominalNote, ...]:
        """Domain-valid objects that currently have no eligible card."""

        return tuple(note for note in self.generation.all_notes if not note.card_keys)

    @property
    def zero_card_note_count(self) -> int:
        return len(self.zero_card_notes)

    @property
    def exportable_notes(self) -> tuple[GeneratedNote, ...]:
        """Verb notes that are safe to serialize: eligible cards and no withheld row."""

        return tuple(
            note for note in self.generation.notes if note.card_keys and note.latinitas_id not in self.withheld_note_ids
        )

    @property
    def exportable_nominal_notes(self) -> tuple[NominalNote, ...]:
        """Noun and adjective notes that are safe to serialize."""

        withheld = frozenset() if self.nominal is None else self.nominal.withheld_note_ids
        return tuple(
            note for note in self.generation.nominal_notes if note.card_keys and note.latinitas_id not in withheld
        )

    @property
    def all_exportable_notes(self) -> tuple[GeneratedNote | NominalNote, ...]:
        return (*self.exportable_notes, *self.exportable_nominal_notes)

    @property
    def _written_notes(self) -> tuple[GeneratedNote | NominalNote, ...]:
        """The notes that a run writes; nominal notes only if their CSV is not withheld."""
        if self.nominal is not None and self.nominal.withheld:
            return self.exportable_notes
        return self.all_exportable_notes

    @property
    def exported_note_count(self) -> int:
        return len(self._written_notes)

    @property
    def card_count(self) -> int:
        """Eligible cards across the notes that would be exported."""

        return sum(len(note.card_keys) for note in self._written_notes)


def prepare_principal_part_export(
    source_path: str | Path,
    profile: DeckProfile,
    *,
    profile_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
    approve_new_scope: bool = False,
    approved_reuse: Mapping[int, str] | None = None,
    approved_allocations: Mapping[int, str | None] | Iterable[int] | None = None,
    approved_removals: Iterable[str] | None = None,
    checkpoint_path: str | Path | None = None,
    nominal_checkpoint_path: str | Path | None = None,
    approve_fresh_import: bool = False,
    approve_fresh_nominal_import: bool = False,
    legacy_note_types: Iterable[str] = (),
    claim_assessments: Sequence[ClaimAssessment] = (),
    read_review_sidecar: bool = True,
    require_checkpoint: bool = True,
    recipes: Sequence[str] | None = None,
) -> PrincipalPartExportResult:
    """Read immutable input and build a typed generation result without writing files.

    Streams are found through ``profile_path``. Claim review passes ``require_checkpoint=False``, because a
    checkpoint that a stream refuses must not stop it.
    """

    source = Path(source_path)
    stream = (
        None
        if profile_path is None
        else stream_of(source, profile, Path(profile_path), manifest_path, checkpoint_path, nominal_checkpoint_path)
    )
    decisions = decision_file(source, stream)
    legacy_types = tuple(legacy_note_types)
    state_files = _StateFiles(
        stream,
        None if checkpoint_path is None else Path(checkpoint_path),
        None if nominal_checkpoint_path is None else Path(nominal_checkpoint_path),
        require_checkpoint,
    )

    def prepare(assessments: Sequence[ClaimAssessment]) -> PrincipalPartExportResult:
        result = _prepare_result(
            source,
            profile,
            state=state_files,
            profile_path=profile_path,
            manifest_path=manifest_path,
            approve_new_scope=approve_new_scope,
            approved_reuse=approved_reuse,
            approved_allocations=approved_allocations,
            approved_removals=approved_removals,
            approve_fresh_import=approve_fresh_import,
            approve_fresh_nominal_import=approve_fresh_nominal_import,
            legacy_note_types=legacy_types,
            claim_assessments=assessments,
            recipes=recipes,
        )
        return _with_decisions_copied_once(result)

    if not read_review_sidecar or not decisions.exists():
        return _with_stream_notes(prepare(claim_assessments), state_files)
    from .review_adapters import principal_assessments, principal_review

    state = principal_review(prepare(()))
    return _with_stream_notes(
        replace(
            prepare((*claim_assessments, *principal_assessments(state))),
            claim_review_diagnostics=tuple(d.message for d in state.diagnostics),
            rematched_decisions=state.rematched,
            stale_rejections=state.stale_rejections,
            rejected_before_separation=state.rejected_before_separation,
        ),
        state_files,
    )


def stream_of(
    source: Path,
    profile: DeckProfile,
    profile_path: Path,
    manifest_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    nominal_checkpoint_path: str | Path | None = None,
) -> Stream | None:
    """The confirmed source stream of this input, or None if its state lies next to it."""
    manifest = None if manifest_path is None else Path(manifest_path)
    options: dict[CheckpointKind, str | Path | None] = {
        "checkpoint": checkpoint_path,
        "nominal-checkpoint": nominal_checkpoint_path,
    }
    named = {kind: Path(path) for kind, path in options.items() if path is not None}
    return find_stream(profile_path, profile, source, lambda: committed_scope(source, manifest), manifest, named)


def committed_scope(
    source: Path, manifest_path: str | Path | None = None, *, rows_approved: bool = False
) -> str | None:
    """The scope that ties state to this source; None for a CSV without a confirmed one.

    ``rows_approved`` says that the run gives rows new IDs, which a restored identity file already has.
    """
    if source.suffix.lower() != ".csv":
        return GLOBAL_SOURCE_SCOPE
    saved = _load_identity_state(Path(manifest_path or f"{source}.latinitas.json"), rows_approved=rows_approved)
    return saved.source_scope if saved is not None and saved.is_scoped else None


def _with_stream_notes(result: PrincipalPartExportResult, state: _StateFiles) -> PrincipalPartExportResult:
    """Say what a new scope leaves behind, and which files an approval would replace or pass over."""
    if result.profile_path is None:
        return result
    notes: list[str] = []
    new_scope = _needs_scope(result)
    if new_scope and (own := own_streams(result.profile_path)):
        named = ", ".join(f'"{stream.record.name}"' for stream in own)
        # An approved scope is written after this note is shown.
        new_nominal = None if result.nominal is None or result.nominal.withheld else result.nominal.checkpoint_path
        undo = _undo_new_scope(result, new_nominal)
        written = (
            ""
            if result.scope_pending
            or result.checkpoint_problem
            or (result.nominal is not None and result.nominal.misplaced_decisions)
            else f" If this run writes files, do not import them then, and first {undo}."
        )
        notes.append(
            f"This CSV has no confirmed source scope, and its profile has source streams ({named}). With a new scope, "
            "no decision or checkpoint of a stream counts for it, also no rejection. If it belongs to a stream, "
            f"the identity file of the confirmed CSV must be at {result.manifest_path} instead.{written}"
        )
    nominal = result.nominal
    expected: list[Path | None] = []
    if result.checkpoint_pending and not result.fresh_import_approved:
        expected.append(result.checkpoint_path if state.stream or state.checkpoint else None)
    if nominal is not None and nominal.withheld and nominal.refusal is None:
        expected.append(nominal.checkpoint_path if state.stream or state.nominal_checkpoint else None)
    if new_scope or expected:
        notes += (
            f"{orphan} has the name of a profile file that no longer exists, but holds no source stream."
            if not may_hold_streams(orphan)
            else f"{orphan} holds source streams of a profile file that no longer exists. If this source belongs to "
            "one of them, its decisions and checkpoints do not count here, also no rejection. Then do this before you "
            f"approve anything: {way_back(result.profile_path, orphan)}."
            for orphan in orphaned_directories(result.profile_path, result.source_path)
        )
    notes += (f"{_NO_CHECKPOINT} {path}." for path in expected if path is not None)
    if (stream := state.stream) is not None:
        beside = sidecar_path(result.source_path)
        known = stream.choice("claims", file_sha256(beside) or "", beside.name) is not None
        if not known and not stream.has_decisions():
            used: dict[CheckpointKind, Path | None] = {"checkpoint": result.checkpoint_path}
            if nominal is not None:
                used["nominal-checkpoint"] = nominal.checkpoint_path
            present = {kind: path for kind, path in used.items() if path is not None}
            notes += filter(None, [uncounted_decisions(stream, result.source_path, present)])
        notes += _other_checkpoint_notes(result, stream, state)
    return replace(result, stream_notes=tuple(notes))


def _manifest_option(result: PrincipalPartExportResult) -> tuple[str, ...]:
    """The option that a command for this source needs if its identity file is not at the default place."""
    return manifest_option(result.source_path, result.manifest_path)


def _other_checkpoint_notes(result: PrincipalPartExportResult, stream: Stream, state: _StateFiles) -> list[str]:
    """Warn if an accepted option names a file other than the stream's own, which then misses this export."""
    options: dict[CheckpointKind, Path | None] = {"checkpoint": state.checkpoint}
    if result.nominal is not None and result.nominal.refusal is None:
        options["nominal-checkpoint"] = state.nominal_checkpoint
    notes = []
    for kind, option in options.items():
        own = stream.file(kind)
        if option is None or option.resolve() == own.resolve():
            continue
        command = stream.confirm_command(result.source_path, f"--{kind}", str(option), "--replace-state", kind)
        if not os.path.lexists(own):
            missed = f"The stream has no file {own}, so a later run without the option lacks a checkpoint."
            replaced = ""
        else:
            missed = (
                f"The stream's own file {own} does not learn of it, so a later run without the option does not know "
                "these cards and cannot report that one of them is missing."
            )
            replaced = f" This replaces {own.name}: exports that only the stream's own file knows are then missing."
        notes.append(
            f"An export with --{kind} {option} is recorded only in that file. {missed} To copy the named file into "
            f"the stream after the export, run {command}. If another state file stops that command, settle that one "
            f"first.{replaced}"
        )
    return notes


def _prepare_result(
    source: Path,
    profile: DeckProfile,
    *,
    state: _StateFiles,
    profile_path: str | Path | None,
    manifest_path: str | Path | None,
    approve_new_scope: bool,
    approved_reuse: Mapping[int, str] | None,
    approved_allocations: Mapping[int, str | None] | Iterable[int] | None,
    approved_removals: Iterable[str] | None,
    approve_fresh_import: bool,
    approve_fresh_nominal_import: bool,
    legacy_note_types: tuple[str, ...],
    claim_assessments: Sequence[ClaimAssessment],
    recipes: Sequence[str] | None,
) -> PrincipalPartExportResult:
    plan_legacy_transition(profile, (), legacy_note_types=legacy_note_types)
    if profile.nominal is not None:
        nominal_type = {"generated_note_type": profile.nominal.generated_note_type}
        plan_legacy_transition(profile.model_copy(update=nominal_type), (), legacy_note_types=legacy_note_types)
    elif approve_fresh_nominal_import:
        raise PrincipalPartExportError("--approve-fresh-nominal-import needs a profile with nominal cards.")
    elif state.nominal_checkpoint is not None:
        raise PrincipalPartExportError("--nominal-checkpoint needs a profile with nominal cards.")
    profile_file = None if profile_path is None else Path(profile_path)
    manifest_file = None if manifest_path is None else Path(manifest_path)
    if manifest_file is not None:
        _reject_stream_path("--manifest", manifest_file)

    strategy = profile.source_identity.strategy
    if strategy == "manifest":
        if source.suffix.lower() != ".csv":
            raise PrincipalPartExportError("manifest source identity is supported only for CSV input")
        manifest_file = manifest_file or Path(f"{source}.latinitas.json")
        _reject_input_aliases(source, profile_file, manifest_file, state)
        return _prepare_scoped_csv(
            source,
            profile,
            profile_file=profile_file,
            state_file=manifest_file,
            state=state,
            reconcile_rows=True,
            approve_new_scope=approve_new_scope,
            approved_reuse=approved_reuse,
            approved_allocations=approved_allocations,
            approved_removals=approved_removals,
            approve_fresh_import=approve_fresh_import,
            approve_fresh_nominal_import=approve_fresh_nominal_import,
            claim_assessments=claim_assessments,
            recipes=recipes,
        )

    _reject_input_aliases(source, profile_file, manifest_file, state)
    uses_csv_state = source.suffix.lower() == ".csv" and strategy == "source_id_field"
    if not uses_csv_state and (
        manifest_file is not None or approve_new_scope or approved_reuse or approved_allocations or approved_removals
    ):
        raise PrincipalPartExportError(
            "identity state and approvals are valid only for a CSV source using the manifest "
            "or explicit source-ID identity strategy"
        )
    if uses_csv_state:
        if approved_reuse or approved_allocations or approved_removals:
            raise PrincipalPartExportError(
                "Row approvals are manifest identity review options; they are not valid for a CSV source "
                "using the explicit source-ID identity strategy."
            )
        manifest_file = manifest_file or Path(f"{source}.latinitas.json")
        _reject_input_aliases(source, profile_file, manifest_file, state)
        return _prepare_scoped_csv(
            source,
            profile,
            profile_file=profile_file,
            state_file=manifest_file,
            state=state,
            reconcile_rows=False,
            approve_new_scope=approve_new_scope,
            approve_fresh_import=approve_fresh_import,
            approve_fresh_nominal_import=approve_fresh_nominal_import,
            claim_assessments=claim_assessments,
            recipes=recipes,
        )

    source_id_field = profile.source_identity.field if strategy == "source_id_field" else None
    records = read_source_records(source, source_id_field=source_id_field)
    generation = generate_learning_object_notes(records, profile, claim_assessments=claim_assessments, recipes=recipes)
    package_result = PrincipalPartExportResult(
        source_path=source,
        profile=profile,
        generation=generation,
        profile_path=profile_file,
        source_entry_count=len(records),
        stream=state.stream,
    )
    return _apply_prior_export_evidence(
        package_result,
        state=state,
        approve_fresh_import=approve_fresh_import,
        approve_fresh_nominal_import=approve_fresh_nominal_import,
        first_export=False,
        scope_binding=GLOBAL_SOURCE_SCOPE,
    )


def decision_files(path: Path, owner: str) -> dict[Path, str]:
    """The files with the recorded decisions about a path and their locks, each with what it is.

    Every path that a link leads through counts, because each can have decisions beside it.
    """
    files: dict[Path, str] = {}
    for decisions in map(sidecar_path, link_chain(path)):
        files[decisions] = f"the file with the recorded decisions of {owner}"
        files[Path(f"{decisions}.lock")] = "the lock of the recorded decisions"
    return files


def deck_files(source: Path, profile_path: Path | None) -> dict[Path, str]:
    """The source, the profile and every state file at its default place, each with what it is.

    State files count at their default names and in every source stream next to the profile. Every path that a
    symlinked source leads through counts, because each can have state files beside it. The copies that
    ``claims archive-stale`` keeps of a decision file count too.
    """
    files = decision_files(source, "the deck")
    for path in link_chain(source):
        files |= {
            path: "the source of the deck",
            Path(f"{path}.latinitas.json"): "the identity file of the deck",
            Path(f"{path}{CHECKPOINT_SUFFIX}"): "the verb checkpoint of the deck",
            Path(f"{path}{NOMINAL_CHECKPOINT_SUFFIX}"): "the nominal checkpoint of the deck",
        }
        decisions = sidecar_path(path)
        copies = decisions.parent.glob(f"{glob.escape(decisions.name)}.{'[0-9a-f]' * 64}.json")
        files |= dict.fromkeys(copies, "an archived copy of the recorded decisions")
    if profile_path is not None:
        files |= dict.fromkeys(stream_files(profile_path), "a file of a source stream")
        files[profile_path] = "the profile of the deck"
    return files


def protected_files(result: PrincipalPartExportResult) -> dict[Path, str]:
    """What a report or export file must never replace: the files of the deck, also where an option puts them.

    A path inside a stream directory of any profile is refused in addition, see ``reject_protected``.
    """
    nominal = None if result.nominal is None else result.nominal.checkpoint_path
    named = {
        result.manifest_path: "the identity file of the deck",
        result.checkpoint_path: "the verb checkpoint of the deck",
        nominal: "the nominal checkpoint of the deck",
    }
    return deck_files(result.source_path, result.profile_path) | {p: what for p, what in named.items() if p is not None}


def reject_protected(output: Path, protected: Mapping[Path, str], *, below_streams: bool = False) -> None:
    """Refuse an output that is protected or that ``reject_state`` refuses, also for a file that does not exist."""
    reject_streams(output)
    for path, what in protected.items():
        try:
            reject_aliases(output, (path,))
        except ContractError as error:
            if error.diagnostic.code is not Code.ALIAS:
                raise
            verb = "leads to" if output.is_dir() else "is"
            raise OutputRefused(output, f"{verb} a protected file, {what}; name another file") from error
        if same_place(output, path):
            raise OutputRefused(output, f"differs only in letter case from {what}; name another file")
    reject_state(output, below_streams=below_streams)


@contextmanager
def refusals_noted(note: str) -> Iterator[None]:
    """Report a refused file with its whole path, after a note that says what was not done."""
    try:
        yield
    except ContractError as error:
        raise NotedExportError(f"{note}{error}") from error


def reject_run_outputs(note: str, source: Path, profile_path: Path, *outputs: Path | None) -> None:
    """Refuse the outputs of a run before it reads the deck; the writers check them again with its result."""
    protected = deck_files(source, profile_path)
    with refusals_noted(note):
        for output in filter(None, outputs):
            reject_protected(output, protected)


@dataclass(frozen=True, slots=True)
class _StateFiles:
    """What decides where the checkpoints of a run lie."""

    stream: Stream | None
    checkpoint: Path | None
    nominal_checkpoint: Path | None
    required: bool


def _prepare_scoped_csv(
    source: Path,
    profile: DeckProfile,
    *,
    profile_file: Path | None,
    state_file: Path,
    state: _StateFiles,
    reconcile_rows: bool,
    approve_new_scope: bool,
    approve_fresh_import: bool,
    approve_fresh_nominal_import: bool,
    approved_reuse: Mapping[int, str] | None = None,
    approved_allocations: Mapping[int, str | None] | Iterable[int] | None = None,
    approved_removals: Iterable[str] | None = None,
    claim_assessments: Sequence[ClaimAssessment] = (),
    recipes: Sequence[str] | None = None,
) -> PrincipalPartExportResult:
    """Prepare one CSV source under a persisted, unique identity scope."""

    identity_field = profile.source_identity.field if profile.source_identity.strategy == "source_id_field" else None
    records = read_source_records(source, source_id_field=identity_field)
    saved_state = _load_identity_state(state_file)
    scope_previously_committed = saved_state is not None and saved_state.is_scoped

    if saved_state is None or not saved_state.is_scoped:
        if not approve_new_scope:
            if approved_reuse or approved_allocations or approved_removals:
                raise NotedExportError(
                    f"Row approvals require a committed source scope, and the identity file {state_file} has none. "
                    "Restore that file if you exported this CSV before; otherwise approve the scope first with "
                    "--approve-scope."
                )
            return _scope_pending_result(
                source,
                profile,
                profile_file=profile_file,
                state_file=state_file,
                legacy_state=saved_state,
                source_entry_count=len(records),
            )
        scope = allocate_source_scope()
        if saved_state is None:
            base_state = CsvIdentityManifest.scoped(_record_columns(records, source, state_file), scope)
        else:
            _keep_other_identity(source, state_file)
            base_state = saved_state.with_scope(scope)
    else:
        scope = saved_state.source_scope
        base_state = saved_state

    if reconcile_rows:
        try:
            reconciliation = reconcile_csv_manifest(
                records,
                base_state,
                source_scope=scope,
                approved_reuse=approved_reuse,
                approved_allocations=approved_allocations,
                approved_removals=approved_removals,
            )
        except ManifestError as error:
            missing = ", which does not exist yet" if saved_state is None else ""
            raise NotedExportError(
                f"{error}. Check your approvals against the rows of {source}, which count from 0, and the identity "
                f"file {state_file}{missing}."
            ) from error
        assignments = reconciliation.identities_by_row
        assigned_rows = tuple(sorted(assignments))
        assigned_records = tuple(records[index] for index in assigned_rows)
        identities = tuple(assignments[index] for index in assigned_rows)
        generation = generate_learning_object_notes(
            assigned_records,
            profile,
            manifest_identities=identities,
            source_scope=scope,
            claim_assessments=claim_assessments,
            recipes=recipes,
        )
        manifest_reviews = reconciliation.reviews
        candidate_manifest = reconciliation.manifest
    else:
        generation = generate_learning_object_notes(
            records, profile, source_scope=scope, claim_assessments=claim_assessments, recipes=recipes
        )
        manifest_reviews = ()
        candidate_manifest = base_state
    prepared = PrincipalPartExportResult(
        source_path=source,
        profile=profile,
        generation=generation,
        profile_path=profile_file,
        manifest_path=state_file,
        manifest_reviews=manifest_reviews,
        candidate_manifest=candidate_manifest,
        loaded_manifest=saved_state,
        source_scope=scope,
        source_entry_count=len(records),
        stream=state.stream,
    )
    return _apply_prior_export_evidence(
        prepared,
        state=state,
        approve_fresh_import=approve_fresh_import,
        approve_fresh_nominal_import=approve_fresh_nominal_import,
        first_export=not scope_previously_committed,
        scope_binding=scope,
    )


def _may_be_a_file(path: Path) -> bool:
    """Whether a file is there; one that cannot be looked up counts too, because it may exist."""
    try:
        return stat.S_ISREG(path.stat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return True


def _keep_other_identity(source: Path, manifest: Path) -> None:
    """Refuse a new scope in the identity file of another CSV that exists, also through a link to that file."""
    suffix = ".latinitas.json"
    for path in link_chain(manifest):
        # The comparison of the files also covers another letter case of the ending.
        owner = Path(str(path)[: -len(suffix)])
        if (
            owner.suffix.lower() != ".csv"
            or not _may_be_a_file(owner)
            or not _same_path(Path(f"{owner}{suffix}"), path)
        ):
            continue
        if _same_path(owner, source):
            return
        own = Path(f"{source}{suffix}")
        copy = FREE_NAME if os.path.lexists(own) else own
        raise NotedExportError(
            f"The identity file {path} belongs to another CSV, {owner}. It links the notes of that CSV to their cards "
            f"in Anki, and --approve-scope would replace it. Copy it to {copy}, then repeat the command and name the "
            "copy with --manifest."
        )


def _find_checkpoint(
    kind: CheckpointKind,
    source: Path,
    option: Path | None,
    stream: Stream | None,
    scope: str | None,
    profile: Path | None,
) -> tuple[Path, StreamError | None]:
    """The checkpoint of this run and why it is refused, if so; without a ``scope`` it can only be a new file."""
    found = option or adjacent_file(source, kind)
    if scope is not None:
        try:
            found = checkpoint_file(kind, source, option, stream, scope, profile)
        except StreamError as error:
            # A file of another kind can be neither recovered nor taken over, so say what it is instead.
            if option is not None and error.path == option and (other := _other_state(source, option, kind, stream)):
                return option, StreamError(error.code, other, option)
            return error.path or found, error
    elif option is not None and os.path.lexists(option):
        message = _other_state(source, option, kind, stream) or (
            f"The file {option} already exists, but this CSV gets its source scope only now, so the file belongs to "
            f"another source. Name a new file, or leave out --{kind}."
        )
        return option, StreamError("checkpoint_scope_mismatch", message, option)
    own = None if stream is None else stream.file(kind).resolve()
    if option is not None and option.resolve() != own:
        _reject_stream_path(f"--{kind}", option)
    return found, None


def _reject_stream_path(name: str, path: Path) -> None:
    """Files in a stream directory are written only under the lock of that stream."""
    if leads_to_streams(path):
        raise NotedExportError(f"{name} {path} lies in a source stream. Name a file outside of it.")


def _apply_prior_export_evidence(
    result: PrincipalPartExportResult,
    *,
    state: _StateFiles,
    approve_fresh_import: bool,
    approve_fresh_nominal_import: bool,
    first_export: bool,
    scope_binding: str,
) -> PrincipalPartExportResult:
    """Bind retained prior-export evidence to a prepared result.

    Missing, corrupt, or incompatible checkpoint state is a review gate, never
    an assumed empty prior card set: without an explicit fresh-import
    confirmation the outcome stays read-only.  Only a ``first_export`` needs no
    checkpoint: a scoped CSV source with a committed scope has exported before,
    and package sources keep no local record that could prove a first one.
    Compatible evidence withholds whole note rows that lost previously exported
    card keys.  The nominal CSV has a checkpoint of its own.  Its state blocks the
    verb CSV only if the decisions lie at its place and so would not count.

    In a source stream the approval covers only a file that the stream never had; the stream refuses
    everything else itself.
    """

    # Without a scope from an earlier export, no checkpoint can belong to this source yet.
    earlier_scope = None if first_export else scope_binding
    nominal_refusal: StreamError | None = None
    if result.profile.nominal is not None:
        nominal_file, nominal_refusal = _find_checkpoint(
            "nominal-checkpoint",
            result.source_path,
            state.nominal_checkpoint,
            state.stream,
            earlier_scope,
            result.profile_path,
        )
        if approve_fresh_nominal_import and nominal_refusal is None:
            _keep_other_state(result, "nominal-checkpoint", nominal_file, state)
        result = replace(
            result,
            nominal=_nominal_export_state(
                result,
                nominal_file,
                nominal_refusal,
                approve_fresh_nominal_import,
                option=state.nominal_checkpoint,
                scope_binding=scope_binding,
            ),
        )
    verb_file, refusal = _find_checkpoint(
        "checkpoint", result.source_path, state.checkpoint, state.stream, earlier_scope, result.profile_path
    )
    result = _with_misplaced_decisions(result, verb_file, state, nominal_refusal, refusal)
    if refusal is not None and state.required:
        misplaced = "" if result.nominal is None else result.nominal.misplaced_decisions
        if misplaced and RECORDED_DECISIONS not in refusal.message:
            # The ways on of the refusal would leave the decisions behind.
            raise NotedExportError(misplaced)
        raise refusal
    if approve_fresh_import and refusal is None:
        _keep_other_state(result, "checkpoint", verb_file, state)
    prior: PriorExportCheckpoint | None = None
    if refusal is not None:
        problem: str | None = f"The verb checkpoint {verb_file} cannot be used: {refusal}"
    else:
        prior, problem = _load_checkpoint(
            verb_file, "checkpoint", scope_binding, may_be_missing=first_export, decisions=result.decisions_path
        )
    if problem is not None:
        if not approve_fresh_import:
            option = state.checkpoint
            if option is not None and (other := _other_state(result.source_path, option, "checkpoint", result.stream)):
                # As below for the nominal CSV, no approval replaces a file of another kind.
                review = _checkpoint_confirmation(other, names_file=True)
            elif refusal is None and result.source_path.suffix.lower() == ".csv" and not verb_file.exists():
                # The v0.4.0 preview goldens hold this text, so it names no file.
                review = _checkpoint_confirmation(
                    "A committed source scope exists without a prior-export checkpoint; earlier exports cannot be "
                    "ruled out. Recover or review the checkpoint, or explicitly approve a fresh import to proceed."
                )
            else:
                review = _unusable_checkpoint(result, "checkpoint", problem, unusable=_is_unusable(verb_file, problem))
            return replace(
                result,
                checkpoint_path=verb_file,
                checkpoint_scope_binding=scope_binding,
                checkpoint_pending=True,
                checkpoint_problem=problem,
                card_eligibility_reviews=(review,),
            )
        return replace(
            result,
            checkpoint_path=verb_file,
            checkpoint_scope_binding=scope_binding,
            checkpoint_pending=True,
            loaded_checkpoint=None,
            fresh_import_approved=True,
            approved_prior_checkpoint=prior,
        )
    withheld_ids, reviews = compare_export_with_checkpoint(prior, result.generation.notes)
    return replace(
        result,
        checkpoint_path=verb_file,
        checkpoint_scope_binding=scope_binding,
        loaded_checkpoint=prior,
        withheld_note_ids=withheld_ids,
        card_eligibility_reviews=reviews,
        fresh_import_approved=approve_fresh_import,
    )


def _load_checkpoint(
    path: Path, kind: CheckpointKind, scope_binding: str, *, may_be_missing: bool, decisions: Path
) -> tuple[PriorExportCheckpoint | None, str | None]:
    """Load a checkpoint and say why the file cannot authorize this run, if so, and what else it is."""

    name, approval = _CHECKPOINT_WORDS[kind]
    checkpoint = f"The {name} checkpoint {path}"
    if not path.exists():
        return None, None if may_be_missing else f"{checkpoint} does not exist"
    prior: PriorExportCheckpoint | None = None
    try:
        prior = PriorExportCheckpoint.load(path)
    except OSError as error:
        return None, f"{checkpoint} cannot be read: {error}"
    except CheckpointError as error:
        problem = f"{checkpoint} cannot be read: {error}"
    else:
        layout = VERB_CHECKPOINT if kind == "checkpoint" else NOMINAL_CHECKPOINT
        incompatibility = prior.incompatibility(source_scope=scope_binding, layout=layout)
        if incompatibility is None:
            return prior, None
        problem = f"{checkpoint} does not fit this export: {incompatibility}"
    if (found := misplaced_state(path, kind, decisions)) is not None:
        what, new_name = found
        if new_name == FREE_NAME:
            problem = f"{what}. Before you go on, rename it to {new_name}"
        else:
            problem = f"{what}{_IF_FREE}{decisions}, rename it to that, {_THEN_AGAIN}"
    elif (other := other_state(path, kind)) is not None:
        problem = (
            f"The file {path} {other}. Before you go on, rename it to {FREE_NAME}, because {approval} would replace it"
        )
    return prior, problem


def _keep_other_state(result: PrincipalPartExportResult, kind: CheckpointKind, path: Path, state: _StateFiles) -> None:
    """Refuse an approved run before its first write if it would replace a file that is no checkpoint."""
    try:
        found = misplaced_state(path, kind, result.decisions_path)
    except OutputRefused as error:
        raise NotedExportError(
            f"The file {path} cannot be opened, so it may hold decisions. Make it readable or rename it to "
            f"{FREE_NAME}, then repeat the command."
        ) from error
    if found is None:
        return
    what, new_name = found
    broken_link = new_name == FREE_NAME and not result.decisions_path.exists()
    if broken_link and kind == "nominal-checkpoint" and holds_decisions(path):
        # The refusal of the export says how the decisions get to their place.
        return
    if new_name != FREE_NAME and _needs_scope(result):
        verbs = state.checkpoint or adjacent_file(result.source_path, "checkpoint")
        raise NotedExportError(_misplaced_decisions(replace(result, checkpoint_path=verbs), path, what))
    identity = result.manifest_path
    if state_kind(path) == "identity" and identity is not None and not os.path.lexists(identity):
        raise NotedExportError(
            f"{what}. If it is the one of this CSV, rename it to {identity}, then {_again(result)}. Otherwise rename "
            f"it to {FREE_NAME}, then repeat the command."
        )
    raise NotedExportError(f"{what}. Rename it to {new_name}, then repeat the command.")


def misplaced_decisions(source: Path, stream: Stream | None, option: Path | None) -> list[Path]:
    """The files with decisions at the places of the nominal checkpoint, if the run has no decision file."""
    kind: CheckpointKind = "nominal-checkpoint"
    beside = adjacent_file(source, kind)
    if (sidecar_path(source) if stream is None else stream.file("claims")).exists():
        return []
    places = (beside, None if stream is None else stream.file(kind), option)
    found = [path for path in places if path is not None and holds_decisions(path)]
    if stream is not None and beside in found and stream.choice(kind, file_sha256(beside) or "") == "ignored":
        # The learner chose that this file does not count.
        found.remove(beside)
    return found


def _with_misplaced_decisions(
    result: PrincipalPartExportResult,
    verbs: Path,
    state: _StateFiles,
    refusal: StreamError | None,
    verb_refusal: StreamError | None,
) -> PrincipalPartExportResult:
    """Find decisions at a place of the nominal checkpoint while the run has none, and say how they come back.

    The code of ``refusal`` starts the message about a named file, as in every other refusal of an option.
    """
    source, stream, nominal = result.source_path, result.stream, result.nominal
    kind: CheckpointKind = "nominal-checkpoint"
    decisions, beside = sidecar_path(source), adjacent_file(source, kind)
    if nominal is None or not (found := misplaced_decisions(source, stream, state.nominal_checkpoint)):
        return result
    path = found[0]
    by_option = path == state.nominal_checkpoint and path != beside
    code = f"{refusal.code}: " if by_option and refusal is not None else ""
    what = f"{code}The file {path} {other_state(path, kind)}"
    if _needs_scope(result):
        advice = _misplaced_decisions(replace(result, checkpoint_path=verbs), path, what)
    else:
        free, step, into = free_link(decisions), "rename", ""
        if decisions.exists():
            # The learner chose that the decisions next to the input do not count, so they stay where they are.
            decisions, step = result.decisions_path, "copy"
        elif stream is not None:
            # The command stops at a file of the stream that is no checkpoint, unless it sets that aside.
            step, aside = ("copy", ("--without-state", kind)) if path == stream.file(kind) else (step, ())
            if aside and refusal is not None and refusal.code == "checkpoint_conflict":
                # The command also stops at a checkpoint next to the input that needs a choice.
                aside = ("--replace-state", kind)
            into = f", then run {stream.confirm_command(source, '--adopt-state', 'claims', *aside)}"
            if verb_refusal is not None and verb_refusal.code == "checkpoint_conflict":
                into += (
                    f". This command also needs a choice about {adjacent_file(source, 'checkpoint')}: add "
                    "`--replace-state checkpoint` to copy that file into the stream, or "
                    "`--ignore-adjacent-state checkpoint` to leave it out. The right one is the verb checkpoint of "
                    "your last export with these decisions"
                )
        named = path if free else "it"
        if by_option:
            # It can belong to another deck, so it stays where it is.
            advice = (
                f"{what}, and this deck has no decisions at {result.decisions_path}. If it holds those of this "
                f"deck, {free}copy {named} to {decisions}{into}. In any case leave out --{kind} or name another file "
                "with it, then repeat the command."
            )
        else:
            without = f" without --{kind}" if path == state.nominal_checkpoint else ""
            advice = (
                f"{what}. If there is still no file {decisions}, {free}{step} {named} to that, "
                f"{DECISIONS_PLACE}{into}. Then repeat the command{without}."
            )
    reviews = () if nominal.withheld else nominal.card_eligibility_reviews
    review = _checkpoint_confirmation(f"{advice} Until then, `generate` writes nothing.", names_file=True)
    nominal = replace(nominal, misplaced_decisions=advice, card_eligibility_reviews=(review, *reviews))
    return replace(result, nominal=nominal)


def _checkpoint_confirmation(message: str, *, names_file: bool = False) -> CardEligibilityReview:
    return CardEligibilityReview(
        kind="checkpoint_confirmation",
        latinitas_id=None,
        source_identity=None,
        card_keys=(),
        # The review list has one line for each review.
        message=in_one_line(message),
        names_file=names_file,
    )


def _unusable_checkpoint(
    result: PrincipalPartExportResult, kind: CheckpointKind, problem: str, *, unusable: bool
) -> CardEligibilityReview:
    """The line of the review list; ``checkpoint_advice`` has the ways on in full."""
    if problem.endswith(_THEN_AGAIN):
        if _needs_scope(result):
            problem = f"{problem.partition(_IF_FREE)[0]}. The end of the output says what to do"
        return _checkpoint_confirmation(f"{problem}.", names_file=True)
    name, approval = _CHECKPOINT_WORDS[kind]
    if _needs_scope(result):
        return _checkpoint_confirmation(
            f"{problem}. Until this is settled, `generate` writes no {name} CSV. This CSV gets a new source scope, and "
            f"no earlier checkpoint fits that. If this is the first export, use {approval}; `generate` explains the "
            "other cases at the end.",
            names_file=True,
        )
    identity = "" if result.manifest_path is None else f" {_right_identity(result, kind)}"
    clear = _FREE_FIRST if unusable else ""
    return _checkpoint_confirmation(
        f"{problem}. Until this is settled, `generate` writes no {name} CSV. If an earlier export wrote a {name} "
        f"checkpoint there, {clear}restore it.{identity} Or approve a fresh import with {approval}; "
        "`generate` explains both.",
        names_file=True,
    )


def _nominal_export_state(
    result: PrincipalPartExportResult,
    path: Path,
    refusal: StreamError | None,
    approve_fresh_import: bool,
    *,
    option: Path | None,
    scope_binding: str,
) -> NominalExportState:
    """Compare the nominal notes with their own checkpoint; without one, only an approval permits the CSV.

    No approval overrides a ``refusal`` of the source stream.
    """

    if refusal is not None:
        return _refused_nominal_export(path, scope_binding, str(refusal))
    prior, problem = _load_checkpoint(
        path, "nominal-checkpoint", scope_binding, may_be_missing=False, decisions=result.decisions_path
    )
    if problem is None:
        withheld_ids, reviews = compare_export_with_checkpoint(prior, result.generation.nominal_notes)
        return NominalExportState(path, scope_binding, prior, withheld_ids, reviews)
    if approve_fresh_import:
        return NominalExportState(path, scope_binding, approved_prior_checkpoint=prior)
    # An approval would be refused too for a file of another kind, so the advice to recover or approve does not fit.
    if option is not None and (other := _other_state(result.source_path, option, "nominal-checkpoint", result.stream)):
        return _refused_nominal_export(path, scope_binding, other)
    review = _unusable_checkpoint(result, "nominal-checkpoint", problem, unusable=_is_unusable(path, problem))
    return NominalExportState(
        path, scope_binding, card_eligibility_reviews=(review,), checkpoint_problem=problem, withheld=True
    )


def _refused_nominal_export(path: Path, scope_binding: str, refusal: str) -> NominalExportState:
    review = _checkpoint_confirmation(f"Nominal CSV withheld. {refusal}", names_file=True)
    return NominalExportState(path, scope_binding, card_eligibility_reviews=(review,), withheld=True, refusal=refusal)


_FREE_FIRST = f"rename the file there to {FREE_NAME}, then "
_IF_FREE = ". If there is still no file "
_THEN_AGAIN = f"{DECISIONS_PLACE}. Then repeat the command"
_NO_CHECKPOINT = "There is no usable checkpoint at"
_CHECKPOINT_WORDS: dict[CheckpointKind, tuple[str, str]] = {
    "checkpoint": ("verb", "--approve-fresh-import"),
    "nominal-checkpoint": ("nominal", "--approve-fresh-nominal-import"),
}


def _is_unusable(path: Path | None, problem: str) -> bool:
    """Whether a file is in the way that a restored one would replace; the problem says it for one of another kind."""
    return path is not None and os.path.lexists(path) and not problem.startswith("The file ")


def _has_scope(manifest: CsvIdentityManifest | None) -> bool:
    return manifest is not None and manifest.is_scoped


def _needs_scope(result: PrincipalPartExportResult) -> bool:
    """Whether this run found a CSV without a confirmed scope; an approved run then writes a new one."""
    return result.manifest_path is not None and not _has_scope(result.loaded_manifest)


def _undo_new_scope(result: PrincipalPartExportResult, *others: Path | None) -> str:
    """The step that makes room for the files of an earlier export after a run that wrote a new scope."""
    files = [str(path) for path in (result.manifest_path, result.checkpoint_path, *others) if path is not None]
    return f"rename {and_list(files)} to {FREE_NAMES}"


def _again(result: PrincipalPartExportResult, *options: str) -> str:
    """The run after an earlier identity file is back, without the approvals of a new scope and these options."""
    # The rows of a CSV without an ID column get their IDs from the identity file, and not twice.
    by_row = ("--approve-allocation",) if result.profile.source_identity.strategy == "manifest" else ()
    return f"repeat the command without {and_list(('--approve-scope', *by_row, *options))}"


def _right_identity(result: PrincipalPartExportResult, kind: CheckpointKind) -> str:
    """What a checkpoint of an earlier export also needs; another identity file can belong to another export."""
    path = result.manifest_path
    if _manifest_option(result):
        return f"If {path} is not the identity file of that export, name the right one with --manifest."
    nominal = None if result.nominal is None else result.nominal.checkpoint_path
    other = nominal if kind == "checkpoint" else result.checkpoint_path
    if result.stream is None and other is not None and other.exists():
        return (
            f"If the identity file {path} is not the one of that export, rename it to {FREE_NAME}, "
            f"and {other} too unless it comes from that export. Then put the files of that export there."
        )
    return (
        f"If the identity file {path} is not the one of that export, rename it to {FREE_NAME}, then put the right one "
        "there."
    )


def lacks_decisions(result: PrincipalPartExportResult) -> bool:
    """Whether a run would withhold only the nominal CSV and write the verb CSV without a decision file."""
    return (
        result.nominal is not None
        and result.nominal.withheld
        and not result.nominal.misplaced_decisions
        and (result.fresh_import_approved or not result.checkpoint_pending)
        and not _needs_scope(result)
        and not result.decisions_path.exists()
    )


def _with_decisions_copied_once(result: PrincipalPartExportResult) -> PrincipalPartExportResult:
    """Leave the copy of the decisions out of a refusal: the first step brings them back, and it would replace them."""
    nominal = result.nominal
    if nominal is None or nominal.refusal is None or result.stream is not None or not lacks_decisions(result):
        return result
    steps, after = decision_steps(result.source_path)
    refusal = nominal.refusal
    for said in (*(f"{step}, then " for step in steps), f" {after}"):
        refusal = refusal.replace(said, "")
    refused = _refused_nominal_export(nominal.checkpoint_path, nominal.checkpoint_scope_binding, refusal)
    return replace(result, nominal=refused)


def lost_decisions_advice(result: PrincipalPartExportResult, *, written: bool) -> str:
    """The first step if decisions got lost: after a run without them, the verb checkpoint lists the rejected cards.

    ``written`` says that this run has written it. A deck that never had decisions keeps its verb checkpoint.
    """
    decisions, verbs, stream = result.decisions_path, result.checkpoint_path, result.stream
    aside, free = f"rename {verbs} to {FREE_NAME}", free_link(decisions)
    back = f"the verb checkpoint {verbs} of your last export with these decisions"
    copy = f"{adjacent_file(Path('EARLIER'), 'checkpoint')} to {verbs}"
    if verbs != adjacent_file(result.source_path, "checkpoint"):
        # The run has then changed the checkpoint of the earlier export itself.
        copy += ", but not if that export used the same verb checkpoint: then only a backup has the right one"
    if written:
        said = (
            f"If you had recorded decisions, do not import the verb CSV of this run: without {decisions}, none of them "
            f"counted, and {verbs} can now list cards that you rejected. In that case, first {free}{aside}, then put "
            f"{decisions} and {back} back from a backup."
        )
        copies = f"copy EARLIER.claims.json to {decisions} and {copy}"
    else:
        said = (
            f"If you had recorded decisions, {free}put {decisions} back from a backup before you run `generate`, "
            "because without it none of them counts. If `generate` has already run without it, do not import that verb "
            f"CSV, {aside}, then put {back} back too."
        )
        copies = f"copy EARLIER.claims.json to {decisions} and, only if `generate` has already run, {copy}"
    if stream is None:
        return (
            f"{said} If that last export was EARLIER, under another name, and you have no backup, {copies}. "
            "Only then see to the nominal checkpoint. The verb checkpoint of EARLIER does not know cards that you "
            "exported after EARLIER, so `generate` cannot notice if they are lost."
        )
    kinds = ("checkpoint", "nominal-checkpoint") if written else ("nominal-checkpoint",)
    command = stream.confirm_command("FILE", "--replace-state", *kinds, "--adopt-state", "claims")
    again = "" if written else " Add `--replace-state checkpoint` if `generate` has already run without the decisions."
    leave_out = "" if verbs == stream.file("checkpoint") else " Then leave out --checkpoint."
    return (
        f"{said} Only then see to the nominal checkpoint. Or, if that last export was FILE, under another name, and "
        f"still has these files and its nominal checkpoint next to it, only run {command}.{again}{leave_out}"
    )


def checkpoint_advice(result: PrincipalPartExportResult, kind: CheckpointKind) -> str:
    """Name the checkpoint that an export waits for, what is wrong with it, and the ways on, the safe one first.

    The advice for the nominal CSV is for after the run, which has then written the verb CSV and its state.
    """
    _, approval = _CHECKPOINT_WORDS[kind]
    if kind == "checkpoint":
        path, problem = result.checkpoint_path, result.checkpoint_problem
    else:
        assert result.nominal is not None
        path, problem = result.nominal.checkpoint_path, result.nominal.checkpoint_problem
    new_scope = _needs_scope(result)
    lost = kind == "nominal-checkpoint" and lacks_decisions(result)
    if kind == "nominal-checkpoint" and result.nominal is not None and (refusal := result.nominal.refusal) is not None:
        if not new_scope:
            if not lost:
                return refusal
            first_step = lost_decisions_advice(result, written=True)
            reason, *others = refusal.split(LINE_BREAK)
            if not others:
                return one_way_per_line("Go through these lines in this order:", first_step, refusal)
            return one_way_per_line(reason, first_step, *others)
        problem = refusal.rstrip(".")
    if problem.endswith(_THEN_AGAIN):
        # The other ways name the place that the file now gets, so they must wait for the next run.
        if not new_scope:
            return f"{problem}."
        return _misplaced_decisions(result, path, problem.partition(_IF_FREE)[0])
    unusable = _is_unusable(path, problem)
    cards = "verb cards" if kind == "checkpoint" else "noun and adjective cards"
    if new_scope:
        return _new_scope_advice(result, kind, path, problem, cards, unusable=unusable)
    clear = _FREE_FIRST if unusable else ""
    kept = "" if lost else f" {_own_decisions(result)}"
    before = f"You exported {cards} under this name before: {clear}restore {path} from a backup"
    if result.stream is not None:
        command = result.stream.confirm_command("FILE", "--replace-state", kind)
        after = "" if lost else f" {decision_steps(result.source_path, result.stream, input_is_earlier=True)[1]}"
        if (
            kind == "checkpoint"
            and result.profile.nominal is not None
            and not result.stream.file("nominal-checkpoint").exists()
        ):
            nouns = " If FILE also has a nominal checkpoint, add `--adopt-state nominal-checkpoint` to that command."
            after = f"{nouns}{after}"
        ways = [
            f"You have a backup of this file: {clear}restore it at {path}.{kept}",
            f"An earlier export FILE still has its checkpoint next to it: run {command}.{after} If the command stops "
            "at another file, follow its message. Restore a damaged file from a backup, and do not move a file with "
            "decisions away.",
        ]
    elif result.source_path.suffix.lower() == ".csv":
        steps, after = ((), "") if lost else decision_steps(result.source_path)
        copy = f"{clear}copy its checkpoint {adjacent_file(Path('EARLIER'), kind)} to {path}"
        ways = [
            f"{before}.{kept} {_right_identity(result, kind)}",
            f"This CSV continues an export EARLIER under another name: {', then '.join((*steps, copy))}."
            f"{after and f' {after}'} {_right_identity(result, kind)}",
            _other_place(result, "checkpoint", f"--{kind}"),
        ]
    else:
        # A stream would refuse an unusable file that still lies next to the input.
        first = (f"rename {path} to {FREE_NAME}",) if unusable else ()
        profile = result.profile_path or "PROFILE"
        taken_over = take_over_package(result.source_path, profile, kind, "FILE", before=first, decisions_are_back=lost)
        ways = [f"{before}.{kept}", *taken_over]
    if unusable:
        # An older or newer file is not damaged, and a copy of it would not fit either.
        ways.insert(1, f"Another version of this tool wrote {path}: keep the file and use that version.")
    # The IDs do not come from the checkpoint, so an approval costs no learning progress.
    same = (
        "so a repeat import updates the notes you already have"
        if result.manifest_path is None
        else f"so with the identity file of your last export at {result.manifest_path}, a repeat import updates the "
        "notes you already have"
    )
    no_decisions = "" if result.decisions_path.exists() else f" Without {result.decisions_path}, no rejection counts."
    ways.append(
        f"You never exported {cards} from this deck, or you did but have neither a backup nor an earlier file: add "
        f"{approval}. It writes a new checkpoint and changes no ID if the source identity setting of the profile is "
        f"still that of your last export, {same}. But `generate` can then no longer notice "
        "cards that went missing since that export, and an import can leave those empty."
        f"{no_decisions}"
    )
    if result.stream is None and result.manifest_path is None and result.profile.nominal is not None:
        ways.append(damaged_other(kind))
    if kind == "checkpoint":
        ways[:0] = _notes_on_streams(result)
    if lost:
        ways.insert(0, lost_decisions_advice(result, written=True))
    return one_way_per_line(
        f"{problem}. From its checkpoint, `generate` knows which {cards} you already exported. Find your case:", *ways
    )


def _misplaced_decisions(result: PrincipalPartExportResult, path: Path | None, what: str) -> str:
    """The way back for decisions at the place of a checkpoint if --approve-scope was given; ``what`` names them."""
    identity, verbs, decisions = result.manifest_path, result.checkpoint_path, result.decisions_path
    usual = adjacent_file(result.source_path, "nominal-checkpoint")
    # The place of the decisions is free after the renaming; a file at the other place can be the right one.
    if path == verbs:
        nominal = None if result.nominal is None else result.nominal.checkpoint_path
        verbs_missing, nominal_missing = True, nominal is not None and not os.path.lexists(nominal)
    else:
        nominal = usual
        verbs_missing, nominal_missing = verbs is None or not verbs.exists(), path == usual or not usual.exists()
    verb = f" and the verb checkpoint {verbs}" if verbs_missing else ""
    nouns = f" and, if there was one, {nominal}" if nominal_missing else ""
    fits = "The decisions count only with the identity file of the export that they belong to"
    back, free = f"restore {identity}{verb}{nouns} from a backup", free_link(decisions)
    if path not in (verbs, usual):
        # An option names it, so it can belong to another deck.
        option = "--nominal-checkpoint"
        return (
            f"{what}, and this deck has no decisions at {decisions}. If it holds those of this deck: {fits}. So {free}"
            f"copy {path} to {decisions}, {back}, then {_again(result, option)}. Otherwise leave out {option} "
            "or name another file with it, then repeat the command."
        )
    rename = f"{free}rename {path} to {decisions} if there is still no file of that name"
    return f"{what}. {fits}. So {rename}, {back}, then {_again(result)}."


def _notes_on_streams(result: PrincipalPartExportResult) -> list[str]:
    """The notes that an error repeats; its problem already names the file that is missing."""
    return [note for note in result.stream_notes if not note.startswith(_NO_CHECKPOINT)]


def _new_scope_advice(
    result: PrincipalPartExportResult,
    kind: CheckpointKind,
    path: Path | None,
    problem: str,
    cards: str,
    *,
    unusable: bool,
) -> str:
    """The ways on if --approve-scope was given, but a checkpoint stops this CSV.

    For the verb checkpoint nothing was written. For the nominal one, the new identity file and the new verb
    checkpoint are already there, and an earlier export needs its own files at both places.
    """
    _, approval = _CHECKPOINT_WORDS[kind]
    by_row = result.profile.source_identity.strategy == "manifest"
    dropped = (
        f" Your decisions in {result.decisions_path} then do not count, also no rejection."
        if result.decisions_path.exists()
        else ""
    )
    ids = f"The new scope gives the {cards} new IDs, so they continue no earlier export.{dropped}"
    first = "This is the first export, or you want to start again with new cards:"
    if kind == "checkpoint":
        return one_way_per_line(
            f"{problem}. This CSV has no confirmed source scope: {_scope_problem(result)}. --approve-scope starts a "
            f"new one, which fits no earlier checkpoint. Once the right identity file is there, {_again(result)}. "
            "Find your case:",
            *_notes_on_streams(result),
            *_ways_to_identity(result),
            f"{first} add {approval}.{f' It replaces {path}.' if unusable else ''} {ids}",
        )
    assert result.nominal is not None and path is not None
    alone = _in_no_stream(result)
    refused = result.nominal.refusal is not None
    usual = adjacent_file(result.source_path, kind)
    options = {
        "--checkpoint": result.checkpoint_path != adjacent_file(result.source_path, "checkpoint"),
        f"--{kind}": refused or path != usual,
    }
    named = [option for option, given in options.items() if given]
    steps_first = []
    replaced = ""
    if alone:
        # The command for a new stream reads these files, also if an option names another one, and stops at them.
        read = {adjacent_file(result.source_path, "checkpoint"): options["--checkpoint"]}
        read[usual] = unusable or options[f"--{kind}"]
        if in_the_way := [str(file) for file, stops in read.items() if stops and os.path.lexists(file)]:
            free = FREE_NAME if len(in_the_way) == 1 else FREE_NAMES
            steps_first.append(f"rename {and_list(in_the_way)} to {free}")
        arguments = ("--input", result.source_path, "--profile", result.profile_path, *_manifest_option(result))
        verbs_there = ("--checkpoint", result.checkpoint_path) if options["--checkpoint"] else ()
        steps_first.append(
            f"run {streams_command('confirm', *arguments, '--new', 'NAME', *verbs_there, '--adopt-state')}"
        )
        if named:
            steps_first.append(f"leave out {and_list(named)}")
    elif refused:
        if os.path.lexists(usual):
            # The approval would replace this file, which can hold decisions.
            steps_first.append(f"rename {usual} to {FREE_NAME}")
        steps_first.append(f"leave out --{kind} or name a new file with it")
    elif unusable:
        replaced = f" It replaces {path}."
    steps_first.append(f"add {approval}{' and leave out --approve-allocation' if by_row else ''}")
    identity, verbs = result.manifest_path, result.checkpoint_path
    undo = _undo_new_scope(result)
    # ``back`` is for the checkpoint of an export under this name, ``place`` for a copy of the one of EARLIER.
    back = place = path
    can_stay = in_the_place = unusable
    without_same: tuple[str, ...] = ()
    without_earlier: tuple[str, ...] = ()
    if refused:
        # The file that an option names can be the right one for an export under this name, unless it is of another
        # kind. It can also belong to another export, so nothing moves it, and EARLIER brings a copy of its own.
        place, without_earlier = usual, (f"--{kind}",)
        if _other_state(result.source_path, path, kind, None) is not None:
            back, without_same = usual, (f"--{kind}",)
        can_stay, in_the_place = os.path.lexists(back), os.path.lexists(usual)
    if can_stay:
        # It fits no new scope, but it can be the right one for the earlier export.
        restored = (
            f"{identity} and {verbs} from a backup. {back} can stay if that export wrote it and it is not damaged."
        )
    else:
        restored = f"{identity}, {verbs} and {back} from a backup."
    everything = _undo_new_scope(result, place) if in_the_place else undo
    steps, after = decision_steps(result.source_path)
    ways = [
        f"You exported this CSV under this name before{alone}: {undo}, then restore {restored} "
        f"{_own_decisions(result)} Then {_again(result, *without_same)}.",
        f"This CSV continues an export EARLIER under another name{alone}: {', then '.join((everything, *steps))}, "
        f"then copy EARLIER.latinitas.json to {identity}, {adjacent_file(Path('EARLIER'), 'checkpoint')} to {verbs} "
        f"and, if there is one, {adjacent_file(Path('EARLIER'), kind)} to {place}. Then "
        f"{_again(result, *without_earlier)}. {after}",
        f"{first} {', then '.join(steps_first)}.{replaced} {ids}",
    ]
    if alone:
        # A stream has its own checkpoints and refuses other files.
        ways.insert(0, f"{_way_into_stream(result, f'{undo}, then ')} Then {_again(result, *named)}.")
    return one_way_per_line(
        f"{problem}. This run gave the CSV a new source scope and wrote {identity} and {verbs}, so its cards have new "
        "IDs. If you exported this CSV before, do not import the verb CSV of this run. Find your case:",
        *ways,
    )


def _other_place(result: PrincipalPartExportResult, name: str, option: str) -> str:
    return (
        f"You want to leave the {name} at another place, such as BACKUP: add {option} BACKUP every time. "
        f"The decisions must still be in {result.decisions_path}. `generate` also changes BACKUP, so name a copy "
        "if you need the original."
    )


def _own_decisions(result: PrincipalPartExportResult) -> str:
    """What a lost file means for the decisions of the same export."""
    path = result.decisions_path
    if path.exists():
        if _needs_scope(result):
            return f"Your decisions in {path} are then checked again."
        if result.claim_review_diagnostics:
            return (
                f'Not every decision in {path} counts now; the lines after "Principal-part preview" at the start of '
                "the output say why."
            )
        return f"Your decisions in {path} still count."
    return f"If you had recorded decisions, restore {path} too."


def _scope_pending_result(
    source: Path,
    profile: DeckProfile,
    *,
    profile_file: Path | None,
    state_file: Path,
    legacy_state: CsvIdentityManifest | None,
    source_entry_count: int,
) -> PrincipalPartExportResult:
    if legacy_state is None:
        message = (
            f"The identity file {state_file} does not exist, so this CSV has no confirmed source scope. A read-only "
            "preview does not mint stable identities; the first explicitly approved export commits the scope."
        )
    else:
        message = (
            f"The identity file {state_file} is a legacy unscoped manifest. Its IDs must not be "
            "silently reinterpreted: recover or review the state, or explicitly approve a fresh "
            "start that allocates a new unique source scope."
        )
    return PrincipalPartExportResult(
        source_path=source,
        profile=profile,
        generation=LearningObjectGenerationResult(notes=(), skips=()),
        profile_path=profile_file,
        manifest_path=state_file,
        loaded_manifest=legacy_state,
        manifest_reviews=(
            ManifestReviewItem(
                kind="scope_confirmation",
                row_index=None,
                source_identity=None,
                candidate_identities=(),
                message=message,
            ),
        ),
        candidate_manifest=None,
        source_scope=None,
        scope_pending=True,
        source_entry_count=source_entry_count,
    )


def _load_identity_state(path: Path, *, rows_approved: bool = False) -> CsvIdentityManifest | None:
    if not path.exists():
        return None
    try:
        return CsvIdentityManifest.load(path)
    except (OSError, ValueError) as error:
        # A file that cannot be opened is reported as such below.
        with suppress(OutputRefused):
            source = Path(str(path).removesuffix(".latinitas.json"))
            decisions = None if source == path else sidecar_path(source)
            if (found := misplaced_state(path, "identity", decisions)) is not None:
                what, name = found
                again = " and repeat the command without --approve-allocation" if rows_approved else ""
                raise NotedExportError(
                    f"{what}. Rename it to {name}, then restore the identity file from a backup{again}. If you "
                    "have none, repeat the command after renaming: it then says how to go on."
                ) from error
        raise NotedExportError(
            f"The identity file {path} cannot be read: {error}. If a newer version of this tool wrote it, use that "
            "version. Otherwise restore it from a backup; `generate` also accepts a good copy with --manifest. If "
            "you move the damaged file away and approve a new scope with --approve-scope instead, "
            "every card gets a new ID, so an import adds new notes, and earlier decisions no longer count."
        ) from error


def _record_columns(records: tuple[CanonicalSourceRecord, ...], source: Path, state_file: Path) -> tuple[str, ...]:
    if not records:
        raise NotedExportError(
            f"Cannot start a source scope in {state_file} for an empty CSV source: {source} has no rows. "
            "Check that file."
        )
    return tuple(records[0].fields)


_FIRST_EXPORT = "This is the first export, or you have neither a backup nor an earlier export"
_NEW_IDS = (
    "It gives the cards new IDs. If you exported them before, an import then adds new notes next to the old ones, and "
    "your earlier decisions no longer count, also no rejection."
)


def _in_no_stream(result: PrincipalPartExportResult) -> str:
    """The condition on the ways for a CSV outside of any stream; empty if the profile has no stream."""
    streams = result.profile_path is not None and bool(own_streams(result.profile_path))
    return " and it is in no source stream" if streams else ""


def _way_into_stream(result: PrincipalPartExportResult, before: str = "") -> str:
    path = result.manifest_path
    return (
        f"This CSV or an earlier export of it is in a source stream: {before}restore {path} from a backup, or copy the "
        f"identity file EARLIER.latinitas.json of the confirmed CSV EARLIER to {path}. Copy and record no decisions; "
        "those of the stream are then checked again."
    )


def _scope_problem(result: PrincipalPartExportResult) -> str:
    problem = "does not exist"
    if result.loaded_manifest is not None:
        problem = f"comes from an old version and has none. Before you put another file there, rename it to {FREE_NAME}"
    return f"the identity file {result.manifest_path} {problem}"


def _ways_to_identity(result: PrincipalPartExportResult, *, by_option: bool = True) -> tuple[str, ...]:
    """The ways on for a CSV without its identity file that was exported before; it may belong to a stream."""
    path = result.manifest_path
    steps, after = decision_steps(result.source_path)
    alone = _in_no_stream(result)
    copy = f"copy its identity file EARLIER.latinitas.json to {path}"
    ways = [
        f"You exported this CSV under this name before{alone}: restore {path} from a backup. {_own_decisions(result)}",
        f"This CSV continues an export EARLIER under another name{alone}: {', then '.join((*steps, copy))}. {after}",
    ]
    if by_option:
        ways.append(_other_place(result, "identity file", "--manifest"))
    if alone:
        ways.insert(0, _way_into_stream(result))
    return tuple(ways)


def scope_advice(result: PrincipalPartExportResult, command: Literal["generate", "preview", "claims"]) -> str:
    """Name the identity file without a confirmed scope, and the ways on for this command, the safe one first."""
    ways = _ways_to_identity(result, by_option=command != "claims")
    if command == "claims":
        ways += (
            "You keep the identity file elsewhere: copy it to this place after every export, because the claims "
            "commands read it only here.",
        )
    approve = "add --approve-scope" if command == "generate" else "run generate with --approve-scope"
    return one_way_per_line(
        f"This CSV has no confirmed source scope: {_scope_problem(result)}. Find your case:",
        *ways,
        f"{_FIRST_EXPORT}: {approve}. {_NEW_IDS}",
    )


def deterministic_csv_bytes(result: PrincipalPartExportResult) -> bytes:
    """Serialize a complete typed result as deterministic UTF-8 Anki text import."""

    if result.scope_pending:
        raise NotedExportError(scope_advice(result, "generate"))
    if result.manifest_reviews and result.loaded_manifest is None:
        raise NotedExportError(
            one_way_per_line(
                f"The identity file {result.manifest_path} does not exist, so every row of this CSV needs your "
                "approval. Find your case:",
                *_ways_to_identity(result),
                f"{_FIRST_EXPORT}: use --approve-scope together with --approve-allocation ROW for each row; rows count "
                f"from 0. {_NEW_IDS}",
            )
        )
    if result.manifest_reviews:
        keep = "" if result.loaded_manifest is None or result.loaded_manifest.is_scoped else " and keep --approve-scope"
        raise NotedExportError(
            f"The rows of this CSV do not all match the identity file {result.manifest_path}. The preview part of the "
            "output lists the open reviews. If that is the wrong file, restore the right one or name it with "
            "--manifest. Otherwise settle each review with --approve-reuse, --approve-allocation or "
            f"--approve-removal{keep}."
        )
    if result.nominal is not None and result.nominal.misplaced_decisions:
        raise NotedExportError(result.nominal.misplaced_decisions)
    if result.checkpoint_pending and not result.fresh_import_approved:
        raise NotedExportError(checkpoint_advice(result, "checkpoint"))

    notes = result.exportable_notes
    note_ids = [note.latinitas_id for note in notes]
    if len(note_ids) != len(set(note_ids)):
        raise PrincipalPartExportError("Cannot export duplicate logical LatinitasID values.")

    return serialize_anki_csv(
        result.profile.generated_note_type,
        result.profile.target_deck,
        CSV_EXPORT_FIELD_NAMES,
        (_note_values(note) for note in notes),
    )


def nominal_csv_bytes(result: PrincipalPartExportResult) -> bytes:
    """Serialize the noun and adjective notes of a result that may be exported."""

    if result.profile.nominal is None:
        raise PrincipalPartExportError("The profile has no nominal cards to export.")
    if result.nominal is None or result.nominal.withheld:
        path = None if result.nominal is None else result.nominal.checkpoint_path
        raise NotedExportError(f"The nominal CSV is withheld until its checkpoint {path} is confirmed.")
    return serialize_anki_csv(
        result.profile.nominal.generated_note_type,
        result.profile.target_deck,
        NOMINAL_COLUMNS,
        (
            tuple(export_field_value(name, fields[name]) for name in NOMINAL_COLUMNS)
            for fields in (dict(note.to_anki_fields()) for note in result.exportable_nominal_notes)
        ),
    )


def default_nominal_output(output_path: Path) -> Path:
    """The nominal CSV beside the verb CSV: ``verbs.csv`` gives ``verbs.nominal.csv``."""

    return output_path.with_name(f"{output_path.stem}.nominal{output_path.suffix}")


def serialize_anki_csv(note_type: str, deck: str, columns: tuple[str, ...], rows: Iterable[tuple[str, ...]]) -> bytes:
    """Shared UTF-8 transport boundary; callers supply already rendered managed fields."""
    for value_name, value in (("generated note type", note_type), ("target deck", deck)):
        _validate_import_metadata(value_name, value)
    output = io.StringIO(newline="")
    output.write("#separator:Comma\n")
    output.write("#html:true\n")
    output.write(f"#notetype:{note_type}\n")
    output.write(f"#deck:{deck}\n")
    output.write(f"#tags column:{columns.index('Tags') + 1}\n")
    output.write(f"#columns:{','.join(columns)}\n")
    writer = csv.writer(output, delimiter=",", lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    for row in rows:
        if len(row) != len(columns):
            raise PrincipalPartExportError("CSV row width does not match the export schema.")
        writer.writerow(row)
    return output.getvalue().encode("utf-8")


@dataclass
class _CommitArtifact:
    """One destination committed with the output through the recovery boundary."""

    destination: Path
    payload: bytes
    staged: Path | None = None
    backup: Path | None = None
    existed_before: bool = False


def _candidate_checkpoint(result: PrincipalPartExportResult, payload: bytes) -> PriorExportCheckpoint | None:
    """Build the checkpoint to commit with this output, if state is persisted."""

    if result.checkpoint_path is None or result.checkpoint_scope_binding is None or result.scope_pending:
        return None
    prior = None if result.checkpoint_pending else result.loaded_checkpoint
    return advance_checkpoint(
        prior,
        source_scope=result.checkpoint_scope_binding,
        exported_notes=result.exportable_notes,
        export_fingerprint=export_fingerprint(payload),
        source_stream=None if result.stream is None else result.stream.record.stream_id,
    )


def write_principal_part_csv(
    result: PrincipalPartExportResult,
    output_path: str | Path,
    *,
    profile_path: str | Path | None = None,
    nominal_output_path: str | Path | None = None,
    stream_locked: bool = False,
) -> Path | None:
    """Commit every generated CSV, the identity state and the checkpoints as one recoverable unit.

    Returns where the nominal CSV was written, if this run may write one. ``stream_locked`` says that the
    caller has held the locks of the source stream since before it prepared the result.
    """

    if result.stream is not None and not stream_locked:
        with result.stream.locked():
            return write_principal_part_csv(
                result,
                output_path,
                profile_path=profile_path,
                nominal_output_path=nominal_output_path,
                stream_locked=True,
            )
    destination = Path(output_path)
    nominal = result.nominal
    if nominal_output_path is not None and result.profile.nominal is None:
        raise PrincipalPartExportError("--nominal-output needs a profile with nominal cards.")
    nominal_destination = (
        default_nominal_output(destination) if nominal_output_path is None else Path(nominal_output_path)
    )
    profile_override = None if profile_path is None else Path(profile_path)
    if (
        profile_override is not None
        and result.profile_path is not None
        and not _same_path(profile_override, result.profile_path)
    ):
        raise PrincipalPartExportError("The profile path override must match the prepared profile path.")
    _reject_stream_path("The output path", destination)
    protected_paths = (*protected_files(result), profile_override)
    if any(path is not None and _would_replace(destination, path) for path in protected_paths):
        raise NotedExportError(f"{NOT_OVERWRITTEN}: {destination}")
    with refusals_noted(f"{NOT_OVERWRITTEN}: "):
        reject_state(destination)
    _validate_regular_file_destination("output", destination)
    if nominal is not None:
        # Checked also while the nominal CSV is withheld, so that a wrong path shows at once.
        _reject_stream_path("The nominal output path", nominal_destination)
        # Only the two outputs are compared without case: on some file systems both names are one file.
        folded = {unicodedata.normalize("NFC", str(p.resolve())).casefold() for p in (nominal_destination, destination)}
        if len(folded) == 1 or any(
            path is not None and _would_replace(nominal_destination, path) for path in (*protected_paths, destination)
        ):
            raise NotedExportError(
                "The nominal output path must not overwrite the input, profile, state, or verb output: "
                f"{nominal_destination}"
            )
        with refusals_noted(f"{NOT_OVERWRITTEN}: "):
            reject_state(nominal_destination)
        _validate_regular_file_destination("nominal", nominal_destination)
        if not nominal.withheld:
            _validate_regular_file_destination("nominal checkpoint", nominal.checkpoint_path)
            _reject_other_checkpoint(result.source_path, nominal.checkpoint_path, "nominal-checkpoint")
        if not nominal_destination.parent.is_dir():
            raise PrincipalPartExportError("The nominal output directory does not exist; no output was written.")
    if result.candidate_manifest is not None and result.manifest_path is not None:
        _validate_regular_file_destination("manifest", result.manifest_path)
        reject_other_manifest(result.manifest_path)
    candidate_checkpoint_path = result.checkpoint_path if not result.scope_pending else None
    if candidate_checkpoint_path is not None:
        _validate_regular_file_destination("checkpoint", candidate_checkpoint_path)
        _reject_other_checkpoint(result.source_path, candidate_checkpoint_path, "checkpoint")
    if not destination.parent.is_dir():
        raise PrincipalPartExportError("The output directory does not exist; no output was written.")
    state_paths = {
        "manifest": result.manifest_path if result.candidate_manifest is not None else None,
        "checkpoint": candidate_checkpoint_path,
        "nominal-checkpoint": None if nominal is None or nominal.withheld else nominal.checkpoint_path,
    }
    for option, path in state_paths.items():
        if path is not None and not path.parent.is_dir():
            raise NotedExportError(
                f"The folder of {path} does not exist; no output was written. Create it, or name another file with "
                f"--{option}."
            )

    payload = deterministic_csv_bytes(result)
    candidate_checkpoint = _candidate_checkpoint(result, payload)
    manifest_destination = result.manifest_path if result.candidate_manifest is not None else None
    _reject_changed_identity_state(result, manifest_destination)
    checkpoint_destination = candidate_checkpoint_path if candidate_checkpoint is not None else None
    _reject_changed_checkpoint_state(result, checkpoint_destination)

    artifacts: list[_CommitArtifact] = [_CommitArtifact(destination=destination, payload=payload)]
    if result.candidate_manifest is not None and manifest_destination is not None:
        artifacts.append(
            _CommitArtifact(
                destination=manifest_destination,
                payload=result.candidate_manifest.to_json().encode("utf-8"),
            )
        )
    if candidate_checkpoint is not None and checkpoint_destination is not None:
        artifacts.append(
            _CommitArtifact(destination=checkpoint_destination, payload=candidate_checkpoint.to_json().encode("utf-8"))
        )
    written_nominal: Path | None = None
    if nominal is not None and not nominal.withheld:
        written_nominal = nominal_destination
        _reject_changed_checkpoint_state(nominal, nominal.checkpoint_path)
        nominal_payload = nominal_csv_bytes(result)
        nominal_checkpoint = advance_checkpoint(
            nominal.loaded_checkpoint,
            source_scope=nominal.checkpoint_scope_binding,
            exported_notes=result.exportable_nominal_notes,
            export_fingerprint=export_fingerprint(nominal_payload),
            layout=NOMINAL_CHECKPOINT,
            source_stream=None if result.stream is None else result.stream.record.stream_id,
        )
        artifacts += (
            _CommitArtifact(nominal_destination, nominal_payload),
            _CommitArtifact(nominal.checkpoint_path, nominal_checkpoint.to_json().encode("utf-8")),
        )
    if result.stream is None:
        commit_csv_artifacts(tuple((artifact.destination, artifact.payload) for artifact in artifacts))
        return written_nominal
    if (
        result.profile_path is None
        or stream_of(result.source_path, result.profile, result.profile_path, result.manifest_path) != result.stream
    ):
        raise changed_meanwhile(f"The stream of {result.source_path}")
    result.stream.write({artifact.destination: artifact.payload for artifact in artifacts})
    return written_nominal


def commit_csv_artifacts(payloads: tuple[tuple[Path, bytes], ...], *, create_only: bool = False) -> None:
    """Stage before replacement, or atomically publish one initial CSV without clobbering."""
    if create_only:
        if len(payloads) != 1:
            raise ValueError("Initial creation requires exactly one CSV artifact")
        destination, payload = payloads[0]
        # Opened first, because a folder can allow new files without allowing to be opened.
        directory = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            staged = _stage_bytes(destination, payload)
            try:
                # A hard link publishes complete staged bytes only if the destination is still absent.
                os.link(staged, destination)
                os.fsync(directory)
                _remove_temporary_path(staged)
            except BaseException:
                # A reported failure leaves no new file, but a file of anyone else stays.
                try:
                    with suppress(FileNotFoundError):
                        if os.path.samestat(os.lstat(staged), os.lstat(destination)):
                            os.unlink(destination)
                finally:
                    _remove_temporary_path(staged)
                raise
        finally:
            os.close(directory)
        return
    artifacts = [
        _CommitArtifact(destination=path, payload=payload, existed_before=path.exists()) for path, payload in payloads
    ]
    preserve_backups = False
    replacement_started = False
    try:
        for artifact in artifacts:
            artifact.staged = _stage_bytes(artifact.destination, artifact.payload)
        replacement_started = True
        for artifact in artifacts:
            artifact.backup = _prepare_backup_slot(artifact.destination)
            if artifact.backup is not None:
                os.replace(artifact.destination, artifact.backup)
        for artifact in artifacts:
            if artifact.staged is None:
                continue
            os.replace(artifact.staged, artifact.destination)
            artifact.staged = None
    except BaseException as error:
        preserve_backups = True
        restored: dict[Path, bool] = {}
        for artifact in artifacts:
            # Staging never changes destinations, including concurrent creations.
            restored[artifact.destination] = not replacement_started or _restore_after_failed_commit(
                artifact.destination, artifact.backup, artifact.existed_before
            )
        retained_backups = tuple(
            str(artifact.backup) for artifact in artifacts if artifact.backup is not None and artifact.backup.exists()
        )
        affected_destinations = tuple(
            str(artifact.destination) for artifact in artifacts if not restored[artifact.destination]
        )
        destinations = tuple(str(artifact.destination) for artifact in artifacts)
        message = _recovery_failure_message(affected_destinations, retained_backups, destinations)
        restoration_incomplete = not all(restored.values())
        if isinstance(error, OSError):
            raise NotedExportError(message) from error
        if isinstance(error, KeyboardInterrupt) and restoration_incomplete:
            raise KeyboardInterrupt(message) from error
        if restoration_incomplete:
            error.add_note(message)
        raise
    finally:
        for artifact in artifacts:
            _remove_temporary_path(artifact.staged)
            if not preserve_backups:
                _remove_temporary_path(artifact.backup)


def _reject_changed_identity_state(
    result: PrincipalPartExportResult,
    manifest_destination: Path | None,
) -> None:
    """Abort before any destructive move when the identity state changed since prepare.

    The check blocks a concurrent committer from silently orphaning an already
    exported scope: a valid-but-different state, or the loss of a state that
    prepare loaded, must be re-prepared and reviewed rather than overwritten.
    Unparseable prior bytes keep the ordinary backup/restore semantics.
    """

    if manifest_destination is None or result.candidate_manifest is None:
        return
    if manifest_destination.exists():
        if result.loaded_manifest is None:
            try:
                CsvIdentityManifest.load(manifest_destination)
            except (OSError, ValueError):
                return
            raise NotedExportError(
                "The identity state changed since preparation: another export committed this source in "
                f"{manifest_destination}. Re-run the preview and export again before writing."
            )
        try:
            current = CsvIdentityManifest.load(manifest_destination)
        except (OSError, ValueError):
            return
        if current != result.loaded_manifest:
            raise NotedExportError(
                "The identity state changed since preparation: another export committed this source in "
                f"{manifest_destination}. Re-run the preview and export again before writing."
            )
    elif result.loaded_manifest is not None:
        raise NotedExportError(
            f"The identity state changed since preparation: {manifest_destination} disappeared. "
            "Recover that file or explicitly approve a fresh start with --approve-scope before writing."
        )


def _reject_changed_checkpoint_state(
    result: PrincipalPartExportResult | NominalExportState,
    checkpoint_destination: Path | None,
) -> None:
    """Abort when retained card evidence changed since prepare.

    A parseable checkpoint other than the one prepare loaded, or one that
    appeared for a run that prepared without one, must be re-prepared so its
    evidence is compared rather than silently dropped — including a checkpoint
    bound to another scope, whose retained evidence an overwrite would destroy.
    This also covers an explicitly approved fresh import: its approval covered
    only the state observed at prepare (no file, unreadable bytes, or exactly
    the incompatible checkpoint recorded as the approved prior), not valid or
    different evidence committed afterwards.  Unreadable prior bytes keep the
    ordinary backup/restore semantics.
    """

    if checkpoint_destination is None:
        return
    if checkpoint_destination.exists():
        if result.loaded_checkpoint is None:
            try:
                appeared = PriorExportCheckpoint.load(checkpoint_destination)
            except (OSError, CheckpointError):
                return
            if appeared != result.approved_prior_checkpoint:
                raise NotedExportError(
                    "The prior-export checkpoint changed since preparation: another export committed this source in "
                    f"{checkpoint_destination}. Re-run the preview and export again before writing."
                )
            return
        try:
            current = PriorExportCheckpoint.load(checkpoint_destination)
        except (OSError, CheckpointError):
            return
        if current != result.loaded_checkpoint:
            raise NotedExportError(
                "The prior-export checkpoint changed since preparation: another export committed this source in "
                f"{checkpoint_destination}. Re-run the preview and export again before writing."
            )
    elif result.loaded_checkpoint is not None:
        raise NotedExportError(
            f"The prior-export checkpoint {checkpoint_destination} disappeared since preparation. Recover that file "
            "or explicitly approve a fresh import before writing."
        )


def _reject_input_aliases(
    source: Path,
    profile: Path | None,
    manifest: Path | None,
    state: _StateFiles,
) -> None:
    checkpoint = state.checkpoint or adjacent_file(source, "checkpoint")
    nominal = state.nominal_checkpoint or adjacent_file(source, "nominal-checkpoint")
    # Only an option can name the decision file, which then would be replaced by a checkpoint.
    decisions = sidecar_path(source) if state.checkpoint or state.nominal_checkpoint else None
    files: tuple[tuple[Path | None, str, str | None], ...] = (
        (source, "the source of the deck", None),
        (profile, "the profile of the deck", None),
        (manifest, "the identity file of the deck", None),
        (checkpoint, "the verb checkpoint of the deck", "--checkpoint" if state.checkpoint else None),
        (nominal, "the nominal checkpoint of the deck", "--nominal-checkpoint" if state.nominal_checkpoint else None),
        (decisions, "the place for the recorded decisions of the deck", None),
    )
    for (first, what, option), (second, other, other_option) in combinations(files, 2):
        if first is None or second is None or not _same_path(first, second):
            continue
        distinct = "The input, profile, and state paths must be distinct, but"
        if option and other_option:
            raise NotedExportError(f"{distinct} {option} and {other_option} both name {second}. Name two files.")
        if named := option or other_option:
            path, is_what = (first, other) if option else (second, what)
            raise NotedExportError(
                f"{distinct} {path} is {is_what}. Name another file with {named}, or leave out the option."
            )
        raise NotedExportError(f"{distinct} {first} and {second} are one file. Name another file for one of them.")


def _same_path(first: Path, second: Path) -> bool:
    try:
        if first.resolve() == second.resolve():
            return True
        return first.exists() and second.exists() and os.path.samefile(first, second)
    except OSError:
        return False


def reject_input_as_manifest(manifest: Path | None, source: Path, profile: Path) -> None:
    """Refuse ``--manifest`` with an input, which would be called a damaged identity file."""
    for name, path in (("profile", profile), ("source", source)):
        if manifest is not None and _same_path(manifest, path):
            raise NotedExportError(
                f"{manifest} is the {name}, not an identity file. Name the identity file of this CSV with --manifest, "
                "or leave out the option."
            )
    # One that cannot be opened is reported when it is read.
    with suppress(OutputRefused):
        if manifest is not None and (other := other_state(manifest, "identity")) is not None:
            raise NotedExportError(
                f"{manifest} {other}. Name the identity file of this CSV with --manifest, or leave out the option."
            )


def reject_other_manifest(manifest: Path) -> None:
    """Refuse ``--manifest`` with another kind of state before a run reads anything."""
    with refusals_noted(""):
        reject_other_state(manifest, "identity")


def reject_checkpoint_options(
    source: Path,
    profile: Path,
    manifest: Path | None,
    stream: Stream | None,
    checkpoint: Path | None,
    nominal_checkpoint: Path | None,
    *,
    approve_new_scope: bool,
    decisions_first: bool,
) -> None:
    """Refuse before a run reads the deck what it would refuse after that, with the same checks.

    ``nominal_checkpoint`` is given only if the run may replace it. One that does not fit only withholds the
    nominal CSV, so the run itself reports it. With ``decisions_first``, decisions lie at a wrong place, and the run
    names them before a verb checkpoint that does not fit.
    """
    scope = committed_scope(source, manifest)
    options: dict[CheckpointKind, Path | None] = {"checkpoint": checkpoint, "nominal-checkpoint": nominal_checkpoint}
    for kind, option in options.items():
        if option is None:
            continue
        refusal = None
        # Without a scope and its approval, the run stops at the scope and says how to approve it.
        if scope is not None or approve_new_scope:
            _, refusal = _find_checkpoint(kind, source, option, stream, scope, profile)
        if refusal is None:
            _reject_other_checkpoint(source, option, kind)
        elif kind == "checkpoint" and not decisions_first:
            raise refusal


def _reject_other_checkpoint(source: Path, path: Path, kind: CheckpointKind) -> None:
    """Refuse other state, except at the default place, where approving a fresh import replaces a wrong file."""
    if not _same_path(path, adjacent_file(source, kind)):
        with refusals_noted(""):
            reject_other_state(path, kind)


def _other_state(source: Path, option: Path, kind: CheckpointKind, stream: Stream | None) -> str | None:
    """What a file named as a checkpoint is instead, and the ways on; None if it can be one."""
    try:
        _reject_other_checkpoint(source, option, kind)
    except NotedExportError as error:
        own = "" if stream is None else f" to use the stream's own file {stream.file(kind)}"
        return f"{error}. Or leave out --{kind}{own}."
    return None


def _would_replace(output: Path, kept: Path) -> bool:
    return _same_path(output, kept) or same_place(output, kept)


def _validate_import_metadata(name: str, value: str) -> None:
    if encode_unsafe_controls(value, preserve_line_breaks=False) != value:
        raise PrincipalPartExportError(f"Configured {name} contains a control character.")


def _validate_regular_file_destination(label: str, destination: Path) -> None:
    if destination.exists() and not destination.is_file():
        raise NotedExportError(
            f"The {label} output path must be a regular file or not exist: {destination}. Move that away, or "
            "name another file."
        )


def _note_values(note: GeneratedNote) -> tuple[str, ...]:
    fields = dict(note.to_anki_fields())
    if tuple(fields) != GENERATED_NOTE_FIELD_NAMES:
        raise PrincipalPartExportError("Generated note fields do not match the authoritative note schema order.")
    return tuple(export_field_value(name, fields[name]) for name in CSV_EXPORT_FIELD_NAMES)


def export_field_value(name: str, value: str) -> str:
    """The text of a raw field value in the verb and nominal CSV files. Anki stores it in Unicode form NFC."""
    encoded = encode_unsafe_controls(value, preserve_line_breaks=name not in _HTML_ESCAPED_METADATA_FIELDS)
    return html.escape(encoded, quote=True) if name in _HTML_ESCAPED_METADATA_FIELDS else encoded


def is_stored_source(stored: Sequence[str], source: Sequence[str]) -> bool:
    """Whether a stored Source Scope and Source ID are the ones of this raw scope and ID.

    Anki's editor stores the quotes of a note that it has shown without their escape, so both spellings count.
    Do not unescape more: the raw IDs `a&amp;b` and `a&b` would then look the same.
    """
    names = ("Source Scope", "Source ID")
    exported = [export_field_value(name, value) for name, value in zip(names, source, strict=True)]
    return [plain_quotes(value) for value in stored] == [plain_quotes(value) for value in exported]


def plain_quotes(value: str) -> str:
    return value.replace("&quot;", '"').replace("&#x27;", "'")


_HTML_ESCAPED_METADATA_FIELDS = frozenset(
    {
        "LatinitasID",
        "Source ID",
        "Source Scope",
        "Source Kind",
        "Source Location",
        "Source Path",
        "Note Schema",
        "Generator",
        "Profile",
    }
)


def _stage_bytes(destination: Path, payload: bytes) -> Path:
    temporary_name: str | None = None
    descriptor = -1
    keep_temporary = False
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
        )
        with os.fdopen(descriptor, "wb") as output:
            descriptor = -1
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        keep_temporary = True
        return Path(temporary_name)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if not keep_temporary and temporary_name is not None:
            with suppress(FileNotFoundError):
                os.unlink(temporary_name)


def _prepare_backup_slot(destination: Path) -> Path | None:
    if not destination.exists():
        return None
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.backup.",
        suffix=".tmp",
        dir=destination.parent,
    )
    os.close(descriptor)
    os.unlink(temporary_name)
    return Path(temporary_name)


def _recovery_failure_message(
    affected_destinations: tuple[str, ...], retained_backups: tuple[str, ...], destinations: tuple[str, ...]
) -> str:
    recovery_details = []
    if affected_destinations:
        recovery_details.append("Recovery is required")
    if retained_backups:
        recovery_details.append("backups were retained")
    if affected_destinations:
        recovery_details.append("affected destinations to check: " + ", ".join(affected_destinations))
    if retained_backups:
        recovery_details.append("backup locations: " + ", ".join(retained_backups))
    if recovery_details:
        return (
            "The output, identity state, and card-evidence checkpoint could not be committed safely. "
            + ("; ".join(recovery_details))
            + "."
        )
    return (
        "No output or committed state was changed because the output, identity state, and card-evidence "
        "checkpoint could not be committed safely. Check that these files can be written: "
        + ", ".join(destinations)
        + "."
    )


def _restore_after_failed_commit(destination: Path, backup: Path | None, existed_before: bool) -> bool:
    try:
        if backup is not None:
            if not backup.exists():
                return True
            if destination.exists():
                destination.unlink()
            os.replace(backup, destination)
        elif not existed_before and destination.exists():
            destination.unlink()
    except OSError:
        return False
    return True


def _remove_temporary_path(path: Path | None) -> None:
    if path is not None:
        with suppress(FileNotFoundError):
            path.unlink()


__all__ = [
    "NominalExportState",
    "PrincipalPartExportError",
    "PrincipalPartExportResult",
    "checkpoint_advice",
    "lacks_decisions",
    "lost_decisions_advice",
    "misplaced_decisions",
    "default_nominal_output",
    "committed_scope",
    "deterministic_csv_bytes",
    "export_field_value",
    "is_stored_source",
    "nominal_csv_bytes",
    "prepare_principal_part_export",
    "decision_files",
    "deck_files",
    "protected_files",
    "refusals_noted",
    "reject_protected",
    "reject_checkpoint_options",
    "reject_input_as_manifest",
    "reject_other_manifest",
    "reject_run_outputs",
    "scope_advice",
    "stream_of",
    "write_principal_part_csv",
]
