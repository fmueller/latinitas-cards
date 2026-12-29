"""Non-interactive claim review and offline card inspection."""

from __future__ import annotations

import json
import os
import shlex
import sys
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Annotated, Any

import typer

from ..atomic_io import atomic_replace
from ..cited_morphology import ANALYZER
from ..claim_archive import ListedEntry, archive_entries, input_digests, list_entries, unavailable_reference
from ..claim_sidecar import HeldWriter, claim_report, decisions_lock, load_sidecar, record_batch, sidecar_path
from ..cli_contract import ContractError
from ..corpus_claims import corpus_claim_report, record_corpus_batch
from ..phrase_inputs import load_inputs
from ..phrase_review import phrase_workspace
from ..preview_export import (
    PrincipalPartExportResult,
    commit_csv_artifacts,
    committed_scope,
    deck_files,
    prepare_principal_part_export,
    reject_protected,
    scope_advice,
    stream_of,
)
from ..profile import load_profile
from ..profile_setup import safe_source_value
from ..review_adapters import ReviewState, principal_review, readings, refuse_contested, with_hidden_entries
from ..review_inspection import inspect_artifact, inspect_workspace, workspace
from ..review_sheet import SheetNote, import_sheet, sheet_bytes, sheet_fingerprints, sheet_notes
from ..source_streams import LINE_BREAK, Stream, StreamError, changed_meanwhile, held_stream, in_one_line

app = typer.Typer(help="List, individually attest and inspect claims; not destination/export approval.")
JsonOption = Annotated[bool, typer.Option("--json", help="Machine-readable output and item diagnostics.")]
DeckProfileOption = Annotated[Path, typer.Option("--profile", help="Confirmed deck profile of the source.")]


def _emit(report: dict[str, object], machine: bool, *, err: bool = False) -> None:
    if machine:
        typer.echo(json.dumps(report, indent=2), err=err)
    else:
        for key, value in report.items():
            typer.echo(f"{key}:")
            # JSON escaping keeps terminal controls inert without hiding later items/fingerprints.
            typer.echo(json.dumps(value, indent=2, ensure_ascii=True))


def _plain(text: str, field_name: str = "stream", limit: int = 4096) -> str:
    """Text for people: the commands in it can be pasted, and it cannot control the terminal."""
    # Names can hold characters that the encoding of the output does not have.
    encoding = sys.stdout.encoding or "utf-8"
    return safe_source_value(text, field_name, limit=limit).encode(encoding, "backslashreplace").decode(encoding)


def _plain_lines(text: str) -> str:
    """``_plain`` for a message that has a line for each situation."""
    return "\n- ".join(map(_plain, text.split(LINE_BREAK)))


class _ScopeUnconfirmed(ValueError):
    """The notes of a CSV have no IDs, so a command has no claims to work on."""

    code = "source_scope_unconfirmed"

    def __init__(self, result: PrincipalPartExportResult) -> None:
        super().__init__(scope_advice(result, "claims"))


def _error(error: Exception, machine: bool, *, exit_code: int = 1) -> None:
    if isinstance(error, StreamError) and not machine:
        typer.echo(f"Error: {_plain_lines(str(error))}")
        raise typer.Exit(exit_code)
    code = getattr(error, "code", "invalid")
    _emit({"diagnostics": [{"code": code, "item": None, "message": in_one_line(str(error))}]}, machine)
    raise typer.Exit(exit_code)


def _corpus_state(
    source: Path,
    annotations: Path,
    profile: Path | None,
    phrase_input: bool,
    selections: Path | None,
    recipes: Path | None,
    artifact: Path | None = None,
) -> dict[str, object]:
    _validate_corpus_options(profile, phrase_input, selections, recipes, artifact)
    return corpus_claim_report(source, annotations)


def _validate_corpus_options(
    profile: Path | None,
    phrase_input: bool,
    selections: Path | None,
    recipes: Path | None,
    artifact: Path | None = None,
) -> None:
    if profile is not None or phrase_input or selections is not None or recipes is not None or artifact is not None:
        raise ValueError("--annotations cannot be combined with deck/profile/phrase/artifact options")


def _state(
    source: Path, profile: Path | None, phrase_input: bool, selections: Path | None, recipes: Path | None
) -> ReviewState:
    if selections is not None or recipes is not None:
        if selections is None or recipes is None or profile is not None or phrase_input:
            raise ValueError("phrase exercises require --selections and --recipes, without --profile/--phrase-input")
        return phrase_workspace(source, selections, recipes)[1].state
    if phrase_input:
        if profile is not None:
            raise ValueError("phrase inputs name their confirmed profile; do not combine --phrase-input and --profile")
        return load_inputs(source).state
    return workspace(source, profile).state


def _stale(state: ReviewState) -> dict[str, object]:
    """The stale entries, which block nothing but are still reported."""
    return {"stale_rejections": state.stale_rejections} | state.stale_report()


def _listing(entries: Sequence[ListedEntry], states: Sequence[ReviewState]) -> dict[str, object]:
    rejections = sum(entry.why == "stale" and entry.status == "withheld" for entry in entries)
    report: dict[str, object] = {"entries": [asdict(entry) for entry in entries], "stale_rejections": rejections}
    if (cause := unavailable_reference(entries, states)) is not None:
        report["reference_unavailable"] = cause
    return report


def _listed_rejections(result: PrincipalPartExportResult, state: ReviewState) -> int:
    """How many rejections ``archive-stale`` would list; the others are about notes that a setting leaves out."""
    if not state.stale_rejections:
        return 0
    decisions = load_sidecar(result.decisions_path).decisions
    hidden = with_hidden_entries(result, state).hidden or ()
    return state.stale_rejections - sum(decisions[i].decision.status == "withheld" for i in hidden)


@contextmanager
def _held(source: Path, profile: Path) -> Iterator[Stream | None]:
    """Hold the locks of the source stream, or of the decision file: which claims a deck has depends on that file."""
    saved = load_profile(profile)
    with (
        held_stream(lambda: stream_of(source, saved, profile)) as stream,
        # A missing source gets no lock file.
        decisions_lock(sidecar_path(source)) if stream is None and source.is_file() else nullcontext(),
    ):
        yield stream


def _writer(stream: Stream | None, result: PrincipalPartExportResult) -> HeldWriter:
    if result.stream != stream:
        raise changed_meanwhile(f"The stream of {result.source_path}")
    return partial(atomic_replace, result.decisions_path) if stream is None else stream.write_decisions


def _deck(source: Path, profile: Path) -> PrincipalPartExportResult:
    """Read a deck without its decisions; claims have no identity before the source scope is confirmed."""
    result = prepare_principal_part_export(
        source, load_profile(profile), profile_path=profile, read_review_sidecar=False, require_checkpoint=False
    )
    if result.scope_pending:
        raise _ScopeUnconfirmed(result)
    return result


_NO_TRANSLATIONS = (
    "Translations are never suggested, because the references contain no translations of single Latin forms."
)
_NO_NOMINALS = "Nouns and adjectives get no suggestions, because the rule covers verbs only."
# The most verbs without a suggestion that the text report names; --json names all of them.
_NAMED = 20


def _suggestions(state: ReviewState, notes: Mapping[str, SheetNote], stale_rejections: int) -> dict[str, Any]:
    """How many open claims have a cited suggestion, and why the open splits and explanations of others have none."""
    undecided = [bound for bound in state.claims if bound.decision is None]
    suggested = Counter(bound.claim.kind for bound in undecided if bound.claim.analyzer == ANALYZER)
    empty = {
        bound.identity
        for bound in undecided
        if bound.claim.kind in ("segmentation", "explanation") and not bound.claim.supported
    }
    return {
        "suggested": {kind: suggested[kind] for kind in ("segmentation", "explanation")},
        "without_suggestion": [
            {**asdict(notes[identity]), **asdict(reason)}
            for identity, reason in state.unsuggested.items()
            if identity in empty
        ],
        "translations": _NO_TRANSLATIONS,
        **({"stale_rejections": stale_rejections} if stale_rejections else {}),
        **({"reference_unavailable": state.unavailable} if state.unavailable else {}),
    }


def _explain_suggestions(report: dict[str, Any], source: Path, profile: Path) -> None:
    splits, explanations = report["suggested"].values()
    without = report["without_suggestion"]
    lines = []
    if splits or explanations:
        lines.append(
            f"Suggested from the references: {splits} splits, {explanations} explanations. Accept or reject each one."
        )
    if without:
        lines.append(f"Verbs without a suggestion, or with only some: {len(without)}")
        lines += (
            f"  {each['location']}, {each['lemma']} ({each['code']}): {each['message']}" for each in without[:_NAMED]
        )
        if len(without) > _NAMED:
            lines.append(f"  and {len(without) - _NAMED} more; --json lists all of them")
    if "stale_rejections" in report:
        count = report["stale_rejections"]
        lines.append(f"Stored rejections that no longer count: {count}. They can be about claims in this sheet.")
    if "reference_unavailable" in report:
        lines.append(report["reference_unavailable"])
    elif "stale_rejections" in report or any(each["code"] == "earlier_decision" for each in without):
        command = ("uv", "run", "latinitas-cards", "claims", "archive-stale", str(source), "--profile", str(profile))
        lines.append(f"List the decisions that no longer count: {shlex.join(command)}")
    if "nominals" in report:
        lines.append(report["nominals"])
    for line in (*lines, report["translations"]):
        typer.echo(_plain(line))


@app.command(name="list")
def list_claims(
    source: Path,
    profile: Path | None = None,
    annotations: Path | None = None,
    phrase_input: bool = False,
    selections: Path | None = None,
    recipes: Path | None = None,
    machine: JsonOption = False,
) -> None:
    """List principal-part, contextual, or --phrase-input file claims."""
    try:
        if annotations is not None:
            _emit(_corpus_state(source, annotations, profile, phrase_input, selections, recipes), machine)
            return
        state = _state(source, profile, phrase_input, selections, recipes)
        _emit(
            {
                "claims": [claim_report(b) for b in state.claims],
                "diagnostics": [asdict(d) for d in state.diagnostics],
                "stale_rejections": state.stale_rejections,
            },
            machine,
        )
    except (OSError, ValueError, ContractError) as error:
        _error(error, machine)


@app.command()
def record(
    source: Path,
    profile: Path | None = None,
    annotations: Path | None = None,
    batch: Path | None = None,
    fingerprint: str | None = None,
    status: str | None = None,
    reviewer: str | None = None,
    reason: str | None = None,
    value: str | None = None,
    evidence: Path | None = None,
    selected_sense: str | None = None,
    phrase_input: bool = False,
    selections: Path | None = None,
    recipes: Path | None = None,
    machine: JsonOption = False,
) -> None:
    """Record one fingerprint or an explicit JSON array; no approve-all path."""
    try:
        if annotations is not None:
            if value is not None or evidence is not None or selected_sense is not None:
                _error(
                    ValueError("corpus decisions cannot author values, evidence or selected senses"),
                    machine,
                    exit_code=3,
                )
            _validate_corpus_options(profile, phrase_input, selections, recipes)
        if batch is not None:
            if any(v is not None for v in (fingerprint, status, reviewer, reason, value, evidence, selected_sense)):
                raise ValueError("batch and single-decision options cannot be combined")
            items = json.loads(batch.read_text(encoding="utf-8"))
            if not isinstance(items, list) or not items:
                raise ValueError("batch must be a nonempty JSON array of individual decisions")
        else:
            item = {"fingerprint": fingerprint, "status": status, "reviewer": reviewer, "reason": reason}
            if value is not None:
                item["value"] = value
            if evidence is not None:
                item["evidence"] = json.loads(evidence.read_text(encoding="utf-8"))
            if selected_sense is not None:
                item["selected_sense"] = selected_sense
            items = [item]
        report: dict[str, object] = {}
        if annotations is not None:
            diagnostics = record_corpus_batch(source, annotations, items)
        elif profile is not None and not phrase_input and selections is None and recipes is None:
            with _held(source, profile) as stream:
                work = workspace(source, profile)
                if work.principal is None:
                    raise ValueError("the deck cannot be read")
                if work.principal.scope_pending:
                    raise _ScopeUnconfirmed(work.principal)
                diagnostics = refuse_contested(work.state, items) or record_batch(
                    work.principal.decisions_path,
                    work.state.bases,
                    items,
                    work.state.refused,
                    held=_writer(stream, work.principal),
                )
            report |= _stale(work.state)
        else:
            state = _state(source, profile, phrase_input, selections, recipes)
            path = sidecar_path(recipes if recipes is not None else source)
            diagnostics = record_batch(path, state.bases, items, state.refused)
            report |= _stale(state)
        _emit(
            {
                "diagnostics": [asdict(d) for d in diagnostics],
                "recorded": len(items) if not diagnostics else 0,
                **report,
            },
            machine,
        )
        if diagnostics:
            raise typer.Exit(1)
    except (OSError, ValueError, ContractError) as error:
        _error(error, machine)


@app.command(name="export-review")
def export_review(
    source: Path,
    profile: DeckProfileOption,
    out: Annotated[Path, typer.Option(help="New CSV file for the review sheet.")],
    decided: Annotated[bool, typer.Option("--all", help="Also write claims that already have a decision.")] = False,
    machine: JsonOption = False,
) -> None:
    """Write the open claims of a deck as a CSV review sheet with empty decision cells."""
    try:
        reject_protected(out, deck_files(source, profile))
        exists = "The output already exists and may hold decisions; choose a new path"
        if os.path.lexists(out):
            raise ValueError(exists)
        result = _deck(source, profile)
        state, notes = principal_review(result), sheet_notes(result)
        data, rows = sheet_bytes(state.claims, notes, decided=decided)
        try:
            commit_csv_artifacts(((out, data),), create_only=True)
        except FileExistsError as error:
            raise ValueError(exists) from error
        suggestions = (
            _suggestions(state, notes, _listed_rejections(result, state))
            if result.generation.notes or state.unavailable
            else {}
        )
        if suggestions and result.generation.nominal_notes:
            suggestions["nominals"] = _NO_NOMINALS
        _emit({"diagnostics": [], "exported": rows, **(suggestions if machine else {})}, machine)
        if suggestions and not machine:
            _explain_suggestions(suggestions, source, profile)
    except (OSError, ValueError, ContractError) as error:
        _error(error, machine)


@app.command(name="import-review")
def import_review(
    source: Path,
    profile: DeckProfileOption,
    sheet: Annotated[Path, typer.Option(help="Review sheet with accept or reject in its decision cells.")],
    machine: JsonOption = False,
) -> None:
    """Record every decision of a review sheet, or none if any row has a problem; empty decisions stay open."""
    try:
        data = sheet.read_bytes()
        with _held(source, profile) as stream:
            result = _deck(source, profile)
            state = principal_review(result, shown=sheet_fingerprints(data))
            imported = import_sheet(
                result.decisions_path,
                state.bases,
                state.refused,
                sheet_notes(result),
                data,
                held=_writer(stream, result),
            )
        _emit(
            {
                "diagnostics": [asdict(problem) for problem in imported.problems],
                "recorded": imported.accepted + imported.rejected,
                "accepted": imported.accepted,
                "rejected": imported.rejected,
                "blank": imported.blank,
                **_stale(state),
            },
            machine,
        )
        if imported.problems:
            raise typer.Exit(1)
    except (OSError, ValueError, ContractError) as error:
        _error(error, machine)


@app.command(name="archive-stale")
def archive_stale(
    source: Path,
    profile: DeckProfileOption,
    every_stale: Annotated[
        bool, typer.Option("--all", help="Archive every stale entry except rejections, which stay in place.")
    ] = False,
    entry: Annotated[
        list[str] | None, typer.Option(help="Digest of one listed entry to archive, also a rejection; repeatable.")
    ] = None,
    machine: JsonOption = False,
) -> None:
    """List stale and duplicate deck decisions, and archive those you choose; archived ones never count again."""
    try:
        if every_stale and entry:
            raise ValueError("Use either --all or --entry")
        # An identity file that cannot be read is reported with a next step, as by the other commands.
        committed_scope(source)
        inputs = input_digests((source, profile, Path(f"{source}.latinitas.json")))
        if not every_stale and not entry:
            result = _deck(source, profile)
            states = readings(result)
            _emit(_listing(list_entries(load_sidecar(result.decisions_path), states), states), machine)
            return

        def announce(entries: Sequence[ListedEntry]) -> None:
            # Standard output holds one JSON document, which repeats the list and says what was archived.
            _emit(_listing(entries, states), machine, err=machine)

        with _held(source, profile) as stream:
            result = _deck(source, profile)
            states = readings(result)
            done = archive_entries(
                result.decisions_path,
                states,
                inputs=inputs,
                every_stale=every_stale,
                named=entry or (),
                announce=announce,
                held=_writer(stream, result),
            )
        report = _listing(done.listed, states) if machine else {}
        previous = done.previous_file and done.previous_file.model_dump()
        _emit({**report, "archived": [i.entry_sha256 for i in done.entries], "previous_file": previous}, machine)
    except (OSError, ValueError, ContractError) as error:
        _error(error, machine)


@app.command(name="inspect")
def inspect_cards(
    source: Path,
    profile: Path | None = None,
    annotations: Path | None = None,
    artifact: Path | None = None,
    selections: Path | None = None,
    recipes: Path | None = None,
    check: bool = False,
    machine: JsonOption = False,
) -> None:
    """Inspect rendered fields and backing claims; --check fails closed on drift."""
    try:
        if annotations is not None:
            report = _corpus_state(source, annotations, profile, False, selections, recipes, artifact)
        elif selections is not None or recipes is not None:
            if selections is None or recipes is None or profile is not None:
                raise ValueError("phrase inspection requires --selections and --recipes, without --profile")
            report = inspect_workspace(phrase_workspace(source, selections, recipes)[1], artifact)
        elif profile is None and artifact is None and source.suffix.lower() in {".csv", ".apkg", ".colpkg"}:
            report = inspect_artifact(source)
        else:
            report = inspect_workspace(workspace(source, profile), artifact)
        _emit(report, machine)
        if check and report["diagnostics"]:
            raise typer.Exit(1)
    except (OSError, ValueError, ContractError) as error:
        _error(error, machine)
