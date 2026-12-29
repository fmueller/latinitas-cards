"""Offline managed review, CSV handoff and observed-result reconciliation."""

import json
import sqlite3
from pathlib import Path
from typing import Annotated, Any

import typer

from ..card_additions import (
    approval_summary,
    conflict_summary,
    emission_summary,
    observation_summary,
    plan_summary,
    source_field_summary,
)
from ..destination_capture import capture_backup, save_adoption
from ..destination_state import (
    BoundDestination,
    DestinationSnapshot,
    _object,
    adopt,
    load_state,
    open_plan_advice,
    read_snapshot,
    review_reconciliation,
    save_state,
)
from ..managed_application import emit_updates, missing_target_deck, observe_updates
from ..managed_layouts import captured_backs
from ..managed_plans import approve_plan, compose_plan
from ..nominal_cards import NOMINAL_LAYOUT
from ..profile_setup import encode_unsafe_controls
from ..state_files import reject_state

app = typer.Typer(help="Review managed plans, emit approved CSV, and reconcile offline GUI import results.")
InputPath = Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)]


def _load(path: Path) -> dict[str, Any]:
    return _object(json.loads(path.read_text(encoding="utf-8")))


def _error(exc: Exception) -> None:
    typer.echo(f"Managed error: {encode_unsafe_controls(str(exc), preserve_line_breaks=False)}", err=True)
    raise typer.Exit(1) from exc


def _summarize(lines: list[str]) -> None:
    """Explain new cards on stderr; stdout stays the JSON that the next command reads."""
    for line in lines:
        typer.echo(line, err=True)


@app.command("capture")
def capture(
    backup: InputPath,
    selection: Annotated[
        Path,
        typer.Option(
            exists=True,
            dir_okay=False,
            help="Whole-set immutable membership and operator destination/profile/note_type_id JSON.",
        ),
    ],
    closed_backup: Annotated[
        bool, typer.Option(help="Attest this is a closed checkpointed backup copy, never a live collection.")
    ] = False,
    interval_confirmed: Annotated[
        bool, typer.Option(help="Attest fresh complete backup and no edits/reviews/sync on any device since backup.")
    ] = False,
) -> None:
    """Print a validated version-1 snapshot; read SQLite only, never open Anki."""
    try:
        snapshot = capture_backup(
            backup, _load(selection), closed_backup=closed_backup, interval_confirmed=interval_confirmed
        )
        typer.echo(json.dumps(snapshot.payload, ensure_ascii=False))
        backs = captured_backs(snapshot.payload["schema"])
        if backs is not None:
            typer.echo(f"Card backs: {backs}", err=True)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, sqlite3.Error) as exc:
        _error(exc)


@app.command("adopt")
def first_adoption(
    snapshot: InputPath,
    ownership: Annotated[
        Path,
        typer.Option(
            exists=True, dir_okay=False, help="Explicit ownership map keyed by every observed portable identity."
        ),
    ],
    review: Annotated[str, typer.Option(help="Explicit per-note ownership review record; NOT apply approval.")],
    state: Annotated[Path, typer.Option(help="NEW applied-baseline journal; existing files are never replaced.")],
) -> None:
    """Record observed values and reviewed origins, never adopt by visible text."""
    try:
        reject_state(state)
        observed = DestinationSnapshot(json.dumps(_load(snapshot)))
        save_adoption(state, adopt(observed, _load(ownership), review))
        typer.echo(json.dumps({"status": "adopted", "version": 1, "requires": "plan and separate apply approval"}))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        _error(exc)


@app.command("plan")
def review_plan(request: InputPath) -> None:
    """Read binding, snapshot, baseline, proposals and effective_profile from JSON."""
    try:
        data = _load(request)
        binding = _object(data["binding"])
        snapshot = read_snapshot(data["snapshot"], BoundDestination(**binding))
        result = compose_plan(snapshot, data.get("baseline"), data["proposals"], data["effective_profile"])
        typer.echo(json.dumps(result))
        if "card_backs" in result:
            captured, wanted = result["card_backs"]["captured"], result["card_backs"]["profile"]
            nominal = result["binding"]["schema"]["version"] == NOMINAL_LAYOUT
            count, guide = ("19", "docs/nominal-cards.md") if nominal else ("ten", "docs/reference-note-type.md")
            unknown = ", which cannot be compared" if captured == "custom" else ""
            typer.echo(
                f"Card backs: {captured}{unknown}; the profile asks for {wanted}. Content updates still work. "
                f"To change the backs, finish this plan first, then replace all {count} in Anki by hand ({guide}).",
                err=True,
            )
        if (baseline := data.get("baseline")) is not None and (advice := open_plan_advice(baseline)):
            typer.echo(f"Before you approve anything: {encode_unsafe_controls(advice)}.", err=True)
        if (missing := missing_target_deck(snapshot, result["effective_profile"])) is not None:
            notice = encode_unsafe_controls(missing, preserve_line_breaks=False)
            typer.echo(f"Before you approve anything: {notice}.", err=True)
        _summarize([*source_field_summary(result), *conflict_summary(result), *plan_summary(result)])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        _error(exc)


@app.command("approve")
def approve(
    plan: InputPath,
    review: Annotated[str, typer.Option(help="Explicit apply-review record, not generation/profile approval.")],
    operation: Annotated[list[str] | None, typer.Option(help="Exact operation ID; repeat to select a subset.")] = None,
) -> None:
    """Emit an operation-bound approval receipt, not a CSV or application."""
    try:
        approval = approve_plan(_load(plan), operation or [], review)
        typer.echo(json.dumps(approval))
        _summarize(approval_summary(approval))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        _error(exc)


@app.command("emit")
def emit(
    request: InputPath,
    state: Annotated[Path, typer.Option(help="Atomic applied-baseline journal.")],
    output: Annotated[Path, typer.Option(help="New CSV artifact; never proof of import.")],
) -> None:
    """Emit offline CSV for manual native import, then observe the result.

    Backup recoverability, freshness and no edits/reviews/sync through observation
    are operator attestations. A nonempty backup/hash is not restoration proof;
    no snapshot age bound or collection lock is enforced.
    """
    try:
        reject_state(output)
        data = _load(request)
        snapshot = read_snapshot(data["snapshot"], BoundDestination(**_object(data["binding"])))
        result = emit_updates(
            data["plan"],
            data["approval"],
            snapshot,
            state,
            Path(data["backup"]),
            data["recovery"],
            output,
            data["note_type"],
            data["deck"],
        )
        typer.echo(json.dumps(result))
        _summarize(emission_summary(load_state(state)["plans"][result["plan_id"]], result["emission"]))
        if result["failed"] or result["emission"]["status"] == "unknown":
            raise typer.Exit(1)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        _error(exc)


@app.command("observe")
def observe_result(
    request: InputPath,
    state: Annotated[Path, typer.Option(help="Atomic applied-baseline journal.")],
    interval_confirmed: Annotated[
        bool, typer.Option(help="Attest fresh snapshot/no intervening edits through import.")
    ] = False,
) -> None:
    """Validate observed snapshot (or null/no import) before baseline advancement."""
    try:
        data = _load(request)
        snapshot = (
            read_snapshot(data["snapshot"], BoundDestination(**_object(data["binding"])))
            if data["snapshot"] is not None
            else None
        )
        result = observe_updates(
            state, data["plan_id"], snapshot, data["report"], interval_confirmed=interval_confirmed
        )
        typer.echo(json.dumps(result))
        _summarize(observation_summary(load_state(state), result["plan_id"]))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        _error(exc)


@app.command("reconcile")
def reconcile_result(
    request: InputPath, state: Annotated[Path, typer.Option(help="Applied-baseline journal.")]
) -> None:
    """Explicitly review current ownership after partial import or backup restoration.

    Abandons pending effects; new writes require a new plan and selected approval.
    """
    try:
        data = _load(request)
        snapshot = read_snapshot(data["snapshot"], BoundDestination(**_object(data["binding"])))
        result = review_reconciliation(load_state(state), snapshot, data["ownership"], data["review"])
        save_state(state, result)
        typer.echo(
            json.dumps({"status": "reconciled", "version": result["version"], "requires": "replan and renew approval"})
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        _error(exc)
