"""Mandates for delegated agent review; no command contacts a model or changes Anki."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Annotated

import typer

from .. import interaction
from ..delegated_authored import reauthorize as reauthorize_authored
from ..delegated_pipeline import reauthorize, require_stored
from ..delegated_rules import mandate_code, mandate_family
from ..delegation_records import DelegationError, Mandate, Revocation, instant
from ..delegation_store import DelegationStore, default_directory, load_store, locked, read_scope, utc_now
from ..source_streams import reject_streams
from .claims import JsonOption, _emit, _error

app = typer.Typer(
    help="Ask agents to review cards within a named scope. Names and mandates are self-asserted, not proven."
)
DirectoryOption = Annotated[Path | None, typer.Option("--delegation", help="Delegation directory.")]
ProfileOption = Annotated[
    Path | None, typer.Option("--profile", help="Pipeline profile; selects the default next to it.")
]
InputOption = Annotated[Path | None, typer.Option("--input", help="Authored file; selects the default next to it.")]
ConfirmOption = Annotated[
    bool, typer.Option("--confirm-statement", help="Confirm the printed scope and statement without a prompt.")
]


def _directory(delegation: Path | None, profile: Path | None, source: Path | None) -> Path:
    if sum(option is not None for option in (delegation, profile, source)) != 1:
        raise ValueError("choose exactly one of --delegation, --profile or --input")
    return delegation if delegation is not None else default_directory(profile or source or Path())


def _confirm(mandate: Mandate, confirmed: bool) -> None:
    """Show what the person states; standard error keeps the JSON result separate."""
    scope = json.dumps([entry.model_dump(mode="json") for entry in mandate.scope], indent=2)
    typer.echo(f"Scope:\n{scope}\nExpires: {mandate.expires_at or 'never'}\nStatement: {mandate.statement}", err=True)
    if confirmed:
        return
    if interaction._is_interactive():
        if not typer.confirm("Do you make this statement?", default=False, err=True):
            raise ValueError("cancelled: no mandate was written")
    else:
        raise interaction.prompt_required("--confirm-statement")


def _check_expiry(value: str | None) -> str | None:
    if value is not None:
        instant(value)
    return value


def _find(store: DelegationStore, mandate_id: str) -> Mandate:
    mandate = store.mandates.get(mandate_id)
    if mandate is None:
        raise DelegationError("mandate_missing", f"{mandate_id} is not in {store.directory}")
    return mandate


def _saved(path: Path, mandate: Mandate, directory: Path) -> dict[str, object]:
    return {
        "mandate": mandate.model_dump(mode="json"),
        "path": str(path),
        "directory": str(directory),
        "identity": "self-asserted",
    }


@app.command(name="create")
def create_command(
    project: Annotated[str, typer.Option("--project")],
    commissioned_by: Annotated[str, typer.Option("--commissioned-by")],
    reference: Annotated[str, typer.Option("--reference", help="Where you gave this order, such as a message.")],
    scope: Annotated[Path, typer.Option("--scope", help="JSON array of scope entries.")],
    expires_at: Annotated[
        str | None, typer.Option("--expires-at", help="UTC time, such as 2027-01-31T00:00:00Z.")
    ] = None,
    delegation: DirectoryOption = None,
    profile: ProfileOption = None,
    source: InputOption = None,
    confirm_statement: ConfirmOption = False,
    machine: JsonOption = False,
) -> None:
    """Ask agents to review every card in this scope. Only the named person may confirm the statement."""
    try:
        directory = _directory(delegation, profile, source)
        reject_streams(directory=directory)
        mandate = Mandate.create(
            project=project,
            commissioned_by=commissioned_by,
            mandate_reference=reference,
            scope=read_scope(scope.read_bytes()),
            previous_mandate_id=None,
            expires_at=_check_expiry(expires_at),
            created_at=utc_now(),
        )
        _confirm(mandate, confirm_statement)
        with locked(directory):
            path = load_store(directory).save(mandate)
        _emit(_saved(path, mandate, directory), machine)
    except (OSError, ValueError) as error:
        _error(error, machine)


@app.command(name="extend")
def extend_command(
    mandate_id: Annotated[str, typer.Argument(metavar="MANDATE")],
    reference: Annotated[str, typer.Option("--reference")],
    scope: Annotated[Path | None, typer.Option("--scope", help="Replaces the old scope.")] = None,
    expires_at: Annotated[str | None, typer.Option("--expires-at", help="Replaces the old expiry.")] = None,
    no_expiry: Annotated[bool, typer.Option("--no-expiry")] = False,
    delegation: DirectoryOption = None,
    profile: ProfileOption = None,
    source: InputOption = None,
    confirm_statement: ConfirmOption = False,
    machine: JsonOption = False,
) -> None:
    """Replace the scope or expiry of a mandate with a new record; what you leave out stays."""
    try:
        directory = _directory(delegation, profile, source)
        if expires_at is not None and no_expiry:
            raise ValueError("choose --expires-at or --no-expiry, not both")
        entries = read_scope(scope.read_bytes()) if scope is not None else None
        _check_expiry(expires_at)

        def extension() -> tuple[DelegationStore, Mandate]:
            store = load_store(directory)
            store.require_intact()
            old = _find(store, mandate_id)
            code, newest = mandate_code(mandate_id, store.authority(utc_now()))
            if code in ("mandate_missing", "mandate_conflict", "mandate_extension_invalid", "mandate_revoked"):
                raise DelegationError(code, f"the chain of {mandate_id} cannot be extended")
            if newest is None or newest.mandate_id != mandate_id:
                name = newest.mandate_id if newest else "unknown"
                raise DelegationError("mandate_conflict", f"already extended; extend the newest mandate {name}")
            return store, Mandate.create(
                project=old.project,
                commissioned_by=old.commissioned_by,
                mandate_reference=reference,
                scope=entries or old.scope,
                previous_mandate_id=mandate_id,
                expires_at=None if no_expiry else expires_at or old.expires_at,
                created_at=utc_now(),
            )

        _confirm(extension()[1], confirm_statement)
        with locked(directory):
            # Another command can have extended or revoked the mandate while the prompt was open.
            store, mandate = extension()
            path = store.save(mandate)
        _emit(_saved(path, mandate, directory), machine)
    except (OSError, ValueError) as error:
        _error(error, machine)


@app.command(name="revoke")
def revoke_command(
    mandate_id: Annotated[str, typer.Argument(metavar="MANDATE")],
    revoked_by: Annotated[str, typer.Option("--revoked-by")],
    reason: Annotated[str, typer.Option("--reason")],
    delegation: DirectoryOption = None,
    profile: ProfileOption = None,
    source: InputOption = None,
    machine: JsonOption = False,
) -> None:
    """End a mandate and all its extensions for good. Installed cards do not change."""
    try:
        directory = _directory(delegation, profile, source)
        if not directory.exists():
            reject_streams(directory=directory)
        with locked(directory):
            store = load_store(directory)
            # A damaged mandate file must not prevent its revocation.
            if mandate_id not in {Path(name).stem for name in store.damaged}:
                _find(store, mandate_id)
            revocation = Revocation.create(
                mandate_id=mandate_id, revoked_by=revoked_by, reason=reason, revoked_at=utc_now()
            )
            path = store.save(revocation)
        _emit(
            {
                "revocation": revocation.model_dump(mode="json"),
                "path": str(path),
                "directory": str(directory),
                "requires": "A copy of this directory does not contain the revocation; revoke there too. "
                "Installed cards do not change: export, pipeline handoff and authored preview --delegated list the "
                "manual actions.",
            },
            machine,
        )
    except (OSError, ValueError) as error:
        _error(error, machine)


@app.command(name="show")
def show_command(
    mandate_id: Annotated[str | None, typer.Argument(metavar="[MANDATE]")] = None,
    delegation: DirectoryOption = None,
    profile: ProfileOption = None,
    source: InputOption = None,
    machine: JsonOption = False,
) -> None:
    """Print each chain of mandates, its state today and the directory that was read."""
    try:
        directory = _directory(delegation, profile, source)
        store = load_store(directory)
        if mandate_id is not None:
            _find(store, mandate_id)
        authority = store.authority(utc_now())
        families = {mandate_family(identity, store.mandates) for identity in store.mandates}
        chains = []
        for family in sorted(families, key=sorted):
            if mandate_id is not None and mandate_id not in family:
                continue
            code, newest = mandate_code(next(iter(family)), authority)
            members = sorted(
                (store.mandates[i] for i in family if i in store.mandates), key=lambda m: instant(m.created_at)
            )
            extended = Counter(m.previous_mandate_id for m in members)
            chains.append(
                {
                    "state": code or "active",
                    "newest_mandate_ids": [m.mandate_id for m in members if m.mandate_id not in extended],
                    "missing_mandate_ids": sorted(family - set(store.mandates)),
                    "expires_at": newest.expires_at if newest else None,
                    "scope": [e.model_dump(mode="json") for e in newest.scope] if newest else None,
                    "mandates": [m.model_dump(mode="json") for m in members],
                    "revocations": [r.model_dump(mode="json") for r in store.revocations if r.mandate_id in family],
                }
            )
        _emit(
            {
                "directory": str(directory),
                "chains": chains,
                "unreadable_files": list(store.damaged),
                "delegated_cards_withheld": bool(store.damaged),
                "identity": "self-asserted",
            },
            machine,
        )
    except (OSError, ValueError) as error:
        _error(error, machine)


@app.command(name="reauthorize")
def reauthorize_command(
    mandate: Annotated[str, typer.Option("--mandate", help="The new mandate; it may not belong to a revoked chain.")],
    run: Annotated[Path | None, typer.Option("--run")] = None,
    source: Annotated[Path | None, typer.Option("--input")] = None,
    namespace: Annotated[str | None, typer.Option("--namespace")] = None,
    profile: ProfileOption = None,
    delegation: DirectoryOption = None,
    machine: JsonOption = False,
) -> None:
    """After a revocation, reuse unchanged accepted reviews under a new mandate."""
    try:
        if (run is None) == (source is None) or (source is None) != (namespace is None):
            raise ValueError("choose --run, or --input with --namespace")
        if source is not None and namespace is not None:
            if profile is not None:
                raise ValueError("--profile belongs to --run; use --delegation with --input")
            result = reauthorize_authored(source, namespace, mandate_id=mandate, delegation=delegation)
        elif run is not None:
            result = reauthorize(run, mandate_id=mandate, profile_path=profile, delegation=delegation)
        _emit(result, machine)
        require_stored(result)
    except (OSError, ValueError) as error:
        _error(error, machine)
