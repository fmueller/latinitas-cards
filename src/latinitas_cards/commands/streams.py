"""Source streams: say which exports are one collection, and undo an interrupted write."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any
from uuid import uuid4

import typer
from typer.core import TyperCommand

from .. import interaction
from ..cli_contract import ContractError
from ..source_streams import ID_PREFIX, KINDS, Disposition, StateKind, StreamError, similar_streams
from ..stream_confirmation import (
    Choices,
    Plan,
    Request,
    apply_plan,
    compare_notes,
    list_streams,
    make_plan,
    recover_stream,
)
from .claims import JsonOption, _emit, _error, _plain

app = typer.Typer(
    help="Keep one checkpoint and one decision file for several exports of a collection. Only you can say that two "
    "files are the same collection; names in a stream are self-asserted."
)
ProfileOption = Annotated[Path, typer.Option("--profile", help="Deck profile of the streams.", exists=True)]
_UNLISTED = "unlisted"
_STATE_OPTIONS: dict[str, Disposition] = {
    "--adopt-state": "adopted",
    "--replace-state": "replaced",
    "--ignore-adjacent-state": "ignored",
}


class _StateFileOptions(TyperCommand):
    """Lets ``--adopt-state`` and its siblings take no file, one or several."""

    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:
        rewritten: list[str] = []
        rest = list(args)
        while rest:
            option = rest.pop(0)
            if option not in (*_STATE_OPTIONS, "--without-state"):
                rewritten.append(option)
                continue
            named = []
            while rest and rest[0] in KINDS:
                named.append(rest.pop(0))
            for name in named or [_UNLISTED]:
                rewritten += (option, name)
        return super().parse_args(ctx, rewritten)


def _kind(option: str, name: str) -> StateKind:
    for kind in KINDS:
        if name == kind:
            return kind
    raise ValueError(f"{option} takes checkpoint, nominal-checkpoint or claims")


def _choices(given: Mapping[str, Sequence[str]], without: Sequence[str]) -> Choices:
    general: Disposition | None = None
    named: dict[StateKind, Disposition] = {}
    for option, values in given.items():
        for name in values:
            choice = _STATE_OPTIONS[option]
            if name == _UNLISTED:
                if general not in (None, choice):
                    raise ValueError("Two options without a file contradict each other; name the files")
                general = choice
            elif named.setdefault(_kind(option, name), choice) != choice:
                raise ValueError(f"Two options name {name}; choose one")
    return Choices(general, named, frozenset(_kind("--without-state", name) for name in without))


def _show(request: Request, plan: Plan) -> None:
    """What the learner confirms; standard error keeps the JSON result separate."""
    lines = [
        f'{"New stream" if plan.stream is None else "Stream"} "{request.name}" in {plan.directory}',
        f"Input: {request.source}",
        f"Notes: {compare_notes(request, plan)}",
    ]
    lines += [f"State next to the input, {kind}: {effect}" for kind, effect in plan.effects.items()]
    if not plan.effects:
        lines.append("State next to the input: none")
    typer.echo("\n".join(map(_plain, (*lines, *plan.notices))), err=True)


def _ask_whether_separate(profile: Path, plan: Plan) -> None:
    advice = similar_streams(profile, plan.similar)
    if interaction._is_interactive():
        if not typer.confirm(f"{_plain(advice)} Is this file a separate collection?", default=False, err=True):
            raise ValueError("cancelled: nothing was written")
    else:
        raise StreamError(
            "stream_profile_missing",
            f"{advice} If this file really is another collection, add --separate-collection.",
        )


@app.command(name="confirm", cls=_StateFileOptions)
def confirm_command(
    source: Annotated[Path, typer.Option("--input", help="The exported file.", exists=True, dir_okay=False)],
    profile: ProfileOption,
    new: Annotated[str | None, typer.Option("--new", metavar="NAME", help="Start a stream with this file.")] = None,
    continue_: Annotated[
        str | None, typer.Option("--continue", metavar="NAME", help="Add this file to an existing stream.")
    ] = None,
    confirmed_by: Annotated[
        str | None, typer.Option("--confirmed-by", help="Your name for a --new stream; it is recorded, not checked.")
    ] = None,
    adopt_state: Annotated[
        list[str] | None,
        typer.Option(metavar="[FILE]...", help="Copy files next to the input; refused if the stream has others."),
    ] = None,
    replace_state: Annotated[
        list[str] | None,
        typer.Option(metavar="[FILE]...", help="Copy files next to the input, and keep replaced ones by hash."),
    ] = None,
    ignore_adjacent_state: Annotated[
        list[str] | None, typer.Option(metavar="[FILE]...", help="Record that files next to the input do not count.")
    ] = None,
    without_state: Annotated[
        list[str] | None,
        typer.Option(metavar="FILE...", help="Continue without a damaged or lost file of the stream."),
    ] = None,
    separate_collection: Annotated[
        bool, typer.Option("--separate-collection", help="This is not the collection of a missing profile.")
    ] = False,
    checkpoint: Annotated[
        Path | None, typer.Option("--checkpoint", help="Checkpoint that an earlier run wrote elsewhere.")
    ] = None,
    nominal_checkpoint: Annotated[
        Path | None,
        typer.Option("--nominal-checkpoint", help="Nominal checkpoint that an earlier run wrote elsewhere."),
    ] = None,
    manifest: Annotated[
        Path | None, typer.Option("--manifest", help="CSV identity file; defaults to <input>.latinitas.json.")
    ] = None,
    confirm: Annotated[bool, typer.Option("--confirm", help="Confirm what is shown without a prompt.")] = False,
    machine: JsonOption = False,
) -> None:
    """Record that a file belongs to one collection, and choose what happens to state files next to it.

    FILE is checkpoint, nominal-checkpoint or claims. Without FILE, an option covers every file that you
    have not chosen about yet. Files next to the input are never changed.
    """
    try:
        name = new if new is not None else continue_
        if name is None or (new is not None and continue_ is not None):
            raise ValueError("Choose --new NAME or --continue NAME")
        if not name.strip():
            raise ValueError("The stream needs a name")
        given = {
            "--adopt-state": adopt_state or (),
            "--replace-state": replace_state or (),
            "--ignore-adjacent-state": ignore_adjacent_state or (),
        }
        choices = _choices(given, without_state or ())
        paths: dict[StateKind, Path | None] = {"checkpoint": checkpoint, "nominal-checkpoint": nominal_checkpoint}
        if confirmed_by is None and new is not None:
            if interaction._is_interactive():
                confirmed_by = typer.prompt("Your name (recorded, not checked)", err=True)
            else:
                raise interaction.prompt_required("--confirmed-by")
        request = Request(
            source=source,
            profile_path=profile,
            name=name,
            new=new is not None,
            confirmed_by=(confirmed_by or "").strip() or "unnamed",
            stream_id=f"{ID_PREFIX}{uuid4().hex}",
            now=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            choices=choices,
            manifest_path=manifest,
            checkpoints={kind: path for kind, path in paths.items() if path is not None},
        )
        plan = make_plan(request)
        if plan.similar and not separate_collection:
            _ask_whether_separate(profile, plan)
        if plan.changes_anything:
            _show(request, plan)
            if not confirm:
                if interaction._is_interactive():
                    if not typer.confirm("Record this?", default=False, err=True):
                        raise ValueError("cancelled: nothing was written")
                else:
                    raise interaction.prompt_required("--confirm")
            apply_plan(request, plan)
        else:
            # JSON escaping would break the commands in these texts.
            for notice in plan.notices:
                typer.echo(_plain(notice), err=True)
        _emit(
            {
                "status": "confirmed" if plan.changes_anything else "unchanged",
                "stream_id": plan.record.stream_id,
                "name": plan.record.name,
                "directory": str(plan.directory),
                "state": dict(plan.effects),
                "without_state": sorted(choices.without),
                "notices": list(plan.notices),
            },
            machine,
        )
    except (OSError, ValueError, ContractError) as error:
        _error(error, machine)


@app.command(name="list")
def list_command(profile: ProfileOption, machine: JsonOption = False) -> None:
    """Show the streams of a profile, their confirmed files and the state of each stored file."""
    try:
        streams, orphans = list_streams(profile)
        # JSON escaping would break the commands in these texts.
        steps = [] if machine else [str(stream.pop("next_step")) for stream in streams if "next_step" in stream]
        _emit({"streams": streams, "directories_without_profile": orphans}, machine)
        for step in steps:
            typer.echo(f"Next step: {_plain(step)}")
        if any(stream["problem"] for stream in streams):
            raise typer.Exit(1)
    except (OSError, ValueError) as error:
        _error(error, machine)


@app.command(name="recover")
def recover_command(
    profile: ProfileOption,
    name: Annotated[str, typer.Option("--name", help="Name of the stream.")],
    machine: JsonOption = False,
) -> None:
    """Undo an interrupted write into a stream; then repeat the command that was interrupted."""
    try:
        directory, restored, not_found = recover_stream(profile, name)
        for path in not_found:
            text = (
                f"{path} was not checked, because its folder no longer exists. If you moved the project, an incomplete "
                "export can still lie in it: do not import that file, and repeat the export."
            )
            typer.echo(_plain(text), err=True)
        _emit(
            {"stream": name, "directory": str(directory), "restored": [str(path) for path in restored]},
            machine,
        )
    except (OSError, ValueError, ContractError) as error:
        _error(error, machine)


__all__ = ["app"]
