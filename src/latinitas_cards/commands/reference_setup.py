"""Print the published note-type setup, and show how the note types in a supplied file compare with it."""

import json
from pathlib import Path
from typing import Annotated, Literal

import typer

from ..preview_export import commit_csv_artifacts, reject_state_name
from ..reference_comparison import compare_reference_note_types
from ..reference_templates import (
    REFERENCE_LAYOUTS,
    LayoutName,
    reference_back_variant,
    reference_setup_data,
    reference_setup_steps,
)
from ..source_streams import reject_streams
from .claims import _plain


def reference_setup(
    form: Annotated[
        Literal["md", "json"], typer.Option("--format", help="Instructions to follow in Anki, or JSON for programs")
    ] = "md",
    layout: Annotated[
        LayoutName, typer.Option(help="Note type for verb cards or for noun and adjective cards")
    ] = "verb",
    meaning_back: Annotated[
        Literal["inline", "disclosure"],
        typer.Option(help="Show the meaning on the back, or hide it behind a control"),
    ] = "inline",
    language: Annotated[
        Literal["de", "en"], typer.Option(help="Label of the control, with --meaning-back disclosure")
    ] = "de",
    out: Annotated[Path | None, typer.Option(help="Write to this new file instead of the terminal")] = None,
) -> None:
    """Print everything needed to create the note type in Anki by hand; changes nothing in Anki."""
    chosen = REFERENCE_LAYOUTS[layout]
    variant = reference_back_variant(meaning_back, language)
    if form == "json":
        text = json.dumps(reference_setup_data(chosen, variant), ensure_ascii=False, indent=2)
    else:
        text = reference_setup_steps(chosen, variant)
    # Bytes, so that no platform changes the encoding or the line ends.
    data = f"{text}\n".encode()
    if out is None:
        typer.echo(data, nl=False)
        return
    try:
        _reject_deck_state(out)
        commit_csv_artifacts(((out, data),), create_only=True)
    except (OSError, ValueError) as error:
        exists = isinstance(error, FileExistsError)
        reason = f"{out} already exists; choose a new file name." if exists else str(error)
        typer.echo("Error: " + _plain(reason), err=True)
        raise typer.Exit(2) from error
    typer.echo("Reference setup: " + _plain(str(out)))


def _reject_deck_state(out: Path) -> None:
    """Refuse a place that belongs to a deck, also if its file does not exist yet."""
    reject_state_name(out)
    reject_streams(out)
    if not out.parent.is_dir():
        raise ValueError(f"The folder {out.parent} does not exist; create it first or choose another one.")


def show_reference_comparison(path: Path) -> None:
    """Print how the note types in a supplied file compare with the published setup."""
    typer.echo(
        f"Latinitas note types in {_plain(path.name)} (only this file, not the note types installed in your Anki):"
    )
    for finding in compare_reference_note_types(path):
        name = "" if finding.note_type is None else f'"{_plain(finding.note_type)}" ({finding.cards}): '
        typer.echo(f"  {name}{finding.result}. {_plain(finding.explanation)}")
        if finding.advice:
            typer.echo(f"    What to do: {_plain(finding.advice)}")


__all__ = ["reference_setup", "show_reference_comparison"]
