"""Shared terminal capability, and how commands without their own error report stop."""

import sys
from pathlib import Path

import typer

from .profile_setup import encode_unsafe_controls
from .source_streams import OutputRefused, reject_streams


def _is_interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def prompt_required(*flags: str) -> typer.BadParameter:
    return typer.BadParameter(f"prompt_required: Cannot prompt; supply {' / '.join(flags)}.")


def refuse_stream_output(output: Path) -> None:
    """Stop a command before it writes into a source stream."""
    try:
        reject_streams(output)
    except OutputRefused as error:
        typer.echo(f"Error: {encode_unsafe_controls(str(error), preserve_line_breaks=False)}", err=True)
        raise typer.Exit(2) from error
