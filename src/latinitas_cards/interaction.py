"""Shared terminal capability, and how commands without their own error report stop."""

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import NoReturn

import typer

from .profile_setup import encode_unsafe_controls
from .source_streams import OutputRefused
from .sources import CanonicalSourceError
from .state_files import reject_state


def _is_interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def prompt_required(*flags: str) -> typer.BadParameter:
    return typer.BadParameter(f"prompt_required: Cannot prompt; supply {' / '.join(flags)}.")


def bad_parameter(error: Exception) -> typer.BadParameter:
    """The error for a wrong argument. A refused path cannot control the terminal, also not with a line break."""
    text = encode_unsafe_controls(str(error), preserve_line_breaks=not isinstance(error, OutputRefused))
    return typer.BadParameter(text)


def refuse_state_output(output: Path) -> None:
    """Stop a command before it replaces a state file or writes among them."""
    try:
        reject_state(output)
    except OutputRefused as error:
        _refuse(error)


def refuse_source_package(output: Path, source: Path) -> None:
    """Stop with exit 2 before a command replaces the package that it reads."""
    if source.suffix.lower() in {".apkg", ".colpkg"} and output.exists() and output.samefile(source):
        _refuse(ValueError(f"'{output.name}' is the source deck, which stays unchanged; choose another output"))


@contextmanager
def unreadable_source_reported() -> Iterator[None]:
    """Report a damaged package or another unreadable source as one message instead of a traceback."""
    try:
        yield
    except CanonicalSourceError as error:
        _refuse(error)


def _refuse(error: Exception) -> NoReturn:
    typer.echo(f"Error: {encode_unsafe_controls(str(error), preserve_line_breaks=False)}", err=True)
    raise typer.Exit(2) from error
