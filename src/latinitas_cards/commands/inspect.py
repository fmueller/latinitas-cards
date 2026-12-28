"""Show the note types, fields and first rows of a deck or CSV file."""

import sys
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from rich import box
from rich.table import Table
from rich.text import Text

from .. import cli
from ..interaction import unreadable_source_reported
from ..profile_setup import encode_unsafe_controls
from ..sources import CanonicalSourceError
from .reference_setup import show_reference_comparison


def _text(value: object) -> Text:
    """Text from a file, which can neither control the terminal nor act as Rich markup."""
    # Names can hold characters that the encoding of the output does not have.
    encoding = sys.stdout.encoding or "utf-8"
    return Text(encode_unsafe_controls(str(value)).encode(encoding, "backslashreplace").decode(encoding))


def _read(path: Path, notetype: str | None) -> tuple[pd.DataFrame, list[tuple[int, str, list[str]]] | None]:
    if path.suffix.lower() in {".apkg", ".colpkg"}:
        return cli.read_apkg_notes(path, notetype=notetype)
    try:
        return pd.read_csv(path, encoding="utf-8", keep_default_na=False), None
    except ValueError as error:
        raise CanonicalSourceError(path, "it is not a readable UTF-8 CSV file") from error


def inspect(
    input: Annotated[
        Path,
        typer.Option(
            ...,
            help="Path to Anki CSV export or .apkg/.colpkg file",
            exists=True,
            readable=True,
        ),
    ],
    notetype: Annotated[
        str | None,
        typer.Option(help="Optional note type filter for APKG inspection"),
    ] = None,
    fields: Annotated[
        list[str] | None,
        typer.Option(help="Field names to include in sample table; can be repeated"),
    ] = None,
    head: Annotated[int, typer.Option(help="Number of sample rows to display")] = 5,
) -> None:
    """Inspect deck schema and show a head-like sample preview."""
    with unreadable_source_reported():
        df, note_types = _read(input, notetype)
    show_reference_comparison(input)
    typer.echo()
    if note_types is not None:
        field_table = Table(title="Anki Note Types", box=box.SIMPLE_HEAVY)
        field_table.add_column("mid", justify="right")
        field_table.add_column("Note Type")
        field_table.add_column("Fields", overflow="fold")
        for mid, nt_name, nt_fields in note_types:
            field_table.add_row(str(mid), _text(nt_name), _text(", ".join(nt_fields)))
        cli.stdout_console.print(field_table)

    if df.empty:
        cli.stdout_console.print("[yellow]No rows found in input.[/yellow]")
        return

    selected_fields = fields or []
    metadata_cols = [c for c in ["note_id", "note_type"] if c in df.columns]
    cols = metadata_cols + [c for c in selected_fields if c in df.columns] if selected_fields else list(df.columns)

    sample = df.loc[:, cols].head(head)
    sample_table = Table(title=f"Input Sample (first {len(sample)})", box=box.SIMPLE_HEAVY)
    for col in sample.columns:
        sample_table.add_column(_text(col), overflow="fold")
    for _, row in sample.iterrows():
        sample_table.add_row(*[_text(row[c]) for c in sample.columns])
    cli.stdout_console.print(sample_table)

    if selected_fields:
        sep_table = Table(title="Separator Detection", box=box.SIMPLE_HEAVY)
        sep_table.add_column("Field")
        sep_table.add_column("comma", justify="right")
        sep_table.add_column("slash", justify="right")
        sep_table.add_column("pipe", justify="right")
        sep_table.add_column("semicolon", justify="right")
        for field_name in selected_fields:
            if field_name not in df.columns:
                continue
            values = df[field_name].astype(str)
            counts = {
                "comma": int(values.str.contains(",", regex=False).sum()),
                "slash": int(values.str.contains("/", regex=False).sum()),
                "pipe": int(values.str.contains("|", regex=False).sum()),
                "semicolon": int(values.str.contains(";", regex=False).sum()),
            }
            sep_table.add_row(
                _text(field_name),
                str(counts["comma"]),
                str(counts["slash"]),
                str(counts["pipe"]),
                str(counts["semicolon"]),
            )
        cli.stdout_console.print(sep_table)
