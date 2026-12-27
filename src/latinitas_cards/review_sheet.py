"""The review sheet ``latinitas-claim-review/1``: deck claims as CSV, and the decisions typed into it.

A row decides the current claim behind its fingerprint. The other exported cells are compared with that
claim and never read, so an edited cell can only refuse the import; ``status`` is informational and ignored.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from .claim_sidecar import (
    BoundClaim,
    HeldWriter,
    Resolution,
    claim_report,
    decisions_lock,
    load_decisions,
    match_claims,
    plan_decisions,
    resolve_decisions,
    write_sidecar,
)
from .html_text import generated_html_to_text
from .preview_export import PrincipalPartExportResult
from .skip_report import escape_cell, unescape_cell

SHEET_FORMAT = "latinitas-claim-review/1"
_BOUND = ("location", "lemma", "form", "role", "kind", "proposed_value", "evidence", "acceptable")
_TYPED = ("decision", "reviewer", "reason")
SHEET_COLUMNS = ("schema", *_BOUND, "status", "fingerprint", *_TYPED)
_DIGEST_PREFIX = "sha256:"
_VERDICTS = {
    "accept": ("accepted", "claims import-review/1: accepted without a written reason"),
    "reject": ("withheld", "claims import-review/1: rejected without a written reason"),
}
# States without a decision on the current form.
_OPEN = ("open", "rejected_before_separation")


@dataclass(frozen=True, slots=True)
class SheetNote:
    """What the sheet shows about the source note of a claim."""

    location: str
    lemma: str


@dataclass(frozen=True, slots=True)
class SheetProblem:
    code: str
    message: str
    # Where the row starts, counted from 1 with the header. Absent for a problem that no row causes.
    line: int | None


@dataclass(frozen=True, slots=True)
class SheetImport:
    problems: tuple[SheetProblem, ...]
    accepted: int
    rejected: int
    # Rows without a decision, whose claims stay as they are.
    blank: int


@dataclass(frozen=True, slots=True)
class _Row:
    line: int
    cells: Mapping[str, str]


def sheet_notes(result: PrincipalPartExportResult) -> dict[str, SheetNote]:
    # The lemma of a generated note is escaped for its card.
    return {
        note.latinitas_id: SheetNote(note.provenance.location, generated_html_to_text(note.content.lemma))
        for note in result.generation.all_notes
    }


def sheet_bytes(
    claims: Sequence[BoundClaim], notes: Mapping[str, SheetNote], *, decided: bool = False
) -> tuple[bytes, int]:
    """The sheet with empty decision cells, and its number of rows; ``decided`` adds claims with a decision."""
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\r\n")
    writer.writerow(SHEET_COLUMNS)
    rows = 0
    for bound in claims:
        status = str(claim_report(bound)["review_status"])
        if status not in _OPEN and not decided:
            continue
        shown = (*_bound_cells(bound, notes[bound.identity]).values(), status)
        fingerprint = f"{_DIGEST_PREFIX}{bound.claim.fingerprint}"
        writer.writerow([SHEET_FORMAT, *map(escape_cell, shown), fingerprint, *("" for _ in _TYPED)])
        rows += 1
    return output.getvalue().encode("utf-8-sig"), rows


def sheet_fingerprints(data: bytes) -> frozenset[str]:
    """Every fingerprint in the sheet, also if the sheet has other problems."""
    return frozenset(match.decode() for match in re.findall(rb"sha256:([0-9a-f]{64})", data))


def import_sheet(
    path: Path,
    claims: Sequence[BoundClaim],
    refused: Sequence[BoundClaim],
    notes: Mapping[str, SheetNote],
    data: bytes,
    *,
    held: HeldWriter | None = None,
) -> SheetImport:
    """Record every decision of the sheet in the decision file at ``path``, or none and every problem."""
    limit = csv.field_size_limit()
    try:
        # Evidence joins whole source fields and can exceed the default limit of one cell.
        csv.field_size_limit(max(limit, len(data)))
        rows, problems = _read(data)
    finally:
        csv.field_size_limit(limit)
    with decisions_lock(path) if held is None else nullcontext():
        sidecar = load_decisions(path, claims)
        resolution = resolve_decisions(claims, sidecar, refused)
        items, lines, found = _decisions(rows, claims, resolution, notes)
        updated, errors = plan_decisions(claims, sidecar, resolution, items)
        problems += found
        problems += (SheetProblem(e.code, e.message, None if e.item is None else lines[e.item]) for e in errors)
        if problems:
            return SheetImport(tuple(sorted(problems, key=lambda p: p.line or 0)), 0, 0, 0)
        if updated != sidecar:
            write_sidecar(path, updated, held)
    accepted = sum(item["status"] == "accepted" for item in items)
    return SheetImport((), accepted, len(items) - accepted, len(rows) - len(items))


def _bound_cells(bound: BoundClaim, note: SheetNote) -> dict[str, str]:
    """The unescaped cells that the claim behind the fingerprint determines, in sheet order."""
    claim = bound.claim
    acceptable = claim.supported and not claim.is_lone_dash
    evidence = [item.text for item in claim.evidence]
    if len(evidence) > 1:
        evidence = [f"{item.source}: {item.text}" for item in claim.evidence]
    values = (
        note.location,
        note.lemma,
        claim.candidate_text,
        bound.feature,
        claim.kind,
        claim.value if acceptable else "",
        "\n".join(evidence),
        "yes" if acceptable else "no",
    )
    return dict(zip(_BOUND, values, strict=True))


def _read(data: bytes) -> tuple[list[_Row], list[SheetProblem]]:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return [], [SheetProblem("sheet_columns", "The sheet is not UTF-8; save it as CSV UTF-8", 1)]
    for delimiter in ",;\t":
        # Without line-end translation, so that quoted line breaks and the line count stay exact.
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
        rows: list[_Row] = []
        problems: list[SheetProblem] = []
        line = 1
        try:
            if tuple(next(reader, ())) != SHEET_COLUMNS:
                continue
            line = reader.line_num + 1
            for cells in reader:
                if any(cells):  # Spreadsheets can save empty rows below the last one.
                    if len(cells) == len(SHEET_COLUMNS):
                        rows.append(_Row(line, dict(zip(SHEET_COLUMNS, cells, strict=True))))
                    else:
                        message = f"The row has {len(cells)} cells instead of {len(SHEET_COLUMNS)}"
                        problems.append(SheetProblem("sheet_columns", message, line))
                line = reader.line_num + 1
        except csv.Error as error:
            if line == 1:
                continue
            problems.append(SheetProblem("sheet_columns", f"The row and all later ones cannot be read: {error}", line))
        return rows, problems
    message = f"The first line must name exactly these columns: {', '.join(SHEET_COLUMNS)}"
    return [], [SheetProblem("sheet_columns", message, 1)]


def _decisions(
    rows: Sequence[_Row], bases: Sequence[BoundClaim], resolution: Resolution, notes: Mapping[str, SheetNote]
) -> tuple[list[dict[str, str]], list[int], list[SheetProblem]]:
    """The decisions of all rows as items for ``plan_decisions``, the line of each, and every problem."""
    claims = resolution.claims
    fingerprints = [_fingerprint(row) for row in rows]
    current = match_claims(claims, {fingerprint for fingerprint in fingerprints if fingerprint})
    items: list[dict[str, str]] = []
    lines: list[int] = []
    problems: list[SheetProblem] = []
    first_line: dict[int, int] = {}
    for row, fingerprint in zip(rows, fingerprints, strict=True):

        def problem(code: str, message: str, line: int = row.line) -> None:
            problems.append(SheetProblem(code, message, line))

        if row.cells["schema"] != SHEET_FORMAT:
            problem("sheet_version", f"The schema cell must be {SHEET_FORMAT}")
        match = current.get(fingerprint)
        expected: dict[str, str] = {}
        names_new_claim = False
        if match is None:
            message = "The fingerprint belongs to no current claim; export the sheet again"
            problem("stale_or_unknown_fingerprint", message)
        else:
            position = match[0]
            names_new_claim = position not in first_line
            if names_new_claim:
                first_line[position] = row.line
            else:
                problem("duplicate_row", f"Line {first_line[position]} already names this claim")
            bound = claims[position]
            expected = _bound_cells(bound, notes[bound.identity])
            changed = [name for name, value in expected.items() if not _same_cell(row.cells[name], value)]
            if changed:
                problem("bound_cell_changed", f"These cells differ from the current claim: {', '.join(changed)}")
        verdict = row.cells["decision"].strip().casefold()
        if not verdict:
            continue
        reviewer, reason = (_typed_text(row.cells[name]) for name in ("reviewer", "reason"))
        if not reviewer:
            problem("missing_reviewer", "A decision needs a reviewer")
        if verdict not in _VERDICTS:
            problem("invalid_verdict", "The decision must be accept, reject or empty")
            continue
        status, default_reason = _VERDICTS[verdict]
        acceptable = verdict != "accept" or expected.get("acceptable") != "no"
        if not acceptable:
            problem("not_acceptable", "This claim has no supported proposal, so it can only be rejected or left open")
        item = {
            "fingerprint": fingerprint,
            "status": status,
            "reviewer": reviewer,
            "reason": reason or default_reason,
        }
        if acceptable and names_new_claim and reviewer:
            items.append(item)
            lines.append(row.line)
        elif match is not None:
            # ``plan_decisions`` does not see this row. Without a reviewer, only the verdict can differ.
            stored = resolution.counting.get(bases[match[0]].claim.fingerprint)
            typed = ("status", "reviewer", "reason") if reviewer else ("status",)
            if stored is not None and any(getattr(stored.decision, name) != item[name] for name in typed):
                problem("conflict", "Conflicting decision for the same claim")
    return items, lines, problems


def _fingerprint(row: _Row) -> str:
    cell = row.cells["fingerprint"]
    return cell.removeprefix(_DIGEST_PREFIX) if cell.startswith(_DIGEST_PREFIX) else ""


def _line_ends(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _same_cell(cell: str, value: str) -> bool:
    return _line_ends(cell) in (_line_ends(value), _line_ends(escape_cell(value)))


def _typed_text(cell: str) -> str:
    return _line_ends(unescape_cell(cell)).strip()
