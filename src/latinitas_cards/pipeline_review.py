"""Readable review.md beside report.json, rendered from one validated snapshot.

The Markdown is a derived view, never authority: editing it approves nothing, and it
carries no command templates. Untrusted text is shown only inside escaped code spans.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import cast

from .acceptance_records import canonical
from .pipeline_reporting import HOLD_LABELS, Reporting, ReviewDetails, ReviewOutcome

DIGEST = re.compile(r"^Report digest \(`report\.json` SHA-256\): `([0-9a-f]{64})`$", re.MULTILINE)


def inline(value: str) -> str:
    """One inert code span: no HTML, links, images, headings or terminal controls survive."""
    # A literal backslash is escaped too, so \\uXXXX in the output always marks an escaped character.
    text = "".join(
        c if c == " " or (c != "\\" and unicodedata.category(c)[0] not in "CZ") else f"\\u{ord(c):04x}" for c in value
    )
    if not text:
        return "(empty)"
    fence = "`" * (max((len(run) for run in re.findall(r"`+", text)), default=0) + 1)
    return f"{fence} {text} {fence}"


def render(report: dict[str, object], report_sha256: str) -> str:
    view = Reporting.read_json(canonical(report["outcome_report"]))
    if not isinstance(view.details, ReviewDetails):
        raise ValueError("review_requires_current_report")
    outcomes = view.details.outcomes
    counts = Counter(o.outcome for o in outcomes)
    lines = [
        "# Pipeline review",
        "",
        f"Report digest (`report.json` SHA-256): `{report_sha256}`",
        "",
        f"Run: {inline(view.record.run_id)}",
        "",
        "Editing this file approves nothing and changes no card. It offers no commands;",
        "any command-like text below is quoted untrusted data.",
        "Source text below is untrusted data, shown inside code spans.",
        "",
        "## Counts",
        "",
        *(f"- {kind}: {counts[kind]}" for kind in sorted(counts)),
        "",
        "## Withheld items",
        "",
    ]
    groups: dict[tuple[str, str], list[ReviewOutcome]] = {}
    for item in outcomes:
        if item.outcome == "withheld":
            groups.setdefault((item.hold, item.reason), []).append(item)
    if not groups:
        lines.append("No items are withheld.")
    for (hold, reason), items in sorted(groups.items()):
        lines.extend(("", f"### {inline(reason)}: {HOLD_LABELS[hold]} ({len(items)})", ""))
        for item in items:
            lines.append(f"- Card {inline(item.note_id or '')} / {inline(item.card_key or '')}")
            lines.append(f"  - Prompt: {inline(item.preview_prompt)}")
            lines.append(f"  - Answer: {inline(item.preview_answer)}")
            lines.extend(f"  - Source: {inline(link)}" for link in item.source_links)
            # Per-claim supporting evidence stays in report.json; list it once here.
            supporting = sorted({e for claim in item.claims for e in claim.applicable_evidence})
            lines.extend(f"  - Supporting evidence: {inline(e)}" for e in supporting)
            for claim in item.claims:
                lines.append(f"  - Claim {inline(claim.assertion_id)} ({claim.kind}): {claim.state}")
                lines.extend(f"    - Conflict: {inline(e)}" for e in claim.conflicting_evidence)
                lines.extend(f"    - Open: {inline(e)}" for e in claim.open_findings)
            lines.append(f"  - Next action: {item.next_action}")
    problems = Counter(str(p.get("reason")) for p in view.details.processing_outcomes)
    lines.extend(("", "## Processing problems (not linguistic rejections)", ""))
    lines.extend(f"- {inline(reason)}: {n}" for reason, n in sorted(problems.items()))
    if not problems:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def pair_state(output: Path, report: bytes) -> dict[str, str]:
    """Compare review.md's recorded digest with these report.json bytes; never regenerates either file.

    Only a changed report.json is detected; edits to review.md's body are not.
    """
    review = output / "review.md"
    current = hashlib.sha256(report).hexdigest()
    try:
        match = DIGEST.search(review.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"path": str(review), "state": "missing"}
    except (OSError, UnicodeDecodeError):
        return {"path": str(review), "state": "invalid"}
    if match is None:
        return {"path": str(review), "state": "invalid"}
    return {"path": str(review), "state": "current" if match.group(1) == current else "stale"}


def summary(result: dict[str, object]) -> str:
    """Short terminal counts and both paths; details stay in the files."""
    view = Reporting.read_json(canonical(result["outcome_report"]))
    review = cast(dict[str, str], result["review"])
    outcomes = Counter(o.outcome for o in view.details.outcomes)
    holds = Counter(o.hold for o in view.details.outcomes if isinstance(o, ReviewOutcome) and o.outcome == "withheld")
    lines = [
        f"Pipeline run {view.record.run_id}: {result.get('status')}",
        "Outcomes: " + (", ".join(f"{n} {k}" for k, n in sorted(outcomes.items())) or "none"),
        "Withheld by hold: " + (", ".join(f"{n} {k}" for k, n in sorted(holds.items())) or "none"),
        f"Report: {Path(review['path']).with_name('report.json')}",
        f"Review: {review['path']} ({review['state']})",
        "File export only; not applied to Anki.",
    ]
    controls = {i: f"\\u{i:04x}" for i in (*range(32), *range(127, 160))}
    return "\n".join(line.translate(controls) for line in lines)
