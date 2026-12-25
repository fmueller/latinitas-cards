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
from typing import Any, cast

from .acceptance_records import canonical
from .adaptive_report import STATUS_TEXT, AdaptiveChain
from .cltk_resolution import GUIDANCE
from .pipeline_reporting import (
    HOLD_LABELS,
    ActionableDetails,
    ActionableOutcome,
    ChainDetails,
    ChainOutcome,
    Reporting,
    ResolvedDetails,
    ResolvedOutcome,
    ReviewDetails,
    ReviewOutcome,
    terminal,
)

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


def card_side(value: str) -> str:
    """Preserve card line breaks while keeping every source line inert."""
    return "<br>".join(inline(line) if line else "" for line in value.split("\n"))


def _delegation_lines(report: dict[str, object]) -> list[str]:
    """Origin, mandate and problems of a run with delegated review; nothing for any other run."""
    if "delegation" not in report:
        return []
    delegation = cast(dict[str, Any], report["delegation"])
    lines = ["## Delegated agent review", "", f"- {delegation['notice']}"]
    lines.append(f"- Delegation directory: {inline(delegation['directory'])}")
    lines.extend(f"- {limit}" for limit in delegation["limits"])
    if delegation["export_refused"] is not None:
        refused = delegation["export_refused"]
        lines.append(f"- Export is refused ({inline(refused['code'])}): {inline(refused['next_step'])}")
    for label, key in (
        ("Note waits for a repair", "notes_kept_out_until_repair"),
        ("Unreadable decision file", "unreadable_decision_files"),
        ("Unreadable delegation file", "unreadable_delegation_files"),
    ):
        lines.extend(f"- {label}: {inline(value)}" for value in delegation[key])
    for ref in cast(list[dict[str, str]], report.get("undetermined", [])):
        lines.append(f"- Undetermined exported card: {inline(ref['note_id'])} / {inline(ref['card_key'])}")
    for card in delegation["cards"]:
        lines.append(f"- Card {inline(card['note_id'])} / {inline(card['card_key'])}")
        lines.append(f"  - Delegated review: {card['delegated_state']} ({inline(card['delegated_reason'])})")
        if card["mandate"] is not None:
            mandate = card["mandate"]
            lines.append(
                f"  - Mandate {inline(mandate['mandate_id'])} by {inline(mandate['commissioned_by'])}: "
                f"{inline(mandate['mandate_reference'])}"
            )
        if card["human_refusal"] is not None:
            refusal = card["human_refusal"]
            lines.append(f"  - Refused by {inline(refusal['reviewer'] or '')}: {inline(refusal['reason'])}")
        for objection in card["open_objections"]:
            lines.append(f"  - Open objection of {inline(objection['session_id'])}: {inline(objection['text'])}")
        for objection in card["closed_objections"]:
            lines.append(f"  - Closed objection of {inline(objection['session_id'])}: {inline(objection['text'])}")
        for objection in card["objections_to_earlier_wordings"]:
            lines.append(f"  - Objection to an earlier wording: {inline(objection['text'])}")
    return [*lines, ""]


def render(report: dict[str, object], report_sha256: str) -> str:
    view = Reporting.read_json(canonical(report["outcome_report"]))
    if not isinstance(view.details, (ReviewDetails, ActionableDetails, ResolvedDetails, ChainDetails)):
        raise ValueError("review_requires_current_report")
    outcomes = view.details.outcomes
    counts = Counter(o.outcome for o in outcomes)
    lines = [
        "# Pipeline review",
        "",
        f"Report digest (`report.json` SHA-256): `{report_sha256}`",
        "",
        *(["Review presentation: 2", ""] if view.schema_version >= 5 else []),
        f"Run: {inline(view.record.run_id)}",
        "",
        "Editing this file approves nothing and changes no card. It offers no commands;",
        "any command-like text below is quoted untrusted data.",
        "Source text below is untrusted data, shown inside code spans.",
        *(["Recommendations are not decisions or acceptance evidence."] if view.schema_version >= 5 else []),
        "",
        "## Counts",
        "",
        *(f"- {kind}: {counts[kind]}" for kind in sorted(counts)),
        "",
        *_delegation_lines(report),
        "## Withheld items",
        "",
    ]
    groups: dict[tuple[str, str], list[ReviewOutcome]] = {}
    for item in outcomes:
        guidance = item.guidance if isinstance(item, ActionableOutcome) else None
        if item.outcome == "withheld" or (guidance is not None and guidance.category != "none"):
            key = (guidance.category, guidance.reason) if guidance is not None else (item.hold, item.reason)
            groups.setdefault(key, []).append(item)
    if not groups:
        lines.append("No items are withheld.")
    for (hold, reason), items in sorted(groups.items()):
        label = "setup failure; not a linguistic rejection" if hold == "setup" else HOLD_LABELS[hold]
        lines.extend(("", f"### {inline(reason)}: {label} ({len(items)})", ""))
        for item in items:
            lines.append(f"- Card {inline(item.note_id or '')} / {inline(item.card_key or '')}")
            actionable = isinstance(item, ActionableOutcome) and item.review is not None and item.guidance is not None
            if isinstance(item, ActionableOutcome) and item.review is not None and item.guidance is not None:
                lines.append(f"  - Front: {card_side(item.preview_prompt)}")
                lines.append(f"  - Back: {card_side(item.preview_answer)}")
                lines.append(
                    f"  - Reason {inline(item.guidance.reason)} ({item.guidance.category}): {item.guidance.explanation}"
                )
                lines.append(f"  - Recommended action: {item.guidance.recommended_action}")
                resolution = item.cltk_resolution if isinstance(item, ResolvedOutcome) else None
                if resolution is not None:
                    lines.append(f"  - CLTK guidance ({resolution.guidance_version}; not acceptance evidence):")
                    lines.extend(f"    - {inline(g.code)}: {g.explanation}" for g in resolution.guidance)
                if isinstance(item, ChainOutcome) and item.adaptive_chain is not None:
                    lines.extend(chain_lines(item.adaptive_chain))
                lines.append("  - Captured assertions and analyzer provenance:")
                lines.append(f"    - Presentation: {inline(item.review.presentation)}")
                lines.append(f"    - Reviewed SHA-256: {inline(item.review.reviewed_sha256)}")
                lines.append(f"    - Analyzer/checker versions: {inline(canonical(item.review.versions).decode())}")
                lines.append(f"    - Binding: {inline(canonical(item.review.binding).decode())}")
                lines.append(f"    - Analysis SHA-256: {inline(item.review.analysis_sha256 or 'not available')}")
                for omission in item.review.omissions:
                    lines.append(
                        f"    - Optional omission ({omission.reason}; not an asserted claim): {inline(omission.text)}"
                    )
                for evidence in item.review.analyzer_evidence:
                    lines.append(f"    - Analyzer provenance: {inline(canonical(evidence).decode())}")
                for assertion in item.review.assertions:
                    lines.append(f"    - Assertion: {inline(canonical(assertion).decode())}")
                if resolution is not None:
                    lines.append(f"    - CLTK configuration SHA-256: {inline(resolution.configuration_sha256)}")
                    for comparison in resolution.comparisons:
                        lines.append(
                            f"    - CLTK comparison {inline(comparison.exact)}: raw {comparison.raw_outcome}, "
                            f"resolved {comparison.status}"
                        )
                        lines.append(f"      - Comparison SHA-256: {inline(comparison.comparison_sha256)}")
                        lines.append(f"      - Resolution SHA-256: {inline(comparison.resolution_sha256)}")
                        for variant in comparison.variants:
                            lines.append(
                                f"      - Query {variant.variant} {inline(variant.query)}: {variant.outcome}; "
                                f"mapping {variant.mapping}; {inline(variant.reason)}"
                            )
                        lines.extend(f"      - Unresolved: {inline(r)}" for r in comparison.reasons)
                        lines.extend(f"      - Reference SHA-256: {inline(r)}" for r in comparison.reference_sha256s)
                    for commitment in resolution.reference_commitments:
                        lines.append(
                            f"    - Reference commitment {inline(commitment.sha256)}: "
                            f"{inline(f'{commitment.source}: {commitment.reference} ({commitment.version})')}"
                        )
            else:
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
            if not actionable:
                lines.append(f"  - Next action: {item.next_action}")
    problems = Counter(str(p.get("reason")) for p in view.details.processing_outcomes)
    lines.extend(("", "## Processing problems (not linguistic rejections)", ""))
    lines.extend(f"- {inline(reason)}: {n}" for reason, n in sorted(problems.items()))
    if not problems:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def chain_lines(chain: AdaptiveChain) -> list[str]:
    """The card's stage purpose, skips, attempts and identities; fixed texts only outside code spans."""
    lines = [
        f"  - Adaptive chain ({chain.recipe_contract}, interpretation unused; "
        "schema validity and stage agreement are not acceptance):",
        f"    - Status {inline(chain.status)}: {chain.explanation} Next: {chain.action}",
    ]
    if chain.skip is not None:
        lines.append(f"    - No model call: {inline(chain.skip)}")
    for stage in chain.stages:
        outcome = inline(stage.state) + (f", reason {inline(stage.reason)}" if stage.reason else "")
        lines.extend(
            (
                f"    - Stage {inline(stage.name)} ({stage.purpose}): {outcome}"
                + (f", {stage.reuse}" if stage.reuse else "")
                + f"; {stage.sends} sends, {stage.corrections} corrections, "
                f"{stage.transport_attempts} transport attempts",
                f"      - Prompt {inline(stage.prompt)}; at most {stage.max_corrections} corrections and "
                f"{stage.max_presend_retries} pre-send retries per output",
                f"      - Request/answer schema SHA-256: {inline(stage.request_schema_sha256)} / "
                f"{inline(stage.answer_schema_sha256)}",
                f"      - Endpoint/route SHA-256: {inline(stage.endpoint_sha256)} / {inline(stage.route_sha256)}",
                *(f"      - Call: {inline(c)}" for c in stage.call_ids),
            )
        )
    lines.extend(
        (
            f"    - Recipe {inline(chain.recipe)}; mapper {inline(chain.mapper)}; at most {chain.max_card_sends} "
            f"sends, {chain.max_card_attempts} transport attempts and {chain.max_request_bytes} request bytes",
            f"    - Graph SHA-256: {inline(chain.graph_sha256)}",
            f"    - Producer: {inline(chain.producer)}",
            f"    - Analyzer: {inline(chain.analyzer or 'not available')}",
            f"    - Analysis configuration SHA-256: {inline(chain.analysis_configuration_sha256)}",
            f"    - Root task SHA-256: {inline(chain.root_task_sha256 or 'not prepared')}",
            f"    - Evidence registry SHA-256: {inline(chain.evidence_registry_sha256 or 'not prepared')}",
            f"    - Stage request SHA-256: {inline(chain.stage_request_sha256 or 'not prepared')}",
        )
    )
    lines.extend(
        f"    - Evidence {inline(e.id)} ({e.kind}): {inline(f'{e.source}: {e.reference} ({e.version})')}"
        for e in chain.evidence
    )
    return lines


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
    review = cast(dict[str, str], result["review"])
    path = Path(review["path"])
    paths = [f"Report: {path.with_name('report.json')}", f"Review: {path} ({review['state']})"]
    if "outcome_report" not in result:
        lines = ["Legacy execution diagnostics only; no versioned outcome report. Use --json.", *paths]
    else:
        view = Reporting.read_json(canonical(result["outcome_report"]))
        outcomes = Counter(o.outcome for o in view.details.outcomes)
        holds = Counter(
            o.hold for o in view.details.outcomes if isinstance(o, ReviewOutcome) and o.outcome == "withheld"
        )
        held = (
            ", ".join(f"{n} {k}" for k, n in sorted(holds.items())) or "none"
            if view.schema_version >= 4
            else f"not recorded in report v{view.schema_version}"
        )
        guidance = Counter(
            g.code
            for o in view.details.outcomes
            if isinstance(o, ResolvedOutcome) and o.cltk_resolution is not None
            for g in o.cltk_resolution.guidance
        )
        chains: Counter[str] = Counter(
            o.adaptive_chain.status
            for o in view.details.outcomes
            if isinstance(o, ChainOutcome) and o.adaptive_chain is not None
        )
        status = result.get("status")
        lines = [
            f"Pipeline run {view.record.run_id}: {status if isinstance(status, str) else 'status unknown'}",
            "Outcomes: " + (", ".join(f"{n} {k}" for k, n in sorted(outcomes.items())) or "none"),
            f"Withheld by hold: {held}",
            *paths,
            *(
                [
                    "CLTK guidance (cltk-guidance/1; not acceptance evidence): "
                    + (", ".join(f"{guidance[k]} {k}" for k in GUIDANCE if guidance[k]) or "none")
                ]
                if view.schema_version >= 6
                else []
            ),
            *(
                [
                    "Adaptive chains (schema validity and agreement are not acceptance): "
                    + ", ".join(f"{chains[k]} {k}" for k in STATUS_TEXT if chains[k])
                ]
                if chains
                else []
            ),
            "File export only; not applied to Anki.",
        ]
    return "\n".join(map(terminal, lines))
