"""Versioned projections of execution, acceptance and selection; never authority."""

from __future__ import annotations

import json
import os
import re
import unicodedata
from collections import Counter
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Annotated, Literal, Self, cast

from pydantic import Field, JsonValue, TypeAdapter, model_validator

from .acceptance import load_stage, stage_artifact
from .acceptance_records import Assertion, Check, Hash, Record, Text, canonical, decode_json, digest
from .adaptive_recipes import AdaptiveGraph
from .adaptive_report import AdaptiveChain, chain
from .claim_review import ClaimKind
from .cltk_resolution import ResolutionReport
from .cltk_resolution import report as resolution_report
from .delegated_pipeline import NOTICES, open_run, run_export_state, run_report, split_objections
from .delegation_records import ORIGIN
from .export_receipts import IMPORT_ACTION, Handoff
from .pipeline_batches import Batches
from .pipeline_consumers import (
    FormObjective,
    Rendered,
    _agents_accept,
    _analysis_decision,
    _selected,
    _selection_snapshot,
    adaptive_graphs,
    current_cards,
    human_destination,
    installed_handoff,
    load_run,
    load_source,
)
from .pipeline_profile import ProfileSnapshot
from .providers import HostedPermission, Limits
from .review_guidance import (
    STALE,
    WAITS_FOR_REPAIR,
    Guidance,
    ReviewCard,
    current_evidence,
    describe,
    diagnostic_checks,
)

_HANDOFFS = TypeAdapter(tuple[Handoff, ...])

type Count = Annotated[int, Field(ge=0, strict=True)]
type StageState = Literal["pending", "running", "succeeded", "failed", "cancelled", "unknown", "deferred"]
type OutcomeClass = Literal[
    "not_generated", "deferred", "withheld", "processing_failed", "accepted_unselected", "exported"
]


class Outcome(Record):
    source_identity: Text
    candidate_id: Hash | None
    card_key: Text | None
    outcome: OutcomeClass
    reason: Text
    related_ids: tuple[Text, ...]


class OutcomeDetails(Outcome):
    note_id: Text | None
    source_links: tuple[Text, ...]
    origin: Text
    policy_id: Text
    policy_version: Text
    policy_sha256: Hash
    claim_ids: tuple[Hash, ...]
    failed_claim_ids: tuple[Hash, ...]
    alternatives: tuple[Text, ...]
    objections: tuple[Text, ...]
    evidence: tuple[Text, ...]
    limitations: tuple[Text, ...]
    example: str


type Hold = Literal[
    "none",
    "policy_only",
    "policy_withdrawn",
    "linguistic",
    "implementation",
    "installed_content",
    "processing",
    "delegated_review",
]
HOLD_LABELS: dict[str, str] = {
    "none": "not held",
    "policy_only": "policy-only hold; evidence checks passed",
    "policy_withdrawn": "automatic policy withdrawn; evidence checks passed",
    "linguistic": "linguistic hold; a claim is unchecked or contradicted",
    "implementation": "implementation failure; saved evidence is stale or inconsistent",
    "installed_content": "installed content needs manual resolution",
    "processing": "processing failure; not a linguistic rejection",
    "delegated_review": "delegated review does not accept the card",
}
NEXT_ACTIONS: dict[str, str] = {
    "policy_only": "None required. Automatic acceptance policy is not enabled, so this card stays withheld.",
    "policy_withdrawn": "Check installed_handoff for previously exported copies; this card stays withheld.",
    "linguistic": "Check the listed claims against source and references; correct the inputs, then rerun.",
    "implementation": "Resume or rerun the pipeline to rebuild the saved evidence.",
    "installed_content": "Resolve the previously installed note manually; see installed_handoff.",
    "processing": "Fix the processing problem, then resume the run.",
    "delegated_review": "See delegation in this report. Restore a damaged file; without damage, record another "
    "delegated review or review the card yourself.",
    "deferred": "Resume the run to finish deferred work.",
    # A profile-v4 recipe without both endpoints has no graph; the skip used a source-unit slot.
    "adaptive_graph_requires_endpoints": "Configure both proposal and counter_check endpoints in a new "
    "profile-v4 run; this skip used a max_source_units slot.",
    "not_generated": "None. No supported recipe produced a card here.",
    "accepted": "None.",
}


class ClaimOutcome(Record):
    claim_id: Hash
    assertion_id: Text
    kind: ClaimKind
    state: Literal["supported", "conflicting", "unchecked"]
    applicable_evidence: tuple[Text, ...]
    conflicting_evidence: tuple[Text, ...]
    open_findings: tuple[Text, ...]


class ReviewOutcome(OutcomeDetails):
    """Schema 4: preview, claim states, hold kind and next action; never on older reports."""

    preview_prompt: str
    preview_answer: str
    hold: Hold
    claims: tuple[ClaimOutcome, ...]
    next_action: Text


class ActionableOutcome(ReviewOutcome):
    """Schema 5 adds complete review context and fixed, non-authoritative guidance."""

    review: ReviewCard | None
    guidance: Guidance | None

    @model_validator(mode="after")
    def complete_card_context(self) -> Self:
        has_card = self.card_key is not None
        if (self.review is not None) != has_card or (self.guidance is not None) != has_card:
            raise ValueError("report_review_context_mismatch")
        return self


class ResolvedOutcome(ActionableOutcome):
    """Schema 6 adds the execution-v2 CLTK resolution and its fixed guidance; null for other analyses."""

    cltk_resolution: ResolutionReport | None

    @model_validator(mode="after")
    def card_resolution(self) -> Self:
        if self.cltk_resolution is not None and self.card_key is None:
            raise ValueError("report_review_context_mismatch")
        return self


class ChainOutcome(ResolvedOutcome):
    """Schema 7 adds each profile-v4 card's adaptive chain; null for older profiles and skipped work."""

    adaptive_chain: AdaptiveChain | None

    @model_validator(mode="after")
    def card_chain(self) -> Self:
        if self.adaptive_chain is not None and self.card_key is None:
            raise ValueError("report_review_context_mismatch")
        return self


class SourceUnits(Record):
    selected: Count
    attempted: Count
    deferred: Count


class PipelineReport(Record):
    format: Literal["latinitas-pipeline-report"]
    version: Literal[1, 2, 3, 4]
    run_id: Text
    profile_sha256: Hash
    effective_profile: ProfileSnapshot
    source_units: SourceUnits
    stage_counts: dict[StageState, Count]
    outcomes: tuple[Outcome, ...]
    calls: tuple[Text, ...]
    decision_ids: tuple[Hash, ...]
    receipt_ids: tuple[Hash, ...]
    permission_sha256: Hash | None
    complete: bool

    @model_validator(mode="after")
    def accounting_version(self) -> Self:
        if self.version != self.effective_profile.version:
            raise ValueError("report accounting schema mismatch")
        return self


class ReportDetails(Record):
    counts: dict[str, Count]
    limits: dict[str, JsonValue]
    outcomes: tuple[OutcomeDetails, ...]
    processing_outcomes: tuple[dict[str, JsonValue], ...]
    reuse: dict[str, Count]


class ReviewDetails(ReportDetails):
    outcomes: tuple[ReviewOutcome, ...]


class ActionableDetails(ReportDetails):
    outcomes: tuple[ActionableOutcome, ...]


class ResolvedDetails(ReportDetails):
    outcomes: tuple[ResolvedOutcome, ...]


class ChainDetails(ReportDetails):
    outcomes: tuple[ChainOutcome, ...]


# 3 adds the contract_violation reason; 4 review outcomes; 5 review context; 6 CLTK resolution;
# 7 adaptive chains, and later the hold delegated_review, which only runs with delegated review
# contain; other reports keep their bytes. 1/2 equal their profile's accounting version.
REPORT_SCHEMA = 7


class Reporting(Record):
    schema_version: Annotated[int, Field(strict=True, ge=1, le=REPORT_SCHEMA)]
    record: PipelineReport
    details: ChainDetails | ResolvedDetails | ActionableDetails | ReviewDetails | ReportDetails

    @model_validator(mode="after")
    def matching_projection(self) -> Self:
        # Empty outcomes fit either details class, so only rows decide the match.
        if self.details.outcomes:
            expected: type[ReportDetails]
            if self.schema_version >= 7:
                expected = ChainDetails
            elif self.schema_version == 6:
                expected = ResolvedDetails
            elif self.schema_version == 5:
                expected = ActionableDetails
            elif self.schema_version == 4:
                expected = ReviewDetails
            else:
                expected = ReportDetails
            if type(self.details) is not expected:
                raise ValueError("report_detail_schema_mismatch")
        if self.schema_version < 3:
            if self.schema_version != self.record.version:
                raise ValueError("report accounting schema mismatch")
            if "contract_violation" in (
                *(o.reason for o in self.details.outcomes),
                *(p.get("reason") for p in self.details.processing_outcomes),
            ):
                raise ValueError("report_reason_schema_mismatch")
        if self.record.version != 4 and any(getattr(o, "adaptive_chain", None) for o in self.details.outcomes):
            raise ValueError("report_review_context_mismatch")
        rows = tuple(Outcome(**o.model_dump(include=set(Outcome.model_fields))) for o in self.details.outcomes)
        if rows != self.record.outcomes:
            raise ValueError("report_detail_identity_mismatch")
        return self


def redact(value: object, secrets: tuple[str, ...] = ()) -> object:
    """Omit arbitrary exception prose; redact runtime credentials before serialization."""
    if isinstance(value, dict):
        if any(redact(str(k), secrets) != str(k) for k in value):
            raise ValueError("report_credential_collision")
        result: dict[str, object] = {}
        for key, item in value.items():
            if key in ("detail", "error") and item != "stale_evidence: artifact digest mismatch":
                result[str(key)] = "diagnostic_details_redacted"
            elif key == "analysis_errors" and isinstance(item, (list, tuple)):
                result[str(key)] = [
                    redact({**row, "reason": "analysis_processing_failed"}, secrets)
                    for row in item
                    if isinstance(row, dict)
                ]
            else:
                result[str(key)] = redact(item, secrets)
        return result
    if isinstance(value, (list, tuple)):
        return [redact(v, secrets) for v in value]
    if isinstance(value, str):
        for secret in secrets:
            if secret:
                value = value.replace(secret, "[REDACTED]")
        return re.sub(r"(?i)\bBearer\s+[^\s\"']+", "Bearer [REDACTED]", value)
    return value


def safe_snapshot(value: object, secrets: tuple[str, ...] = ()) -> dict[str, object]:
    """Validate the final public bytes, including redaction and historical diagnostics."""
    if not isinstance(value, dict):
        raise ValueError("invalid_report")
    profile = value.get("effective_profile", {})
    if not isinstance(profile, dict) or not isinstance(providers := profile.get("providers", {}), dict):
        raise ValueError("invalid_report_profile")
    runtime = tuple(
        secret
        for endpoint in providers.values()
        if isinstance(endpoint, dict)
        if isinstance(ref := endpoint.get("credential_ref"), str) and (secret := os.environ.get(ref))
    )
    result = cast(dict[str, object], redact(value, (*secrets, *runtime)))
    if "outcome_report" in result:
        original = Reporting.read_json(canonical(value["outcome_report"]))
        for outcome in original.details.outcomes:
            if isinstance(outcome, ActionableOutcome) and outcome.review is not None:
                committed = [outcome.review.model_dump(mode="json"), outcome.preview_prompt, outcome.preview_answer]
                if redact(committed, (*secrets, *runtime)) != committed:
                    raise ValueError("report_credential_collision")
        public = Reporting.read_json(canonical(result["outcome_report"]))
        if (
            original.record != public.record
            or tuple(o.note_id for o in original.details.outcomes) != tuple(o.note_id for o in public.details.outcomes)
            or value.get("stage_ids") != result.get("stage_ids")
        ):
            raise ValueError("report_credential_collision")
    if "installed_handoff" in value:
        original_handoffs = _HANDOFFS.validate_json(canonical(value["installed_handoff"]))
        public_handoffs = _HANDOFFS.validate_json(canonical(result["installed_handoff"]))
        if original_handoffs != public_handoffs:
            raise ValueError("report_credential_collision")
    return result


def _reason(value: object) -> str:
    text = str(value)
    return text if re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", text) else "source_or_evidence_unavailable"


def build_report(
    root: Path, execution: dict[str, object], permission_sha256: str | None, permission: HostedPermission | None
) -> dict[str, object]:
    """Snapshot current public assessments, using the existing selection and receipt identities."""
    run = load_run(root)
    path = Path(run.profile_path)
    profile = run.profile
    source = load_source(path, profile)
    delegated = open_run(root, path)
    cards, skipped = current_cards(path, profile, run.objectives, root, delegation=delegated)
    # As in an export, whose selection does not contain notes that wait for a repair.
    kept_out = run_export_state(delegated, cards, source).kept_out if delegated is not None else frozenset()
    selected, suppressed = _selected(tuple(c for c in cards if c.claims.note_id not in kept_out))
    handoffs, _, undetermined = installed_handoff(
        Batches(root, digest(str(root.resolve()))), cards, source, profile, delegated
    )
    retained = {(str(s["note_id"]), str(s["card_key"])): s for s in suppressed}
    chosen = {(c.claims.note_id, c.claims.card_key) for c in selected[: profile.selection.output_limit]}
    exported = cast(dict[str, object], execution.get("file_export", {}))
    exports = [exported] if exported else []
    if not exported:
        batches = Batches(root, digest(str(root.resolve())))
        snapshot = _selection_snapshot(selected, skipped, suppressed, profile, source)
        for receipt_id in sorted(set(batches.index.requests.values())):
            try:
                receipt = batches.read(receipt_id)
                if receipt.selection_sha256 != snapshot:
                    continue
                if cast(dict[str, object], receipt.result["effective_profile"])["layout"] != profile.layout.model_dump(
                    mode="json"
                ):
                    continue
                exports.append(batches.result(receipt))
            except (ValueError, OSError, TypeError, KeyError):
                continue
    exported_refs = {
        (str(c["note_id"]), str(c["card_key"]))
        for export in exports
        for c in cast(list[dict[str, object]], export.get("cards", []))
    }
    exported_refs.update(
        (str(c["note_id"]), str(c["card_key"]))
        for export in exports
        for c in cast(
            list[dict[str, object]], cast(dict[str, object], export.get("reconciliation", {})).get("retained", [])
        )
    )
    stages = dict(cast(dict[str, list[dict[str, object]]], execution.get("stages", {})))
    index = cast(dict[str, str], execution.get("stage_ids", {}))
    # Zero-call skips of model stages that did not run in this invocation, from their card-bound stage records.
    saved_skips: dict[tuple[str, str, str], dict[str, object]] = {}
    for name in ("ingest", "analyze", "propose", "counter_check"):
        if name in stages:
            continue
        for card in cards:
            identity = index.get(name + "/" + digest((card.claims.note_id, card.claims.card_key)))
            if identity is None:
                continue
            try:
                old = load_stage(root, identity)
                if old.binding != card.binding or old.versions != card.versions:
                    continue
                previous_state, reason = old.state, old.reason
                if old.state == "succeeded":
                    saved = cast(dict[str, list[dict[str, object]]], stage_artifact(root, old))
                    if name in ("propose", "counter_check"):
                        for row in saved.get("outcomes", []):
                            if row.get("state") == "not_requested":
                                saved_skips[card.claims.note_id, card.claims.card_key, name] = row
            except (OSError, ValueError, TypeError):
                previous_state, reason = "failed", "invalid_stage_artifact"
            if previous_state != "succeeded":
                stages.setdefault(name, []).append(
                    {
                        "note_id": card.claims.note_id,
                        "card_key": card.claims.card_key,
                        "state": previous_state,
                        "reason": reason,
                        "execution_stage_id": identity,
                    }
                )
    if "decide" not in stages and "decide" in index:
        for card in cards:
            if card.analysis_path.exists() and not human_destination(card):
                try:
                    _analysis_decision(card)
                except (OSError, ValueError, TypeError):
                    stages.setdefault("decide", []).append(
                        {
                            "note_id": card.claims.note_id,
                            "card_key": card.claims.card_key,
                            "state": "failed",
                            "reason": "analysis_processing_failed",
                        }
                    )
    processing: list[dict[str, JsonValue]] = []
    stage_counts: Counter[str] = Counter()
    invalid = {str(r["stage_id"]) for r in cast(list[dict[str, object]], execution.get("invalid_stages", []))}
    for identity in set(index.values()):
        if identity in invalid:
            stage_counts["failed"] += 1
            continue
        try:
            stage_counts[load_stage(root, identity).state] += 1
        except (ValueError, OSError, TypeError):
            stage_counts["failed"] += 1
    for name, rows in stages.items():
        for row in rows:
            for error in cast(list[dict[str, str]], row.get("analysis_errors", [])):
                processing.append(
                    {
                        "stage": name,
                        "note_id": error["note_id"],
                        "card_key": error["card_key"],
                        "outcome": "processing_failed",
                        "reason": "analysis_processing_failed",
                    }
                )
            state = str(row.get("state", "succeeded"))
            if state in ("failed", "unknown", "cancelled", "deferred"):
                processing.append(
                    {
                        "stage": name,
                        "note_id": cast(str | None, row.get("note_id")),
                        "card_key": cast(str | None, row.get("card_key")),
                        "outcome": "processing_failed" if state in ("failed", "unknown") else "deferred",
                        "reason": _reason(row.get("reason", state)),
                        "stage_id": cast(str | None, row.get("execution_stage_id")),
                    }
                )
    for row in cast(list[dict[str, object]], execution.get("invalid_stages", [])):
        processing.append(
            {"stage_id": str(row["stage_id"]), "outcome": "processing_failed", "reason": "invalid_stage_artifact"}
        )
    inputs = next(i for i in profile.inputs if i.kind == "phrases")
    input_url = (path.parent / inputs.path).resolve().as_uri()
    entry_links = {e.identity: f"{input_url}#/entries/{i}" for i, e in enumerate(source.data.entries)}
    pattern_links = {p.key: f"{input_url}#/patterns/{i}" for i, p in enumerate(source.data.patterns)}
    outcomes: list[ChainOutcome] = []
    decisions: set[str] = set()
    calls = cast(list[dict[str, object]], execution.get("provider_calls", []))
    graphs: dict[str, AdaptiveGraph | None] = {}
    if profile.version == 4:
        from .pipeline_orchestration import ExecutionV2, load_execution

        # current_cards already refused a v4 run without its execution-v2 record.
        graphs = adaptive_graphs(profile, cast(ExecutionV2, load_execution(root)).analysis_configuration_sha256)
    works = {digest(c.objective) for c in cards}
    deferred_work = {s["work_id"] for s in skipped if s["reason"] == "processing_limit"}
    works.update(s["work_id"] for s in skipped if "work_id" in s)
    for card in cards:
        assessment = card.claims.assess()
        ref = card.claims.note_id, card.claims.card_key
        problems = [p for p in processing if (p.get("note_id"), p.get("card_key")) == ref]
        kind: OutcomeClass = "withheld"
        reason = assessment.reason
        if assessment.eligible:
            if ref in exported_refs:
                kind, reason = "exported", "accepted_selected"
            elif any(h.note_id == card.claims.note_id for h in handoffs):
                kind, reason = "withheld", "installed_content_unresolved"
            elif card.claims.note_id in kept_out:
                kind, reason = "withheld", WAITS_FOR_REPAIR
            elif ref not in chosen:
                kind, reason = "accepted_unselected", str(retained.get(ref, {}).get("reason", "output_limit"))
            else:
                kind, reason = "deferred", "export_not_run"
        elif problems:
            problem = next((p for p in problems if p["outcome"] == "processing_failed"), problems[0])
            kind, reason = cast(OutcomeClass, problem["outcome"]), str(problem["reason"])
        elif "decide" not in stages and assessment.reason == "stale_evidence":
            kind, reason = "deferred", "assessment_not_run"
        findings = [row for rows in stages.values() for row in rows if (row.get("note_id"), row.get("card_key")) == ref]
        chain_rows = {name: row for (*key, name), row in saved_skips.items() if tuple(key) == ref}
        chain_rows.update(
            (name, row)
            for name in ("analyze", "propose", "counter_check")
            for row in stages.get(name, [])
            if (row.get("note_id"), row.get("card_key")) == ref
        )
        graph = graphs.get(card.recipe)
        adaptive = partial(chain, root, card, graph, calls, chain_rows) if graph else None
        outcome = _card_outcome(card, kind, reason, entry_links, pattern_links, decisions, findings, adaptive)
        if reason == "installed_content_unresolved":
            prior_ids = {i for h in handoffs if h.note_id == card.claims.note_id for i in h.previous_decision_ids}
            outcome = outcome.model_copy(update={"related_ids": tuple(sorted(set(outcome.related_ids) | prior_ids))})
        outcomes.append(outcome)
    for skip in skipped:
        entries = cast(list[str], decode_json(skip.get("source_entries", "[]")))
        links = [entry_links[e] for e in entries if e in entry_links]
        if skip.get("source_pattern") in pattern_links:
            links.append(pattern_links[skip["source_pattern"]])
        reason = skip["reason"]
        kind = "deferred" if reason == "processing_limit" else "not_generated"
        outcomes.append(
            ChainOutcome(
                source_identity="+".join(entries) or "recipe:" + skip["object_key"],
                candidate_id=skip.get("candidate_key"),
                card_key=None,
                note_id=None,
                outcome=kind,
                reason=_reason(reason),
                related_ids=(skip["work_id"],) if "work_id" in skip else (),
                source_links=tuple(links),
                origin="none",
                policy_id=profile.policy.id,
                policy_version=profile.policy.version,
                policy_sha256=profile.policy.sha256,
                claim_ids=(),
                failed_claim_ids=(),
                alternatives=(),
                objections=(),
                evidence=(),
                limitations=("No candidate/card count inferred for unattempted or unavailable work.",),
                example=skip["object_key"],
                preview_prompt="",
                preview_answer="",
                hold="none",
                claims=(),
                next_action=NEXT_ACTIONS.get(reason, NEXT_ACTIONS[kind]),
                review=None,
                guidance=None,
                cltk_resolution=None,
                adaptive_chain=None,
            )
        )
    configured = Limits(**profile.processing.model_dump(include=set(Limits.model_fields)))
    hosted = configured.model_dump(mode="json")
    if permission is not None:
        for key in ("max_calls", "max_tokens", "timeout_seconds"):
            hosted[key] = min(hosted[key], getattr(permission, key))
    details = ChainDetails(
        limits={
            "local": configured.model_dump(mode="json"),
            "hosted": hosted,
            "source": "effective_profile capped by supplied permission for hosted calls only",
            "calls_reserved": len(calls),
            "tokens_reserved": sum(int(cast(int, c["reserved_tokens"])) for c in calls),
            **(
                {
                    "accounting_kind": "estimated",
                    "estimator": profile.accounting.estimator,
                    "campaign_id": profile.accounting.campaign_id,
                    "purpose": profile.accounting.purpose,
                    "no_guaranteed_token_or_financial_cap": True,
                    "actual_plan_deduction": "unknown",
                }
                if profile.accounting
                else {}
            ),
        },
        counts={
            "claims": len({i for o in outcomes for i in o.claim_ids}),
            "failed_claims": len({i for o in outcomes for i in o.failed_claim_ids}),
            "candidates": len({o.candidate_id for o in outcomes if o.candidate_id is not None}),
            "cards": len({(o.note_id, o.card_key) for o in outcomes if o.card_key is not None}),
            "cards_affected_by_failed_claims": sum(bool(o.failed_claim_ids) for o in outcomes),
            "selected_cards": len(exported_refs),
        },
        outcomes=tuple(outcomes),
        processing_outcomes=tuple(processing),
        reuse=dict(Counter(str(row["reuse"]) for rows in stages.values() for row in rows if "reuse" in row)),
    )
    report = PipelineReport(
        format="latinitas-pipeline-report",
        version=profile.version,
        run_id=str(execution["run_id"]),
        profile_sha256=digest(profile),
        effective_profile=profile,
        source_units=SourceUnits(
            selected=len(works), attempted=len(works - deferred_work), deferred=len(deferred_work)
        ),
        stage_counts=cast(dict[StageState, int], dict(stage_counts)),
        outcomes=tuple(Outcome(**o.model_dump(include=set(Outcome.model_fields))) for o in outcomes),
        calls=tuple(str(c["call_id"]) for c in calls),
        decision_ids=tuple(sorted(decisions)),
        receipt_ids=tuple(str(e["receipt_id"]) for e in exports),
        permission_sha256=permission_sha256,
        complete=bool(exports)
        and not processing
        and not deferred_work
        and not any(o.outcome == "deferred" for o in outcomes)
        and not any(stage_counts[s] for s in ("pending", "running", "failed", "cancelled", "unknown", "deferred"))
        and execution.get("status") == "completed",
    )
    return {
        **execution,
        "installed_handoff": [h.model_dump(mode="json") for h in handoffs],
        **(
            {}
            if delegated is None
            else {
                "undetermined": [ref.model_dump() for ref in undetermined],
                "delegation": run_report(delegated, cards, source),
            }
        ),
        "outcome_report": Reporting(schema_version=REPORT_SCHEMA, record=report, details=details).model_dump(
            mode="json"
        ),
    }


def _card_outcome(
    card: Rendered,
    kind: OutcomeClass,
    reason: str,
    entry_links: dict[str, str],
    pattern_links: dict[str, str],
    decisions: set[str],
    findings: list[dict[str, object]],
    adaptive: Callable[[tuple[Check, ...]], AdaptiveChain] | None,
) -> ChainOutcome:
    claims = {
        # Count a shared linguistic assertion once even when cards attach
        # different corroborating evidence. Decision commitments stay unchanged.
        a.id: digest((card.binding.source_scope, card.binding.source_identity, a.model_dump(exclude={"evidence"})))
        for a in card.claims.assertions
    }
    failed: set[str] = set()
    alternatives = {s for a in card.claims.assertions for s in a.alternatives}
    objections: set[str] = set()
    evidence = {f"{e.source}: {e.reference} ({e.version})" for a in card.claims.assertions for e in a.evidence}
    related: set[str] = set()
    limitations: set[str] = set()
    checks, evidence_reason = current_evidence(card)
    for row in findings:
        answer = row.get("answer")
        if isinstance(answer, dict):
            alternatives.update(cast(list[str], answer.get("alternatives", [])))
            objections.update(cast(list[str], answer.get("objections", [])))
            limitations.add("Provider findings are transport evidence, not linguistic acceptance.")
    for destination in card.claims.decisions:
        try:
            decision, _ = destination.reader.read(destination.path)
            decisions.add(decision.decision_id)
            related.add(decision.decision_id)
            related.update(decision.stage_ids)
            for check in decision.checks:
                alternatives.update(check.alternatives)
                objections.update(check.objections)
                if check.result == "fail":
                    failed.update(claims[i] for i in check.assertion_ids if i in claims)
                if check.result != "pass":
                    limitations.add(f"{check.method}: {check.result}")
        except (OSError, ValueError, TypeError):
            limitations.add("No current readable acceptance decision.")
    assessment = card.claims.assess()
    policy_id, policy_version = card.versions.policy, card.claims.decisions[0].reader.policy_revision
    policy_sha256 = card.versions.policy_sha256
    if card.claims.delegated is not None:
        # Agents' open objections are shown beside every acceptance, also a human one; `delegation` lists closed ones.
        # The digest keeps two objections apart if redaction makes their texts equal.
        objections.update(
            f"{ORIGIN} {digest(o)} {o.session_id}: {o.text}" for o in split_objections(card.claims.delegated.verdict)[0]
        )
    delegated = _agents_accept(card)
    if delegated is not None:
        accepted = delegated.decision
        decisions.add(accepted.decision_id)
        related.update((accepted.decision_id, accepted.mandate_id))
        limitations.add(NOTICES["en"])
        policy_id, policy_version, policy_sha256 = "delegated-review", "1", accepted.policy_sha256
    entries = (
        [card.objective.entry]
        if isinstance(card.objective, FormObjective)
        else sorted({b.entry for b in card.objective.selection.bindings})
    )
    links = [entry_links[e] for e in entries]
    if not isinstance(card.objective, FormObjective):
        links.append(pattern_links[card.objective.selection.pattern])
    hold: Hold = "none"
    if kind == "processing_failed":
        hold = "processing"
    elif kind == "withheld":
        policy = reason in ("policy_not_enabled", "policy_withdrawn")
        if policy and evidence_reason == "accepted":
            hold = "policy_only" if reason == "policy_not_enabled" else "policy_withdrawn"
        elif reason == "installed_content_unresolved":
            hold = "installed_content"
        elif reason == WAITS_FOR_REPAIR or (card.claims.delegated is not None and reason != "human_refused"):
            hold = "delegated_review"
        elif (evidence_reason if policy else reason) in STALE:
            hold = "implementation"
        else:
            hold = "linguistic"
    if hold != "none":
        action = NEXT_ACTIONS[hold]
    elif kind in ("exported", "accepted_unselected"):
        action = NEXT_ACTIONS["accepted"]
    else:
        action = NEXT_ACTIONS[kind]
    review, guidance = describe(
        card,
        installed_content_unresolved=reason == "installed_content_unresolved",
        waits_for_repair=reason == WAITS_FOR_REPAIR,
    )
    try:
        # Only analysis that passed the bound diagnostic reader; a broken record shows no resolution.
        diagnostics = diagnostic_checks(card)
        resolution = resolution_report(
            (e for c in diagnostics for e in c.evidence),
            binding=card.binding,
            versions=card.versions,
            assertions=card.claims.assertions,
            checks=diagnostics,
            cells=card.claims.decisions[0].reader.cells,
            objective=card.objective,
            presentation_config=card.presentation_config,
        )
    except ValueError:
        resolution = None
    return ChainOutcome(
        source_identity=card.binding.source_identity,
        candidate_id=digest(card.objective),
        card_key=card.claims.card_key,
        note_id=card.claims.note_id,
        outcome=kind,
        reason=_reason(reason),
        related_ids=tuple(sorted(related)),
        source_links=tuple(links),
        origin=assessment.origin,
        policy_id=policy_id,
        policy_version=policy_version,
        policy_sha256=policy_sha256,
        claim_ids=tuple(sorted(claims.values())),
        failed_claim_ids=tuple(sorted(failed)),
        alternatives=tuple(sorted(alternatives)),
        objections=tuple(sorted(objections)),
        evidence=tuple(sorted(evidence)),
        limitations=tuple(sorted(limitations)),
        example=card.prompt,
        preview_prompt=card.prompt,
        preview_answer=card.answer,
        hold=hold,
        claims=tuple(_claim(a, claims[a.id], checks) for a in card.claims.assertions),
        next_action=action,
        review=review,
        guidance=guidance,
        cltk_resolution=resolution,
        adaptive_chain=adaptive(checks) if adaptive else None,
    )


def _claim(assertion: Assertion, claim_id: str, checks: tuple[Check, ...]) -> ClaimOutcome:
    own = [c for c in checks if assertion.id in c.assertion_ids]
    failed = [c for c in own if c.result == "fail"]
    passed = [c for c in own if c.result == "pass"]
    open_checks = [c for c in own if c.result not in ("pass", "fail")]
    return ClaimOutcome(
        claim_id=claim_id,
        assertion_id=assertion.id,
        kind=assertion.kind,
        state="conflicting" if failed else "supported" if own and not open_checks else "unchecked",
        applicable_evidence=tuple(
            sorted({f"{e.source}: {e.reference} ({e.version})" for c in passed for e in c.evidence})
        ),
        conflicting_evidence=tuple(sorted({f"{c.method}: {o}" for c in failed for o in c.objections or (c.result,)})),
        open_findings=tuple(
            sorted({f"{c.method}: {o}" for c in open_checks for o in c.objections or (c.result,)})
            or (() if own else ("no current check",))
        ),
    )


def readable(report: dict[str, object]) -> str:
    """Reason groups with one representative example; terminal controls stay escaped."""
    if "outcome_report" not in report:
        return "Legacy execution diagnostics only; no versioned outcome report. Use --json."
    view = Reporting.read_json(canonical(report["outcome_report"]))
    model, details = view.record, view.details
    groups: dict[tuple[str, ...], list[OutcomeDetails]] = {}
    for outcome in details.outcomes:
        key = (outcome.outcome, outcome.reason, outcome.origin, outcome.policy_id, outcome.policy_version)
        groups.setdefault(key, []).append(outcome)
    lines = [
        f"Pipeline {model.run_id} (report v{view.schema_version}, profile v{model.version})",
        "Yield: " + ", ".join(f"{n} {k}" for k, n in details.counts.items()),
        "Source work (recipe/objective units): " + json.dumps(model.source_units.model_dump()),
        "Stages: " + json.dumps(model.stage_counts),
        "Limits: " + json.dumps(details.limits),
        "Selection: " + json.dumps(model.effective_profile.selection.model_dump()),
        "Reuse (analysis/provider operations this invocation): " + json.dumps(details.reuse),
        "Validated receipt IDs: " + ", ".join(model.receipt_ids),
        "Unresolved installed content: "
        + (
            json.dumps([h.model_dump() for h in _HANDOFFS.validate_json(canonical(report["installed_handoff"]))])
            if "installed_handoff" in report
            else "not assessed in this snapshot"
        ),
        IMPORT_ACTION,
        str(report.get("coverage_limit", "")),
    ]
    if "delegation" in report:
        lines.append("Delegated agent review: " + json.dumps(report["delegation"], ensure_ascii=True))
        lines.append("Undetermined until a file is restored: " + json.dumps(report.get("undetermined", [])))
    for (kind, reason, origin, policy, version), examples in sorted(groups.items()):
        example = examples[0]
        lines.extend(
            (
                f"{len(examples)} {kind}: {reason}",
                "  Example: " + json.dumps(example.example, ensure_ascii=True),
                "  Sources: " + ", ".join(example.source_links),
                f"  Origin: {origin}; policy: {policy}/{version}",
                "  Alternatives: " + json.dumps(sorted({v for o in examples for v in o.alternatives})),
                "  Objections: " + json.dumps(sorted({v for o in examples for v in o.objections})),
                "  Evidence: " + json.dumps(sorted({v for o in examples for v in o.evidence})),
                "  Limitations: " + json.dumps(sorted({v for o in examples for v in o.limitations})),
            )
        )
    lines.extend(
        (
            "Processing problems (not linguistic rejections): " + json.dumps(details.processing_outcomes),
            "File export only; not applied to Anki. No mandatory per-card review.",
        )
    )
    return "\n".join(map(terminal, lines))


def terminal(line: str) -> str:
    """Show control, format and separator characters, including bidi overrides, as \\uXXXX on the terminal."""
    return "".join(c if c == " " or unicodedata.category(c)[0] not in "CZ" else f"\\u{ord(c):04x}" for c in line)
