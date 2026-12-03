"""Report schema 7: each profile-v4 card's adaptive chain, derived from durable records.

The view reads the disclosed graph, the card's stored root and the call v3 ledger, plus stage rows
(this invocation's, or card-bound saved records) for skip reasons and reuse. It never dispatches,
re-analyzes or changes eligibility. Schema validity and stage agreement are not Latin correctness;
the fixed status texts say what happened and what to do, never how likely the card is to be right.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Literal, Self, get_args

from pydantic import Field, model_validator

from .acceptance_records import Check, Hash, Record, Text, digest
from .adaptive_preparation import REFERENCE_SOLVED, RULE_ONLY_REASON
from .adaptive_recipes import AdaptiveGraph
from .adaptive_runtime import card_key, stored_root
from .pipeline_consumers import Rendered

type Count = Annotated[int, Field(ge=0, strict=True)]
type ChainStatus = Literal[
    "zero_call",
    "agreement",
    "latin_contradiction",
    "unresolved",
    "format_failure",
    "unsupported_latin",
    "missing_resources",
    "budget_or_permission_denied",
    "request_byte_limit",
    "unknown_outcome",
    "not_evaluated",
]

# Fixed (explanation, action) per status; reports never carry provider prose here.
STATUS_TEXT: dict[str, tuple[str, str]] = {
    "zero_call": (
        "No model stage by design: a rule-only recipe or a reference-solved phrase. Its rule checks and "
        "whole-card review still decide.",
        "None.",
    ),
    "agreement": (
        "Both stages answered and agree with the card claims they cover. Agreement is not acceptance; "
        "claims the stages do not cover keep their own checks or whole-card review.",
        "Check the remaining claims; agreement alone never accepts the card.",
    ),
    "latin_contradiction": (
        "A stage answer contradicts a card claim it covers, so the card's Latin or the model may be wrong.",
        "Check the conflicting claim against source and references; correct the inputs in a new run, "
        "or leave the card withheld.",
    ),
    "unresolved": (
        "A stage abstained, or the answers could not be compared with the card claims; nothing was decided.",
        "Leave the card withheld, or review the complete card with independent evidence.",
    ),
    "format_failure": (
        "A stage's output broke the answer format or contract; this is not a Latin judgement.",
        "Check the route and model; the failed stage never restarts in this run, so start a new run.",
    ),
    "unsupported_latin": (
        "Withheld before any call: the card's Latin facts are unsupported, incomplete or contradictory.",
        "Correct or complete the source entry, pattern or objective, then start a new run.",
    ),
    "missing_resources": (
        "A required resource is missing, unreachable or unusable: CLTK analysis, endpoint, credential or route "
        "capability.",
        "Provide the resource, then resume; a failed stage, or analysis bound to other resources, needs a new run.",
    ),
    "budget_or_permission_denied": (
        "Budget, permission, token accounting (no installed adapter qualifies a token bound), deadline, safety "
        "screening or the stage's allowance in this run denied dispatch.",
        "Supply a current permission or budget and resume where it applies; a missing token bound has no installed "
        "fix, and a spent or failed stage needs a new run.",
    ),
    "request_byte_limit": (
        "The stage request or its next correction would exceed the 16,384-byte cap, so that request was not sent.",
        "Shorten the supplied evidence or contexts, then start a new run.",
    ),
    "unknown_outcome": (
        "A call's outcome is unknown, so its route stopped and the call stays charged; this is not a "
        "linguistic rejection.",
        "Reconcile or abandon the call with pipeline reconcile-call; profile v4 never re-dispatches it, "
        "so continuing this card needs a new run.",
    ),
    "not_evaluated": (
        "Not evaluated: deferred, cancelled, offline, a prerequisite is missing or invalid, or the card's "
        "inputs, profile or graph changed after its stages ran, so nothing was reused or re-sent.",
        "Resume the run; after changed inputs, profile or resources, start a new run.",
    ),
}
PURPOSES = {
    "form_translation": "translate one fixed form for the selected sense",
    "ppp_translation": "translate one confirmed perfect passive participle for the selected sense",
    "phrase_translation": "translate the exact phrase",
    "phrase_recognition": "determine the requested contextual distinction of the target constituent",
    "phrase_form_cloze": "supply the blanked form in context",
}
STAGE_PURPOSE = {
    "propose": "Proposal: ",
    "counter_check": "Blind counter-check of the same root task, without the proposal: ",
}
FORMAT = frozenset(
    {
        "malformed_output",
        "contract_violation",
        "empty_output",
        "fenced_output",
        "incomplete_output",
        "invalid_envelope",
        "duplicate_or_nonfinite",
        "lenient_library_parse",
        "library_rejected_output",
        "correction_limit",
        "correction_history_mismatch",
        "tools_or_refusal",
        "identity_override",
    }
)
DENIED = frozenset(
    {
        "budget_exhausted",
        "permission_or_scope",
        "usage_review_required",
        "unsafe_content",
        "legacy_hosted_run_requires_new_run",
        "estimated_runtime_not_qualified",
        "card_budget_exhausted",
        "chain_deadline",
        "unexpected_sdk_request",
        "accounting_mode_conflict",
        "missing_applicable_pricing",
        "missing_token_bound",
        "invalid_token_bound",
        "unsupported_prompt_version",
    }
)
RESOURCES = frozenset(
    {
        "missing_endpoint",
        "missing_runtime_credential",
        "processing_unavailable",
        "transient",
        "unsupported_output_schema",
        "cltk_analysis_unavailable",
        "attested_morphology_resource_unavailable",
    }
)
UNKNOWN = frozenset({"transport_interrupted", "deadline_exceeded", "local_persistence_failed", "unreconciled_call"})


def reason_code(reason: str) -> str:
    """A fixed code for a stage reason; preparation messages may quote source text and are never shown."""
    reason = reason.removeprefix("correction_not_sent:")  # A refused correction keeps its refusal's class.
    if reason.startswith("withheld: "):
        detail = reason.removeprefix("withheld: ")
        code = detail.split(":", 1)[0]
        if code in RESOURCES:
            return code
        return "prepared_root_changed" if detail.startswith("prepared root changed") else "withheld_before_call"
    return reason if re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", reason) else "source_or_evidence_unavailable"


def stage_status(state: str, reason: str | None) -> ChainStatus | None:
    """The status of one stage outcome; None when it succeeded."""
    if state == "succeeded":
        return None
    code = reason_code(reason or state)
    if code in (RULE_ONLY_REASON, REFERENCE_SOLVED):
        return "zero_call"
    if code == "request_byte_limit":
        return "request_byte_limit"
    if state == "unknown" or code in UNKNOWN:
        return "unknown_outcome"
    if code == "abstained":
        return "unresolved"
    if code in FORMAT:
        return "format_failure"
    if code in DENIED:
        return "budget_or_permission_denied"
    if code in RESOURCES:
        return "missing_resources"
    if code == "withheld_before_call":
        return "unsupported_latin"
    return "not_evaluated"


type StageState = Literal["succeeded", "failed", "unknown", "deferred", "cancelled", "not_requested", "not_run"]


class ChainEvidence(Record):
    id: Text
    kind: Literal["source", "analyzer-hypothesis"]
    source: Text
    reference: Text
    version: Text


class ChainStage(Record):
    name: Literal["propose", "counter_check"]
    role: Literal["proposal", "counter_check"]
    purpose: Text
    prompt: Text
    request_schema_sha256: Hash
    answer_schema_sha256: Hash
    endpoint_sha256: Hash
    route_sha256: Hash
    max_corrections: Count
    max_presend_retries: Count
    state: StageState
    reason: Text | None
    status: ChainStatus | None
    reuse: Literal["reused", "processed", "not_processed"] | None
    sends: Count
    corrections: Count
    transport_attempts: Count
    call_ids: tuple[Text, ...]


class AdaptiveChain(Record):
    """One card's chain: purpose, skips, attempts, identities and a fixed status; never acceptance."""

    recipe: Text
    recipe_contract: Literal["adaptive-recipes/1"]
    interpretation: Literal["unused"]
    mapper: Literal["adaptive-assertions/1"]
    graph_sha256: Hash
    producer: Text
    analyzer: Text | None
    analysis_configuration_sha256: Hash
    max_request_bytes: Count
    max_card_sends: Count
    max_card_attempts: Count
    root_task_sha256: Hash | None
    evidence_registry_sha256: Hash | None
    stage_request_sha256: Hash | None
    evidence: tuple[ChainEvidence, ...]
    skip: Text | None
    stages: tuple[ChainStage, ...]
    status: ChainStatus
    explanation: Text
    action: Text
    authority: Literal["not_acceptance"]

    @model_validator(mode="after")
    def fixed_text(self) -> Self:
        if (self.explanation, self.action) != STATUS_TEXT[self.status] or any(
            s.purpose != STAGE_PURPOSE[s.name] + PURPOSES.get(self.recipe, "") for s in self.stages
        ):
            raise ValueError("adaptive_chain_text_mismatch")
        return self


def chain(
    root: Path,
    card: Rendered,
    graph: AdaptiveGraph,
    calls: list[dict[str, object]],
    rows: dict[str, dict[str, object]],
    checks: tuple[Check, ...],
) -> AdaptiveChain:
    """Project one v4 card from its graph, stored root, ledger calls and its stage rows."""
    try:
        task = stored_root(root, card)
    except (OSError, ValueError):
        task = None  # Skipped before preparation, or never planned in this run.
    key = card_key(card)
    graph_sha256 = digest(graph)
    own = [c for c in calls if c.get("version") == 3 and c.get("card_key") == key]
    stages = []
    for row_stage in graph.stages:
        mine = [c for c in own if c["stage"] == row_stage.name]
        sent = [c for c in mine if c.get("reason") != "not_dispatched"]
        row = rows.get(row_stage.name)
        current = task is not None and any(
            (c["state"], c["graph_sha256"], c["root_task_sha256"], c["stage_request_sha256"])
            == ("succeeded", graph_sha256, task.root_task_sha256, task.stage_request_sha256)
            for c in mine
        )
        if row is not None:
            state, reason = str(row.get("state", "succeeded")), row.get("reason")
            # A rebuilt row from a saved stage record names no call: its stage's latest call is the failure.
            prior = next((c for c in mine if c["call_id"] == row.get("call_id")), mine[-1] if mine else None)
            # A resumed, unchanged stage reports its original failure; changed bindings stay not evaluated.
            if (
                reason == "chain_not_restartable"
                and task is not None
                and prior is not None
                and (prior["graph_sha256"], prior["root_task_sha256"]) == (graph_sha256, task.root_task_sha256)
            ):
                reason = prior.get("reason") or prior["state"]
        elif current:
            state, reason = "succeeded", None
        elif mine and mine[-1]["state"] != "succeeded":
            last = mine[-1]
            state = "unknown" if last["state"] in ("prepared", "sent") else str(last["state"])
            reason = last.get("reason")
        else:
            # Never run, or only succeeded under other bindings: an old answer is not this card's chain.
            state, reason = "not_run", None
        if state not in get_args(StageState.__value__):
            state = "unknown"  # A stored record with a state no chain writes (pending, running) is not trusted.
        reason_text = str(reason) if reason is not None else None
        stages.append(
            ChainStage(
                name=row_stage.name,
                role=row_stage.role,
                purpose=STAGE_PURPOSE[row_stage.name] + PURPOSES[graph.recipe],
                prompt=row_stage.prompt,
                request_schema_sha256=row_stage.request_schema_sha256,
                answer_schema_sha256=row_stage.answer_schema_sha256,
                endpoint_sha256=row_stage.endpoint_sha256,
                route_sha256=row_stage.route_sha256,
                max_corrections=row_stage.max_corrections,
                max_presend_retries=row_stage.max_presend_retries,
                state=state,  # type: ignore[arg-type]
                reason=reason_code(reason_text) if reason_text is not None else None,
                status=stage_status(state, reason_text),
                reuse=row.get("reuse") if row is not None else None,  # type: ignore[arg-type]
                sends=len({(c["stage_id"], c["step"]) for c in sent}),
                corrections=max((int(str(c["step"])) for c in sent), default=0),
                transport_attempts=sum(int(str(c["attempts"])) for c in mine),
                call_ids=tuple(str(c["call_id"]) for c in mine),
            )
        )
    skipped = next((r for r in rows.values() if r.get("state") == "not_requested"), None)
    skip: str | None
    if skipped:
        skip = reason_code(str(skipped["reason"]))
    elif graph.stages:
        skip = None
    else:
        skip = RULE_ONLY_REASON
    found: ChainStatus | None
    if skip is not None:
        found = stage_status("not_requested", skip)
    else:
        found = next((s.status for s in stages if s.status is not None), None)
    status: ChainStatus
    if found is not None:
        status = found
    else:
        # Both stages succeeded: the card's semantic comparison check decides what they showed, nothing more.
        results = {c.result for c in checks if c.method == "semantic_comparison"}
        if "fail" in results:
            status = "latin_contradiction"
        elif results == {"pass"}:
            status = "agreement"
        elif results:
            status = "unresolved"
        else:
            status = "not_evaluated"
    analyze = rows.get("analyze")
    if (
        status == "not_evaluated"
        and analyze is not None
        and analyze.get("state") == "failed"
        and reason_code(str(analyze.get("reason"))) in RESOURCES
    ):
        status = "missing_resources"  # The analysis this run needs is unavailable: the stages never had a root.
    explanation, action = STATUS_TEXT[status]
    return AdaptiveChain(
        recipe=graph.recipe,
        recipe_contract=graph.recipe_contract,
        interpretation=graph.interpretation,
        mapper=graph.mapper,
        graph_sha256=graph_sha256,
        producer=card.versions.producer,
        analyzer=card.versions.analyzer,
        analysis_configuration_sha256=graph.analysis_configuration_sha256,
        max_request_bytes=graph.max_request_bytes,
        max_card_sends=graph.max_card_sends,
        max_card_attempts=graph.max_card_attempts,
        root_task_sha256=task.root_task_sha256 if task else None,
        evidence_registry_sha256=task.evidence_registry_sha256 if task else None,
        stage_request_sha256=task.stage_request_sha256 if task else None,
        evidence=tuple(
            ChainEvidence(
                id=i.id,
                kind=i.kind,
                source=i.evidence.source,
                reference=i.evidence.reference,
                version=i.evidence.version,
            )
            for i in (task.request.evidence if task else ())
        ),
        skip=skip,
        stages=tuple(stages),
        status=status,
        explanation=explanation,
        action=action,
        authority="not_acceptance",
    )
