"""Fixed review guidance and complete current-card context; neither authorizes acceptance."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Literal, Self, cast

from pydantic import model_validator

from .acceptance import assess_evidence, check_envelope
from .acceptance_records import Assertion, Binding, Check, Hash, Record, Text, Versions, decode_json, digest
from .claim_review import Evidence

if TYPE_CHECKING:
    from .pipeline_consumers import Rendered


type Category = Literal[
    "setup",
    "linguistic",
    "implementation",
    "policy_only",
    "policy_withdrawn",
    "installed_content",
    "delegated_review",
    "none",
]


class Omission(Record):
    kind: Literal["objective-explanation"]
    reason: Literal["optional_not_presented"]
    text: str


class ReviewCard(Record):
    presentation: Literal["legacy", "answer-only", "supported-details"]
    reviewed_sha256: Hash
    binding: Binding
    versions: Versions
    assertions: tuple[Assertion, ...]
    analysis_sha256: Hash | None
    analyzer_evidence: tuple[Evidence, ...]
    omissions: tuple[Omission, ...]

    @model_validator(mode="after")
    def bound_digest(self) -> Self:
        if self.reviewed_sha256 != digest({"binding": self.binding, "assertions": self.assertions}):
            raise ValueError("review_card_digest_mismatch")
        return self


class Guidance(Record):
    category: Category
    reason: Text
    explanation: Text
    recommended_action: Text

    @model_validator(mode="after")
    def fixed_wording(self) -> Self:
        if self.explanation != EXPLANATIONS[self.category] or self.recommended_action != ACTIONS[self.category]:
            raise ValueError("review_guidance_wording_mismatch")
        return self


STALE = frozenset(
    {"stale_evidence", "binding_mismatch", "origin_mismatch", "missing_check_artifact", "invalid_review_provenance"}
)
# An accepted card whose note has another card with a damaged decision file.
WAITS_FOR_REPAIR = "note_waits_for_repair"
EXPLANATIONS = {
    "setup": "The required analyzer could not supply usable evidence. This is not a linguistic rejection.",
    "linguistic": "A claim taught by this card is unchecked, uncertain or contradicted.",
    "implementation": "Saved evidence is missing, stale or inconsistent with the current card.",
    "policy_only": "The evidence checks passed, but automatic acceptance policy is not enabled.",
    "policy_withdrawn": "The evidence checks passed, but the automatic acceptance policy was withdrawn.",
    "installed_content": "A previously installed copy needs manual resolution before this card can be exported.",
    "delegated_review": "The rules for delegated review withhold this card. The reason code names the first rule "
    "that is not met, or says that the note waits for the repair of a damaged file.",
    "none": "This card has no unresolved acceptance hold.",
}
ACTIONS = {
    "setup": "Check the installed CLTK/Stanza packages and explicitly provisioned local models, then resume analysis. "
    "Do not approve the card to bypass missing analyzer evidence.",
    "linguistic": "Check the complete card against the source and references below; correct inputs and rerun, "
    "or explicitly review every current assertion with independent evidence. Leave unresolved cards withheld.",
    "implementation": "Rebuild current analysis and checks, then request a fresh packet before reviewing.",
    "policy_only": "No card-by-card action is required. Leave the card withheld; automatic acceptance needs "
    "separate qualification and maintainer enablement.",
    "policy_withdrawn": "Leave the card withheld and check installed_handoff for previously exported copies.",
    "installed_content": "Resolve the previously installed note manually; see installed_handoff.",
    "delegated_review": "See delegation in the report for objections, refusals and damaged files. Restore a damaged "
    "file and never delete it. Without damage, record another delegated review or review the card yourself.",
    "none": "No acceptance review is required; selection and export permissions still apply.",
}


def current_evidence(card: Rendered) -> tuple[tuple[Check, ...], str]:
    """Read current checks without letting a disabled policy mask a failed evidence check."""
    destination = card.claims.decisions[0]
    reader = destination.reader
    try:
        decision, _ = reader.read(destination.path)
        reason = assess_evidence(
            decision,
            root=reader.root,
            binding=reader.binding,
            versions=reader.versions,
            assertions=reader.assertions,
            cells=reader.cells,
        ).reason
        if reason == "accepted" and not reader.current_checks(decision):
            reason = "stale_evidence"
        return (() if reason in STALE else decision.checks), reason
    except (OSError, ValueError, TypeError):
        return (), "stale_evidence"


def diagnostic_checks(card: Rendered) -> tuple[Check, ...]:
    """Read bound analysis for display, independently of the selected decision's authority."""
    from .pipeline_consumers import Analysis

    reader = card.claims.decisions[0].reader
    try:
        data = card.analysis_path.read_bytes()
        metadata = decode_json((reader.root / "analysis-contexts" / card.analysis_path.name).read_bytes())
        if not isinstance(metadata, dict) or metadata.get("analysis_digest") != hashlib.sha256(data).hexdigest():
            return ()
        analysis = Analysis.read_json(data)
        if (analysis.binding, analysis.versions, analysis.assertions) != (
            card.binding,
            card.versions,
            card.claims.assertions,
        ):
            return ()
        if len(analysis.stage_ids) != len(analysis.checks) or {c.id for c in analysis.checks} != {
            a.id for a in card.claims.assertions
        }:
            return ()
        assertions = {a.id: a for a in card.claims.assertions}
        for check in analysis.checks:
            envelope = check_envelope(
                card.binding, card.versions, "rule", (assertions[check.id],), reference_constraints=check.evidence
            )
            if digest(envelope) != check.input_sha256:
                return ()
        decision = reader.decide_automatic(checks=analysis.checks, stage_ids=analysis.stage_ids)
        reason = assess_evidence(
            decision,
            root=reader.root,
            binding=reader.binding,
            versions=reader.versions,
            assertions=reader.assertions,
            cells=reader.cells,
        ).reason
        return () if reason in STALE else analysis.checks
    except (OSError, ValueError, TypeError, KeyError):
        return ()


def describe(
    card: Rendered, *, installed_content_unresolved: bool = False, waits_for_repair: bool = False
) -> tuple[ReviewCard, Guidance]:
    from .pipeline_consumers import FormObjective, review_analysis_sha256, reviewed_sha256
    from .production_contracts import omissions

    checks, evidence_reason = current_evidence(card)
    analysis_checks = diagnostic_checks(card)
    current = card.claims.assess()
    category: Category
    reason = evidence_reason if current.reason in ("policy_not_enabled", "policy_withdrawn") else current.reason
    if installed_content_unresolved:
        category, reason = "installed_content", "installed_content_unresolved"
    elif waits_for_repair:
        category, reason = "delegated_review", WAITS_FOR_REPAIR
    elif current.eligible:
        category = "none"
    elif card.claims.delegated is not None and current.reason != "human_refused":
        category = "delegated_review"
    elif any(
        o.startswith("cltk_unavailable:") or o == "processing_unavailable"
        for c in analysis_checks or checks
        for o in c.objections
    ):
        category, reason = "setup", "processing_unavailable"
    elif evidence_reason in STALE and current.reason != "human_refused":
        category = "implementation"
    elif evidence_reason == "accepted" and current.reason in ("policy_not_enabled", "policy_withdrawn"):
        category, reason = (
            "policy_only" if current.reason == "policy_not_enabled" else "policy_withdrawn",
            current.reason,
        )
    else:
        category = "linguistic"
    context = ReviewCard(
        presentation=cast(
            Literal["legacy", "answer-only", "supported-details"], card.production_presentation or "legacy"
        ),
        reviewed_sha256=reviewed_sha256(card.binding, card.claims.assertions),
        binding=card.binding,
        versions=card.versions,
        assertions=card.claims.assertions,
        analysis_sha256=review_analysis_sha256(card.analysis_path),
        analyzer_evidence=tuple(
            dict.fromkeys(e for c in analysis_checks for e in c.evidence if e.source == "bound-cltk-comparison")
        ),
        omissions=tuple(
            Omission.model_validate(o) for o in omissions(card.objective) if card.production_presentation is not None
        )
        if isinstance(card.objective, FormObjective)
        else (),
    )
    return context, Guidance(
        category=category, reason=reason, explanation=EXPLANATIONS[category], recommended_action=ACTIONS[category]
    )
