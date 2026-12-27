"""Explicit whole-card human review of pipeline cards.

An agent may prepare the evidence file; only the reviewing person supplies the
decision, reviewer, reason and attestation. Identity is self-asserted, not
authenticated, and the attestation flag is procedural: the tool cannot tell a person
from an agent. Recording writes the decision and its stage records and, on
orchestrated runs, refreshes the derived reports; no policy, source or Anki change.
Other human decisions keep their own reader rules.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, cast

from pydantic import Field

from .acceptance import assess, check_envelope, load_stage, reusable_stage, save_acceptance, save_stage, stage_artifact
from .acceptance_records import (
    Acceptance,
    Assertion,
    Binding,
    Check,
    Hash,
    Human,
    Record,
    Text,
    Versions,
    canonical,
    digest,
)
from .claim_review import Evidence
from .cltk_resolution import reuses_analysis
from .delegation_store import load_folder, next_time
from .pipeline_batches import run_lock
from .pipeline_consumers import Rendered, current_cards, load_run, review_analysis_sha256, review_path, reviewed_sha256
from .pipeline_consumers import review_run_id as run_id
from .review_guidance import describe

type Decision = Literal["accepted", "withheld"]
REVIEW_REASONS: dict[str, str] = {"accepted": "human-review-1-accepted", "withheld": "human-review-1-withheld"}
INVALID = "invalid_review_provenance"
ATTESTATION = (
    "The named reviewer states that they personally reviewed this exact complete card content and made this "
    "decision. The identity is self-asserted, not authenticated."
)


class PreparedBy(Record):
    kind: Literal["human", "agent"]
    identity: Text


class ReviewEvidenceFields(Record):
    format: Literal["latinitas-human-review-evidence"]
    run_id: Hash
    note_id: Text
    card_key: Text
    reviewed_sha256: Hash
    prepared_by: PreparedBy
    evidence: tuple[Evidence, ...] = Field(min_length=1)


class ReviewEvidence(ReviewEvidenceFields):
    version: Literal[1]


class AnalysisReviewEvidence(ReviewEvidenceFields):
    version: Literal[2]
    analysis_sha256: Hash | None


class ReviewProvenance(Record):
    format: Literal["latinitas-human-review-provenance"]
    version: Literal[1]
    run_id: Hash
    note_id: Text
    card_key: Text
    reviewed_sha256: Hash
    decision: Decision
    reviewer: Text
    reason: Text
    attestation: Text
    evidence_file: ReviewEvidence | AnalysisReviewEvidence
    check_input_sha256s: tuple[Hash, ...]


def review_checks(
    binding: Binding,
    versions: Versions,
    assertions: tuple[Assertion, ...],
    decision: Decision,
    evidence: ReviewEvidence | AnalysisReviewEvidence,
) -> tuple[Check, ...]:
    """One human check per assertion; a withheld card leaves every claim unresolved."""
    return tuple(
        Check(
            id=f"human-review:{a.id}",
            assertion_ids=(a.id,),
            method="human",
            version=versions.checker,
            result="pass" if decision == "accepted" else "unresolved",
            evidence=evidence.evidence,
            alternatives=(),
            objections=(),
            input_sha256=digest(check_envelope(binding, versions, "human", (a,))),
        )
        for a in assertions
    )


def _analysis_evidence(path: Path) -> tuple[Evidence, ...]:
    from .pipeline_consumers import Analysis

    if not path.exists():
        return ()
    return tuple(e for c in Analysis.read_json(path.read_bytes()).checks for e in c.evidence)


def provenance_reason(root: Path, decision: Acceptance) -> str | None:
    """Verify a review created here; None for any other decision.

    The versioned reason or a provenance-format stage marks this operation's
    decisions, so provenance cannot be dropped or attached to another decision.
    """

    def marked(identity: str) -> bool:
        try:
            artifact = stage_artifact(root, load_stage(root, identity))
        except (ValueError, OSError, TypeError, KeyError):
            return False  # Other readers report a legacy decision's broken stages.
        return isinstance(artifact, dict) and artifact.get("format") == "latinitas-human-review-provenance"

    if decision.reason not in REVIEW_REASONS.values():
        return INVALID if any(marked(i) for i in decision.stage_ids) else None
    try:
        *check_ids, identity = decision.stage_ids
        stage = load_stage(root, identity)
        record = ReviewProvenance.read_json(canonical(stage_artifact(root, stage)))
        reusable_stage(
            root, identity, binding=decision.binding, versions=decision.versions, input_sha256=digest(record)
        )
        evidence = record.evidence_file
        if isinstance(evidence, AnalysisReviewEvidence):
            reference = digest({"note": record.note_id, "card": record.card_key})
            analysis = root / "analyses" / (reference + ".json")
            if evidence.analysis_sha256 != review_analysis_sha256(analysis) or reuses_analysis(
                evidence.evidence, _analysis_evidence(analysis)
            ):
                return INVALID
        checks = review_checks(decision.binding, decision.versions, decision.assertions, record.decision, evidence)
        current = run_id(root)
        if (
            decision.origin != "human"
            or record.attestation != ATTESTATION
            or decision.human
            != Human(reviewer=record.reviewer, reason=record.reason, reviewed_sha256=record.reviewed_sha256)
            or (decision.state, decision.reason) != (record.decision, REVIEW_REASONS[record.decision])
            or {stage.run_id, record.run_id, evidence.run_id} != {current}
            or (evidence.note_id, evidence.card_key, evidence.reviewed_sha256)
            != (record.note_id, record.card_key, record.reviewed_sha256)
            or decision.checks != checks
            or record.check_input_sha256s != tuple(c.input_sha256 for c in checks)
            or tuple(check_ids) != tuple(f"human-review.{c.input_sha256}" for c in checks)
        ):
            return INVALID
        for check, check_id in zip(checks, check_ids, strict=True):
            reusable_stage(
                root, check_id, binding=decision.binding, versions=decision.versions, input_sha256=check.input_sha256
            )
    except (ValueError, OSError, TypeError, KeyError):
        return INVALID
    return None


def _card(root: Path, note_id: str, card_key: str) -> Rendered:
    saved = load_run(root)
    cards, _ = current_cards(Path(saved.profile_path), saved.profile, saved.objectives, root)
    for card in cards:
        if (card.claims.note_id, card.claims.card_key) == (note_id, card_key):
            return card
    raise ValueError("unknown_card: not a current card of this run")


def packet(root: Path, note_id: str, card_key: str) -> dict[str, object]:
    """Show one complete current card and an inert evidence template; records nothing."""
    from .delegated_pipeline import card_report, open_run
    from .delegation_records import ORIGIN
    from .pipeline_batches import Batches
    from .pipeline_consumers import installed_handoff, load_source

    card = _card(root, note_id, card_key)
    current = card.claims.assess()
    sha = reviewed_sha256(card.binding, card.claims.assertions)
    run = run_id(root)
    context = (
        {"analysis_sha256": review_analysis_sha256(card.analysis_path)}
        if card.versions.analyzer.startswith("cltk-latin/")
        else {}
    )
    unresolved = False
    saved = load_run(root)
    path = Path(saved.profile_path)
    delegation = open_run(root, path)
    delegated: dict[str, object] = {}
    if current.eligible or delegation is not None:
        cards, _ = current_cards(path, saved.profile, saved.objectives, root, delegation=delegation)
        try:
            handoffs, _, undetermined = installed_handoff(
                Batches(root, run), cards, load_source(path, saved.profile), saved.profile, delegation
            )
            unresolved = current.eligible and any(h.note_id == note_id for h in handoffs)
            if delegation is not None:
                delegated["undetermined"] = [ref.model_dump() for ref in undetermined if ref.note_id == note_id]
        except (OSError, ValueError) as error:
            if current.eligible and current.origin != ORIGIN:
                raise
            # A person must be able to refuse the card although an earlier export cannot be read.
            delegated["installed_handoff_unavailable"] = str(error)
    if card.claims.delegated is not None:
        delegated["delegated_review"] = card_report(
            card.claims.delegated.run, card.claims.note_id, card.claims.card_key, card.claims.delegated.verdict
        )
    review, guidance = describe(card, installed_content_unresolved=unresolved)
    return {
        "format": "latinitas-human-review-packet",
        "version": 2,
        "prompt": card.prompt,
        "answer": card.answer,
        "guidance": guidance.model_dump(mode="json"),
        "run_id": run,
        "note_id": note_id,
        "card_key": card_key,
        "recipe": card.recipe,
        "review": review.model_dump(mode="json"),
        "binding": card.binding.model_dump(mode="json"),
        "assertions": [a.model_dump(mode="json") for a in card.claims.assertions],
        "reviewed_sha256": sha,
        "current": {
            "state": "accepted" if current.eligible else "withheld",
            "origin": current.origin,
            "reason": current.reason,
        },
        **delegated,
        "evidence_template": {
            "format": "latinitas-human-review-evidence",
            "version": 2 if context else 1,
            "run_id": run,
            "note_id": note_id,
            "card_key": card_key,
            "reviewed_sha256": sha,
            **context,
            "prepared_by": {"kind": "REPLACE with human or agent", "identity": "REPLACE with who prepared this file"},
            "evidence": [],
        },
        "requires": "Recommendations are not decisions or acceptance evidence. Review every assertion yourself. "
        "An agent may fill in evidence_template; only you choose "
        "the decision, reviewer, reason and --attest-human-review for this reviewed_sha256.",
    }


def record(
    root: Path,
    *,
    note_id: str,
    card_key: str,
    sha256: str,
    decision: Decision,
    evidence_path: Path,
    reviewer: str,
    reason: str,
    attested: bool,
) -> dict[str, object]:
    """Record one person's explicit decision on one complete current card."""
    if not attested:
        raise ValueError("attestation_required: pass --attest-human-review only for your own review of this card")
    with run_lock(root):
        card = _card(root, note_id, card_key)
        reader = card.claims.decisions[0].reader
        binding, versions, assertions = card.binding, card.versions, card.claims.assertions
        current = reviewed_sha256(binding, assertions)
        if sha256 != current:
            raise ValueError("stale_review: reviewed_sha256 is not the current complete card; rerun review-packet")
        if card.material == "curated/1":
            raise ValueError("human_approval_required: curated cards use curated review")
        try:
            evidence = (
                AnalysisReviewEvidence.read_json(evidence_path.read_bytes())
                if versions.analyzer.startswith("cltk-latin/")
                else ReviewEvidence.read_json(evidence_path.read_bytes())
            )
        except (OSError, ValueError) as error:
            raise ValueError(f"invalid_evidence: {error}") from None
        if isinstance(evidence, AnalysisReviewEvidence):
            if evidence.analysis_sha256 != review_analysis_sha256(card.analysis_path):
                raise ValueError("stale_review: analysis changed; rerun review-packet and review current analysis")
            if decision == "accepted" and not reader.required_analysis_current(human=True):
                raise ValueError("required_cltk_analysis: analyze with current resources before accepting this card")
            if reuses_analysis(evidence.evidence, _analysis_evidence(card.analysis_path)):
                raise ValueError("invalid_evidence: analyzer output is not independent evidence for review")
        run = run_id(root)
        if (evidence.run_id, evidence.note_id, evidence.card_key, evidence.reviewed_sha256) != (
            run,
            note_id,
            card_key,
            current,
        ):
            raise ValueError("evidence_mismatch: evidence file belongs to another run, card or content")
        path = review_path(root, card.claims.decisions[0].path.parent, binding, versions, assertions)
        if path.exists():
            raise ValueError("review_exists: this card content already has an immutable review in this run and version")
        # The newest human decision counts for delegated review, so a clock that was set back must not hide this one.
        folder = load_folder(path.parent)
        # The time in a damaged human decision is unknown until its repair, so file times stand in for it. The
        # damaged file itself can be too old if the clock was set back first; each review also writes its stages.
        damaged = [u.path for u in folder.unreadable if u.origin == "human"]
        written = [*damaged, path.parent, *(root / "stages").glob("*.json")] if damaged else []
        changed = [datetime.fromtimestamp(p.lstat().st_mtime, UTC) + timedelta(seconds=1) for p in written]
        now = max([datetime.now(UTC), *changed]).isoformat().replace("+00:00", "Z")
        created_at = next_time(folder.humans, now)
        checks = review_checks(binding, versions, assertions, decision, evidence)
        provenance = ReviewProvenance(
            format="latinitas-human-review-provenance",
            version=1,
            run_id=run,
            note_id=note_id,
            card_key=card_key,
            reviewed_sha256=current,
            decision=decision,
            reviewer=reviewer,
            reason=reason,
            attestation=ATTESTATION,
            evidence_file=evidence,
            check_input_sha256s=tuple(c.input_sha256 for c in checks),
        )
        check_ids = tuple(f"human-review.{c.input_sha256}" for c in checks)
        provenance_id = f"human-review-provenance.{digest(provenance)}"
        result = Acceptance.create(
            binding=binding,
            versions=versions,
            assertions=assertions,
            checks=checks,
            origin="human",
            state=decision,
            human=Human(reviewer=reviewer, reason=reason, reviewed_sha256=current),
            stage_ids=(*check_ids, provenance_id),
            reason=REVIEW_REASONS[decision],
            created_at=created_at,
        )
        for assertion, check_id in zip(assertions, check_ids, strict=True):
            save_stage(
                root,
                run_id=run,
                stage_id=check_id,
                stage="decide",
                binding=binding,
                versions=versions,
                envelope=check_envelope(binding, versions, "human", (assertion,)),
            )
        save_stage(
            root,
            run_id=run,
            stage_id=provenance_id,
            stage="decide",
            binding=binding,
            versions=versions,
            envelope=provenance.model_dump(mode="json"),
        )
        eligibility = assess(
            result,
            root=root,
            binding=binding,
            versions=versions,
            assertions=assertions,
            cells=reader.cells,
            policy_revision=reader.policy_revision,
        )
        if eligibility.reason != ("accepted" if decision == "accepted" else REVIEW_REASONS["withheld"]):
            raise ValueError(f"review_not_recordable: {eligibility.reason}")
        save_acceptance(path, result)
    output: dict[str, object] = {
        "recorded": True,
        "decision_path": str(path),
        "decision_id": result.decision_id,
        "decision": decision,
        "origin": "human",
        "state": "accepted" if eligibility.eligible else "withheld",
        "reason": eligibility.reason,
        "reviewed_sha256": current,
        "check_stage_ids": list(check_ids),
        "provenance_stage_id": provenance_id,
        "prepared_by": evidence.prepared_by.model_dump(mode="json"),
        "identity": "self-asserted",
        "report": None,
        "applied_to_anki": False,
    }
    if (root / "execution.json").exists():
        from .pipeline_orchestration import execute

        # The supported select-stage write refreshes report.json and review.md. Unlike decide, it
        # writes no other card's decision, and it dispatches nothing.
        try:
            refreshed = execute(root, only="select")
            review = cast(dict[str, str], refreshed["review"])
            output["report"] = {
                "path": str(Path(review["path"]).with_name("report.json")),
                "review": review,
                "status": refreshed["status"],
            }
        except (OSError, ValueError, TypeError, KeyError) as error:
            # The decision is already recorded; pipeline stage select refreshes the reports later.
            output["report"] = {"state": "not_refreshed", "reason": str(error)}
    return output
