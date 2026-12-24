"""Offline, precision-first linguistic claim review; no destination authorization.

There is deliberately no automatic acceptance path until a separately reviewed,
domain-relevant calibration establishes a policy for an analyzer/category.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from itertools import product
from typing import Literal

from .principal_parts import ParsedPrincipalParts, PrincipalPartParseSuccess, parse_principal_part_value
from .profile import (
    DEFAULT_GENERATED_NOTE_TYPE,
    DEFAULT_SELECTED_RECIPES,
    DEFAULT_TAGS,
    DEFAULT_TARGET_DECK,
    DeckProfile,
    PrincipalPartLayout,
)
from .source_extraction import SourceExtraction
from .terminology import card_text

type ClaimKind = Literal["label", "segmentation", "explanation", "translation"]
type ReviewStatus = Literal["accepted", "withheld"]

# Claims whose decisions survive unrelated profile settings. Phrase and form-parsing claims
# keep their single fingerprint, because a phrase exercise contains those of its input claims.
DECK_CLAIM_VERSIONS = frozenset({"principal-parts/v1"})


@dataclass(frozen=True, slots=True)
class Evidence:
    source: str
    reference: str
    version: str
    text: str

    def __post_init__(self) -> None:
        if not all(value.strip() for value in (self.source, self.reference, self.version, self.text)):
            raise ValueError("evidence requires source, reference, version and text")


@dataclass(frozen=True, slots=True)
class Claim:
    candidate_id: str
    candidate_text: str
    kind: ClaimKind
    value: str
    analyzer: str
    evidence: tuple[Evidence, ...]
    profile: DeckProfile
    profile_version: str
    alternatives: tuple[str, ...] = ()
    supported: bool = True
    extraction: SourceExtraction | None = None
    selected_sense: str | None = None

    def __post_init__(self) -> None:
        if not all(value.strip() for value in (self.candidate_id, self.value, self.analyzer, self.profile_version)):
            raise ValueError("claim requires candidate, value, analyzer and profile version")
        if self.kind not in {"label", "segmentation", "explanation", "translation"} or not self.evidence:
            raise ValueError("claim requires a known kind and provenance")
        if self.kind == "translation" and self.supported and not (self.selected_sense or "").strip():
            raise ValueError("translation requires an explicit selected sense")
        if self.selected_sense is not None and self.kind != "translation":
            raise ValueError("selected sense is only supported for translation claims")

    @property
    def fingerprint(self) -> str:
        """Bind claim data, extraction and linguistic profile, not presentation.

        Destination authorization independently binds the rendered payload.
        This is the v0.5.0 value and must stay so; see ``claim_fingerprints``
        for the others that a deck decision may carry.
        """
        return _fingerprint(_claim_json(self), self.profile, self.extraction)

    @property
    def is_deck_claim(self) -> bool:
        return self.profile_version in DECK_CLAIM_VERSIONS

    @property
    def primary_fingerprint(self) -> str:
        """The value a new decision stores: it ignores every setting that cannot change the claim."""
        if not self.is_deck_claim:
            return self.fingerprint
        return fingerprint_under(self, _primary_profile(self.profile))


@dataclass(frozen=True, slots=True)
class _RoleExtraction:
    """One role's own share of a note, for a role that the baseline reads differently."""

    raw: str
    role: str
    candidates: tuple[str, ...]


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


# A stale decision makes every claim try every accepted profile, so the parts that
# these attempts share are serialized once and joined in the order of ``sort_keys``.
@lru_cache(maxsize=256)
def _profile_json(profile: DeckProfile) -> str:
    return _json(profile.model_dump(mode="json", exclude={"morphology", "presentation"}))


@lru_cache(maxsize=256)
def _extraction_json(extraction: SourceExtraction | _RoleExtraction | None) -> str:
    return _json(asdict(extraction) if extraction is not None else None)


def _claim_json(claim: Claim) -> dict[str, str]:
    data = {
        "candidate_id": claim.candidate_id,
        "candidate_text": claim.candidate_text,
        "kind": claim.kind,
        "value": claim.value,
        "analyzer": claim.analyzer,
        "evidence": [asdict(item) for item in claim.evidence],
        "profile_version": claim.profile_version,
        "alternatives": claim.alternatives,
        "supported": claim.supported,
    }
    if claim.kind == "translation":
        data["selected_sense"] = claim.selected_sense
    return {key: _json(value) for key, value in data.items()}


def _fingerprint(
    claim_json: dict[str, str], profile: DeckProfile, extraction: SourceExtraction | _RoleExtraction | None
) -> str:
    parts = {**claim_json, "profile": _profile_json(profile), "extraction": _extraction_json(extraction)}
    text = "{" + ", ".join(f'"{key}": {parts[key]}' for key in sorted(parts)) + "}"
    return hashlib.sha256(text.encode()).hexdigest()


@lru_cache(maxsize=64)
def _primary_profile(profile: DeckProfile) -> DeckProfile:
    return profile.model_copy(
        update={
            "include_source_tag": None,
            "principal_parts": profile.principal_parts.model_copy(
                update={"pipe_alternatives": False, "trailing_poet_hint": False}
            ),
            "generated_note_type": DEFAULT_GENERATED_NOTE_TYPE,
            "target_deck": DEFAULT_TARGET_DECK,
            "tags": DEFAULT_TAGS,
            "selected_recipes": DEFAULT_SELECTED_RECIPES,
        }
    )


@lru_cache(maxsize=64)
def _legacy_profiles(profile: DeckProfile) -> tuple[DeckProfile, ...]:
    """Every v0.5.0 profile a stored decision may have been made with, as far as the file lets us tell."""
    completion, recognition = DEFAULT_SELECTED_RECIPES
    return tuple(
        profile.model_copy(
            update={
                "principal_parts": profile.principal_parts.model_copy(
                    update={"pipe_alternatives": pipes, "trailing_poet_hint": hint}
                ),
                "selected_recipes": recipes,
                "include_source_tag": tag,
            }
        )
        for pipes, hint, recipes, tag in product(
            (False, True),
            (False, True),
            ((completion, recognition), (recognition, completion), (completion,), (recognition,)),
            dict.fromkeys((profile.include_source_tag, None)),
        )
    )


@lru_cache(maxsize=256)
def _reading(raw: str, layout: PrincipalPartLayout) -> ParsedPrincipalParts | None:
    # The lexical field decides nothing about the parts; it only has to be readable.
    result = parse_principal_part_value(raw, layout, lexical_entry="baseline")
    return result.value if isinstance(result, PrincipalPartParseSuccess) else None


def _baseline_extraction(claim: Claim, layout: PrincipalPartLayout) -> SourceExtraction | _RoleExtraction | None:
    """Read the note as ``layout`` would, so that a change to another role does not reach this claim."""
    if claim.extraction is None or layout == claim.profile.principal_parts:
        return claim.extraction
    raw, role = claim.extraction.raw, claim.candidate_id.partition(":")[2]
    current, baseline = _reading(raw, claim.profile.principal_parts), _reading(raw, layout)
    if current is not None and baseline is not None:
        now, before = current.by_role.get(role), baseline.by_role.get(role)
        if (
            now is not None
            and before is not None
            and (now.display, now.candidates, now.unresolved) == (before.display, before.candidates, before.unresolved)
        ):
            return baseline.evidence
    return _RoleExtraction(raw, role, claim.alternatives)


def fingerprint_under(claim: Claim, profile: DeckProfile) -> str:
    """The claim's fingerprint computed with one of the profiles from ``claim_fingerprints``."""
    return _fingerprint(_claim_json(claim), profile, _baseline_extraction(claim, profile.principal_parts))


def claim_fingerprints(claim: Claim) -> Iterator[tuple[DeckProfile, str]]:
    """Every fingerprint under which a stored decision is current, likeliest first, with its profile."""
    yield claim.profile, claim.fingerprint
    if claim.is_deck_claim:
        claim_json = _claim_json(claim)
        for profile in (_primary_profile(claim.profile), *_legacy_profiles(claim.profile)):
            yield profile, _fingerprint(claim_json, profile, _baseline_extraction(claim, profile.principal_parts))


def is_current(claim: Claim, decision: ReviewDecision) -> bool:
    return any(fingerprint == decision.claim_fingerprint for _, fingerprint in claim_fingerprints(claim))


@dataclass(frozen=True, slots=True)
class ReviewDecision:
    claim_fingerprint: str
    status: ReviewStatus
    reviewer: str
    reason: str

    def __post_init__(self) -> None:
        if self.status not in {"accepted", "withheld"}:
            raise ValueError("unknown review status")
        if not all(value.strip() for value in (self.claim_fingerprint, self.reviewer, self.reason)):
            raise ValueError("review requires a claim binding, reviewer and reason")


@dataclass(frozen=True, slots=True)
class ClaimAssessment:
    claim: Claim
    status: ReviewStatus
    reason: str
    decision: ReviewDecision | None = None


def review_claim(claim: Claim, *, status: ReviewStatus, reviewer: str, reason: str) -> ReviewDecision:
    """Explicitly adjudicate this proposal, not its alternatives or sibling claims.

    An unsupported proposal needs new supporting evidence and renewed review, not
    an override. Choosing an alternative means constructing/reviewing that claim.
    """
    if status == "accepted" and not claim.supported:
        raise ValueError("cannot accept an unsupported claim")
    return ReviewDecision(claim.primary_fingerprint, status, reviewer, reason)


def assess_claim(claim: Claim, decision: ReviewDecision | None = None, *, language_tag: str = "en") -> ClaimAssessment:
    if decision is not None and not is_current(claim, decision):
        return ClaimAssessment(claim, "withheld", card_text("claim_stale", language_tag), decision)
    if not claim.supported:
        return ClaimAssessment(claim, "withheld", card_text("claim_unsupported", language_tag), decision)
    if decision is not None:
        return ClaimAssessment(claim, decision.status, decision.reason, decision)
    return ClaimAssessment(claim, "withheld", card_text("claim_uncalibrated", language_tag))


def asserted_claims(assessments: Iterable[ClaimAssessment]) -> tuple[Claim, ...]:
    """Only freshly validated individual acceptances may become asserted knowledge."""
    return tuple(
        item.claim
        for item in assessments
        if item.status == "accepted" and assess_claim(item.claim, item.decision).status == "accepted"
    )


type ExpectedJudgment = Literal["correct", "rejected", "ambiguous", "unsupported"]


@dataclass(slots=True)
class EvaluationCounts:
    total: int = 0
    accepted_correct: int = 0
    accepted_errors: int = 0
    withheld: Counter[ExpectedJudgment] = field(default_factory=Counter)

    @property
    def precision(self) -> float | None:
        accepted = self.accepted_correct + self.accepted_errors
        return self.accepted_correct / accepted if accepted else None

    @property
    def coverage(self) -> float:
        return (self.accepted_correct + self.accepted_errors) / self.total if self.total else 0


def summarize_evaluation(
    rows: Iterable[tuple[ClaimAssessment, ExpectedJudgment]],
) -> dict[tuple[str, ClaimKind], EvaluationCounts]:
    """Measure claims against separately authored judgments, never provider scores.

    This reports observations, not threshold authorization. Analyzer identities
    include versions; results must not be pooled across analyzer/claim categories.
    """
    results: dict[tuple[str, ClaimKind], EvaluationCounts] = {}
    for assessment, expected in rows:
        if expected not in {"correct", "rejected", "ambiguous", "unsupported"}:
            raise ValueError("unknown evaluation judgment")
        counts = results.setdefault((assessment.claim.analyzer, assessment.claim.kind), EvaluationCounts())
        counts.total += 1
        accepted = bool(asserted_claims((assessment,)))
        if accepted and expected == "correct":
            counts.accepted_correct += 1
        elif accepted:
            counts.accepted_errors += 1
        else:
            counts.withheld[expected] += 1
    return results
