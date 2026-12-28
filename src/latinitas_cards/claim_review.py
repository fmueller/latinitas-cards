"""Offline, precision-first linguistic claim review; no destination authorization.

There is deliberately no automatic acceptance path until a separately reviewed,
domain-relevant calibration establishes a policy for an analyzer/category.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from itertools import product
from typing import Literal

from .nominal_forms import NominalEntry, RefusedEntry, class_of, other_labels, read_nominal_entry
from .principal_parts import LONE_DASH, ParsedPrincipalParts, PrincipalPartParseSuccess, parse_principal_part_value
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
ROLE_CLAIM_VERSION = "principal-parts/v1"
VERB_CLASS_CLAIM_VERSION = "verb-class/v1"
NOMINAL_CLAIM_VERSION = "nominal-parts/v1"
DECK_CLAIM_VERSIONS = frozenset({ROLE_CLAIM_VERSION, VERB_CLASS_CLAIM_VERSION, NOMINAL_CLAIM_VERSION})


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
        return fingerprint_under(self, self.profile)

    @property
    def is_deck_claim(self) -> bool:
        return self.profile_version in DECK_CLAIM_VERSIONS

    @property
    def is_lone_dash(self) -> bool:
        """Whether this is a claim about ``-``, which marks an absent form and can never be accepted."""
        return self.is_deck_claim and self.candidate_text == LONE_DASH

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


# A search for a stale decision comes back to every note once per setting, so the caches must hold a whole deck.
_NOTES = 2**14


# A stale decision makes every claim try every accepted profile, so the parts that
# these attempts share are serialized once and joined in the order of ``sort_keys``.
@lru_cache(maxsize=256)
def _profile_json(profile: DeckProfile) -> str:
    parsing = {"usage_notes", "compound_pipes", "deponent_layouts"}
    unrelated = {"morphology": True, "presentation": True, "nominal": True}
    return _json(profile.model_dump(mode="json", exclude={**unrelated, "principal_parts": parsing}))


@lru_cache(maxsize=_NOTES)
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


def _around_profile(
    claim_json: dict[str, str], extraction: SourceExtraction | _RoleExtraction | None
) -> tuple[str, str]:
    """The text that a fingerprint hashes, before and after the profile, with its keys sorted."""
    parts = sorted({**claim_json, "extraction": _extraction_json(extraction)}.items())
    before = "".join(f'"{key}": {value}, ' for key, value in parts if key < "profile")
    after = "".join(f', "{key}": {value}' for key, value in parts if key > "profile")
    return f'{{{before}"profile": ', f"{after}}}"


def _fingerprint(
    claim_json: dict[str, str], profile: DeckProfile, extraction: SourceExtraction | _RoleExtraction | None
) -> str:
    before, after = _around_profile(claim_json, extraction)
    return hashlib.sha256(f"{before}{_profile_json(profile)}{after}".encode()).hexdigest()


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


@lru_cache(maxsize=64)
def _earlier_profiles(profile: DeckProfile) -> tuple[tuple[DeckProfile, str], ...]:
    """Every other profile a stored decision may have been made with, likeliest first, and its JSON text."""
    return tuple((each, _profile_json(each)) for each in (_primary_profile(profile), *_legacy_profiles(profile)))


def _role(claim: Claim) -> str:
    return claim.candidate_id.partition(":")[2]


def csv_row(claim: Claim) -> int | None:
    """The row that the evidence of a deck claim names; None for a package, which names the Anki note ID."""
    row = re.fullmatch(r"row (\d+)", claim.evidence[0].reference) if claim.is_deck_claim else None
    return None if row is None else int(row[1])


def at_row(claim: Claim, row: int | None) -> Claim:
    """The same claim as it was when its CSV note stood in ``row``; the claim itself if that changes nothing."""
    if row is None or csv_row(claim) in (None, row):
        return claim
    here = claim.evidence[0].reference
    moved = (replace(each, reference=f"row {row}") if each.reference == here else each for each in claim.evidence)
    return replace(claim, evidence=tuple(moved))


@lru_cache(maxsize=_NOTES)
def _reading(raw: str, layout: PrincipalPartLayout) -> ParsedPrincipalParts | None:
    # The lexical field decides nothing about the parts; it only has to be readable.
    result = parse_principal_part_value(raw, layout, lexical_entry="baseline")
    return result.value if isinstance(result, PrincipalPartParseSuccess) else result.refused_reading


@lru_cache(maxsize=256)
def _nominal_reading(extraction: SourceExtraction, layout: PrincipalPartLayout) -> NominalEntry | None:
    try:
        return read_nominal_entry(extraction.raw, class_of(extraction), layout)
    except RefusedEntry:
        return None


def _baseline_extraction(claim: Claim, layout: PrincipalPartLayout) -> SourceExtraction | _RoleExtraction | None:
    """Read the note as v0.5.0 would with ``layout``, so that a change to another role does not reach this claim."""
    layout = layout.without_new_parsing()
    if claim.extraction is None or not claim.is_deck_claim:
        return claim.extraction
    raw, role = claim.extraction.raw, _role(claim)
    if claim.profile_version == VERB_CLASS_CLAIM_VERSION:
        return _RoleExtraction(raw, role, claim.alternatives)
    if claim.profile_version == NOMINAL_CLAIM_VERSION:
        entry = _nominal_reading(claim.extraction, layout)
        if entry is not None and entry.by_role.get(role) == claim.candidate_text:
            return entry.evidence
        return _RoleExtraction(raw, role, claim.alternatives)
    current, baseline = _reading(raw, claim.profile.principal_parts), _reading(raw, layout)
    if baseline is not None and layout == claim.profile.principal_parts:
        return claim.extraction
    if current is not None and baseline is not None:
        now, before = current.by_role.get(role), baseline.by_role.get(role)
        if (
            now is not None
            and before is not None
            and (now.display, now.candidates, now.unresolved) == (before.display, before.candidates, before.unresolved)
        ):
            return baseline.evidence
    return _RoleExtraction(raw, role, claim.alternatives)


def earlier_layouts(layout: PrincipalPartLayout) -> Iterator[PrincipalPartLayout]:
    """The layouts under which a decision may have been recorded without usage notes and compound pipes.

    They read deponent entries, which v0.5.0 could not read at all, so that switching that setting loses nothing.
    """
    for pipes, hint in product((False, True), (False, True)):
        yield layout.without_new_parsing().model_copy(
            update={
                "pipe_alternatives": pipes,
                "trailing_poet_hint": hint,
                "deponent_layouts": layout.fits_deponents,
            }
        )


def claims_before_separation(claim: Claim) -> Iterator[Claim]:
    """The claims on this note, of the same kind, whose form one of the earlier layouts reads differently.

    A rejection of such a form must keep its effect when a parsing setting changes the form. If the
    role has no form any more, the rejection withholds nothing, but it is still not stale.
    """
    if claim.extraction is None or claim.profile_version != ROLE_CLAIM_VERSION:
        return
    raw, own = claim.extraction.raw, claim.profile.principal_parts
    current = _reading(raw, own)
    if current is None:
        return
    present = {part.role: part for part in current.parts if not part.is_omitted}
    for layout in earlier_layouts(own):
        before = _reading(raw, layout)
        if before is None:
            continue
        for part in before.parts:
            now = present.get(part.role)
            if part.display is None or (now is not None and part.role != _role(claim)):
                continue
            if now is not None and (now.display, now.candidates, now.unresolved) == (
                part.display,
                part.candidates,
                part.unresolved,
            ):
                continue
            yield replace(
                claim,
                candidate_id=f"{claim.candidate_id.partition(':')[0]}:{part.role}",
                candidate_text=part.display,
                value=part.role if claim.kind == "label" else claim.value,
                alternatives=part.candidates,
                supported=claim.kind == "label" and not part.unresolved,
                profile=claim.profile.model_copy(update={"principal_parts": layout}),
                extraction=before.evidence,
            )


def fingerprint_under(claim: Claim, profile: DeckProfile) -> str:
    """The claim's fingerprint computed with one of the profiles from ``claim_fingerprints``."""
    return _fingerprint(_claim_json(claim), profile, _baseline_extraction(claim, profile.principal_parts))


def claim_fingerprints(claim: Claim) -> Iterator[tuple[DeckProfile, str]]:
    """Every fingerprint under which a stored decision is current, likeliest first, with its profile."""
    yield claim.profile, claim.fingerprint
    if claim.is_deck_claim:
        claim_json = _claim_json(claim)
        # These profiles read the note in at most four ways: they differ in no other setting of the layout.
        texts: dict[tuple[bool, bool], tuple[str, str]] = {}
        for profile, profile_json in _earlier_profiles(claim.profile):
            layout = profile.principal_parts
            settings = (layout.pipe_alternatives, layout.trailing_poet_hint)
            if settings not in texts:
                texts[settings] = _around_profile(claim_json, _baseline_extraction(claim, layout))
            before, after = texts[settings]
            yield profile, hashlib.sha256(f"{before}{profile_json}{after}".encode()).hexdigest()


def fingerprints_under_other_labels(claim: Claim) -> Iterator[tuple[str, str]]:
    """The role and the stored fingerprint of this claim if another version labels the forms of the note differently.

    They only explain a stale decision: it never counts for a claim with other labels.
    """
    if claim.extraction is None or claim.profile_version != NOMINAL_CLAIM_VERSION:
        return
    profile = _primary_profile(claim.profile)
    entry = _nominal_reading(claim.extraction, claim.profile.principal_parts)
    # A stored projection can hold a role that this version no longer gives the form.
    if entry is None or _role(claim) not in entry.by_role:
        return
    baseline = _nominal_reading(claim.extraction, profile.principal_parts.without_new_parsing())
    baselines = {} if baseline is None else {tuple(other.by_role): other for other in other_labels(baseline)}
    position = tuple(entry.by_role).index(_role(claim))
    for other in other_labels(entry):
        roles = tuple(other.by_role)
        role = roles[position]
        before = baselines.get(roles)
        relabelled = replace(
            claim,
            candidate_id=f"{claim.candidate_id.partition(':')[0]}:{role}",
            value=role if claim.kind == "label" else claim.value,
        )
        extraction = (
            _RoleExtraction(claim.extraction.raw, role, claim.alternatives) if before is None else before.evidence
        )
        yield role, _fingerprint(_claim_json(relabelled), profile, extraction)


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
    if status == "accepted" and claim.is_lone_dash:
        raise ValueError(f'cannot accept "{LONE_DASH}": it marks an absent form and is never a form itself')
    return ReviewDecision(claim.primary_fingerprint, status, reviewer, reason)


def assess_claim(claim: Claim, decision: ReviewDecision | None = None, *, language_tag: str = "en") -> ClaimAssessment:
    if decision is not None and not is_current(claim, decision):
        return ClaimAssessment(claim, "withheld", card_text("claim_stale", language_tag), decision)
    if not claim.supported or (claim.is_lone_dash and decision is not None and decision.status == "accepted"):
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
