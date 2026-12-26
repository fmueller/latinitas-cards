"""Offline principal-part comparison; extraction is not morphological approval.

Generation claims use ``<LatinitasID>:<role>`` candidate IDs, including source
scope in the note identity. Each explanation
and split requires its own fresh decision. No suffix heuristic or analyzer is
implicitly trusted here. The display layer consumes this data, not vice versa.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

from .claim_review import ClaimAssessment, assess_claim, is_current
from .nominal_forms import NominalEntry
from .principal_parts import VERB_CLASSES, ParsedPrincipalParts, VerbClass
from .profile import DeckProfile
from .source_extraction import SourceExtraction
from .terminology import card_text

FOURTH_ROLES = ("perfect_passive_participle", "supine")
VERB_CLASS_FEATURE = "verb_class"


@dataclass(frozen=True, slots=True)
class RoleComparison:
    role: str
    form: str | None
    status: Literal["present", "absent", "withheld"]
    reason: str
    segmentation: str | None = None
    explanation: str | None = None
    claims: tuple[ClaimAssessment, ...] = ()
    translation: str | None = None


@dataclass(frozen=True, slots=True)
class VerbClassComparison:
    """The class that three forms propose. It counts only once a reviewer accepts it."""

    proposed: VerbClass
    accepted: VerbClass | None
    claims: tuple[ClaimAssessment, ...] = ()


@dataclass(frozen=True, slots=True)
class PrincipalPartComparison:
    roles: tuple[RoleComparison, ...]
    verb_class: VerbClassComparison | None = None

    @property
    def accepted_class(self) -> VerbClass | None:
        return None if self.verb_class is None else self.verb_class.accepted

    def to_review_data(self) -> dict[str, Any]:
        """The data that a note stores. Notes of other verbs keep the bytes they had without verb classes."""
        data = asdict(self)
        if self.verb_class is None:
            del data["verb_class"]
        return data


def compare_principal_parts(
    parsed: ParsedPrincipalParts,
    profile: DeckProfile,
    assessments: Sequence[ClaimAssessment] = (),
    *,
    source_identity: str | None = None,
) -> PrincipalPartComparison:
    """Expose four roles and individually gated linguistic claims for review.

    Selecting a profile role does not adjudicate an uncontextualized fourth
    form. Both fourth-role declarations in one layout require profile repair.
    Conflicting accepted values are withheld, rather than picking a winner.
    """
    identity = source_identity or parsed.source_identity
    fourth = tuple(role for role in profile.principal_parts.roles if role in FOURTH_ROLES)
    if len(fourth) > 1:
        raise ValueError("Explicitly resolve the profile's conflicting PPP and supine roles before generation")
    roles = ("present_1s", "present_infinitive", "perfect_1s", *(fourth or ("fourth_role",)))
    language_tag = profile.language_tag

    def assess(feature: str, text: str | None) -> tuple[ClaimAssessment, ...]:
        return _bound_assessments(assessments, identity, feature, text, profile, parsed.evidence)

    verb_class = None
    if parsed.verb_class is not None:
        claims = assess(VERB_CLASS_FEATURE, class_claim_text(parsed))
        values = {item.claim.value for item in claims if item.status == "accepted"}
        withheld = any(item.status == "withheld" for item in claims)
        accepted_class = next((name for name in VERB_CLASSES if values == {name} and not withheld), None)
        verb_class = VerbClassComparison(parsed.verb_class, accepted_class, claims)
    class_pending = verb_class is not None and verb_class.accepted is None

    result: list[RoleComparison] = []
    for role in roles:
        part = parsed.by_role.get(role)
        if part is None or part.is_omitted:
            result.append(RoleComparison(role, None, "absent", card_text("role_absent", language_tag)))
            continue
        bound = assess(role, part.display)
        fourth_unreviewed = role in FOURTH_ROLES and _accepted_values(bound, "label") != {role}
        result.append(
            _compare_role(
                role,
                part.display,
                bound,
                language_tag,
                unresolved=part.unresolved,
                unreviewed=part.is_lone_dash or class_pending or fourth_unreviewed,
            )
        )
    return PrincipalPartComparison(tuple(result), verb_class)


def compare_nominal_forms(
    entry: NominalEntry, profile: DeckProfile, assessments: Sequence[ClaimAssessment], *, identity: str
) -> PrincipalPartComparison:
    """Expose the roles of a noun or adjective; the source and its class evidence support every label."""
    return PrincipalPartComparison(
        tuple(
            _compare_role(
                role,
                form,
                _bound_assessments(assessments, identity, role, form, profile, entry.evidence),
                profile.language_tag,
            )
            for role, form in entry.by_role.items()
        )
    )


def _bound_assessments(
    assessments: Sequence[ClaimAssessment],
    identity: str | None,
    feature: str,
    text: str | None,
    profile: DeckProfile,
    extraction: SourceExtraction | None,
) -> tuple[ClaimAssessment, ...]:
    """The assessments of one role, withheld if they were made for another form, source or profile."""
    reviewed: list[ClaimAssessment] = []
    for item in assessments:
        if identity is None or item.claim.candidate_id != f"{identity}:{feature}":
            continue
        current = assess_claim(item.claim, item.decision)
        here = replace(item.claim, profile=profile, extraction=extraction)
        if (
            item.claim.candidate_text != text
            or extraction is None
            or item.claim.primary_fingerprint != here.primary_fingerprint
            or (item.decision is not None and not is_current(here, item.decision))
        ):
            current = replace(
                current,
                status="withheld",
                reason="Current candidate, extraction or profile differs; renewed review required",
            )
        reviewed.append(current)
    return tuple(reviewed)


def _accepted_values(bound: Sequence[ClaimAssessment], kind: str) -> set[str]:
    return {item.claim.value for item in bound if item.claim.kind == kind and item.status == "accepted"}


def _compare_role(
    role: str,
    form: str | None,
    bound: tuple[ClaimAssessment, ...],
    language_tag: str,
    *,
    unresolved: bool = False,
    unreviewed: bool = False,
) -> RoleComparison:
    """Withhold a role whose label is rejected or disputed, and each analysis without one accepted value."""
    withheld_kinds = {item.claim.kind for item in bound if item.status == "withheld"}
    conflict = len(_accepted_values(bound, "label")) > 1
    blocked = unresolved or unreviewed or conflict or "label" in withheld_kinds
    reason = "role_unresolved" if unresolved else "role_review_required" if blocked else "role_source_form"

    def analysis(kind: str) -> str | None:
        values = _accepted_values(bound, kind)
        return next(iter(values)) if len(values) == 1 and not blocked and kind not in withheld_kinds else None

    return RoleComparison(
        role,
        form,
        "withheld" if blocked else "present",
        card_text(reason, language_tag),
        segmentation=analysis("segmentation"),
        explanation=analysis("explanation"),
        claims=bound,
        translation=analysis("translation"),
    )


def class_claim_text(parsed: ParsedPrincipalParts) -> str:
    """The three forms that a decision on the verb class is about."""
    return ", ".join(parsed.class_forms)
