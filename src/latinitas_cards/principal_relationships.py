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
from .principal_parts import VERB_CLASSES, ParsedPrincipalParts, VerbClass
from .profile import DeckProfile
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
        reviewed: list[ClaimAssessment] = []
        for item in assessments:
            if identity is None or item.claim.candidate_id != f"{identity}:{feature}":
                continue
            current = assess_claim(item.claim, item.decision)
            here = replace(item.claim, profile=profile, extraction=parsed.evidence)
            if (
                item.claim.candidate_text != text
                or parsed.evidence is None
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
        accepted: dict[str, set[str]] = {}
        for item in bound:
            if item.status == "accepted":
                accepted.setdefault(item.claim.kind, set()).add(item.claim.value)
        conflict = len(accepted.get("label", set())) > 1
        label_withheld = any(item.claim.kind == "label" and item.status == "withheld" for item in bound)
        fourth_unreviewed = role in FOURTH_ROLES and accepted.get("label") != {role}
        blocked = (
            part.unresolved or part.is_lone_dash or class_pending or conflict or label_withheld or fourth_unreviewed
        )
        if part.unresolved:
            reason = card_text("role_unresolved", language_tag)
        elif blocked:
            reason = card_text("role_review_required", language_tag)
        else:
            reason = card_text("role_source_form", language_tag)
        segmentation = accepted.get("segmentation", set())
        explanation = accepted.get("explanation", set())
        translation = accepted.get("translation", set())
        withheld_kinds = {item.claim.kind for item in bound if item.status == "withheld"}
        result.append(
            RoleComparison(
                role,
                part.display,
                "withheld" if blocked else "present",
                reason,
                next(iter(segmentation))
                if len(segmentation) == 1 and not blocked and "segmentation" not in withheld_kinds
                else None,
                next(iter(explanation))
                if len(explanation) == 1 and not blocked and "explanation" not in withheld_kinds
                else None,
                bound,
                next(iter(translation))
                if len(translation) == 1 and not blocked and "translation" not in withheld_kinds
                else None,
            )
        )
    return PrincipalPartComparison(tuple(result), verb_class)


def class_claim_text(parsed: ParsedPrincipalParts) -> str:
    """The three forms that a decision on the verb class is about."""
    return ", ".join(parsed.class_forms)
