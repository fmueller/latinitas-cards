"""Existing recipe adapters for the shared per-claim review contract."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .claim_review import (
    ROLE_CLAIM_VERSION,
    VERB_CLASS_CLAIM_VERSION,
    Claim,
    ClaimAssessment,
    ClaimKind,
    Evidence,
    earlier_layouts,
    is_current,
)
from .claim_sidecar import (
    BoundClaim,
    Diagnostic,
    RematchedDecision,
    assessments,
    load_sidecar,
    resolve_decisions,
    sidecar_path,
)
from .form_parsing import ParsingCase, ParsingInput, ParsingProposal
from .generation import SINGLE_LEXEME_OBJECT_KEY
from .identity import derive_latinitas_id
from .preview_export import PrincipalPartExportResult
from .principal_parts import PrincipalPartParseFailure, parse_principal_parts
from .principal_relationships import VERB_CLASS_FEATURE, class_claim_text
from .profile import DeckProfile
from .sources import CanonicalSourceRecord, read_source_records


@dataclass(frozen=True)
class ReviewState:
    bases: tuple[BoundClaim, ...]
    claims: tuple[BoundClaim, ...]
    diagnostics: tuple[Diagnostic, ...]
    rematched: tuple[RematchedDecision, ...] = ()
    stale_rejections: int = 0
    # The claim that each stored rejection is about, by its position in the decision file.
    rejected_claims: Mapping[int, BoundClaim] = field(default_factory=dict)

    # Claims on notes that make none now: those of earlier parsing settings, and those that the parser
    # read before it refused the note.
    refused: tuple[BoundClaim, ...] = ()

    @property
    def rejected_before_separation(self) -> int:
        return sum(claim.rejected_before_separation for claim in self.claims)

    def stale_report(self) -> dict[str, int]:
        """The count that accompanies stale entries in a report."""
        return {"stale_rejections": self.stale_rejections} if self.stale_rejections else {}


def review_state(bases: tuple[BoundClaim, ...], source: Path, refused: tuple[BoundClaim, ...] = ()) -> ReviewState:
    resolution = resolve_decisions(bases, load_sidecar(sidecar_path(source)), refused)
    # A decision file may replace a stale embedded decision, but must not hide that a rejection was lost.
    inline_stale = tuple(
        base.decision
        for base, bound in zip(bases, resolution.claims, strict=True)
        if base.decision is not None
        and (base.decision.status == "withheld" or bound.decision is base.decision)
        and not is_current(base.claim, base.decision)
    )
    return ReviewState(
        bases,
        resolution.claims,
        (*resolution.diagnostics, *(Diagnostic("stale", "Stale embedded decision ignored") for _ in inline_stale)),
        resolution.rematched,
        resolution.stale_rejections + sum(decision.status == "withheld" for decision in inline_stale),
        resolution.rejected_claims,
        refused,
    )


def parsing_review(source: Path) -> tuple[ParsingInput, ReviewState]:
    data = ParsingInput.model_validate_json(source.read_text(encoding="utf-8"))
    data = data.model_copy(update={"cases": tuple(_open_features(case) for case in data.cases)})
    bases = tuple(
        BoundClaim(case.latinitas_id, p.feature, p.to_claim(case, data.profile), p.decision)
        for case in data.cases
        for p in case.proposals
    )
    state = review_state(bases, source)
    iterator = iter(state.claims)
    cases = []
    for case in data.cases:
        proposals = []
        for proposal in case.proposals:
            bound = next(iterator)
            proposals.append(
                ParsingProposal(
                    feature=proposal.feature,
                    value=bound.claim.value,
                    analyzer=bound.claim.analyzer,
                    evidence=bound.claim.evidence,
                    alternatives=bound.claim.alternatives,
                    supported=bound.claim.supported,
                    decision=bound.decision,
                )
            )
        cases.append(case.model_copy(update={"proposals": tuple(proposals)}))
    return data.model_copy(update={"cases": tuple(cases)}), state


def _open_features(case: ParsingCase) -> ParsingCase:
    existing = {p.feature for p in case.proposals}
    missing = tuple(
        ParsingProposal(
            feature=feature,
            value="No proposal; reviewer-authored evidence required",
            analyzer="context-placeholder/v1",
            supported=False,
            evidence=(Evidence("confirmed-context", case.object_key, "1", case.context),),
        )
        for feature in case.applicable_features
        if feature not in existing
    )
    return case.model_copy(update={"proposals": (*case.proposals, *missing)})


def principal_review(result: PrincipalPartExportResult) -> ReviewState:
    profile = result.profile
    records = {r.provenance.location: r for r in read_source_records(result.source_path)}
    bases: list[BoundClaim] = []
    for note in result.generation.notes:
        bases += _note_claims(note.latinitas_id, records[note.provenance.location], profile)
    # Notes that the current settings refuse. Decisions on notes that the tag filter leaves out stay stale.
    generated = {note.provenance.location for note in result.generation.notes}
    refused: dict[tuple[object, ...], BoundClaim] = {}
    for skip in result.generation.skips:
        if skip.source_identity is None or skip.source_location is None or skip.source_location in generated:
            continue
        if skip.evidence is None and skip.code != "multi_object_source":
            continue
        record = records[skip.source_location]
        if profile.include_source_tag is not None and profile.include_source_tag not in record.source_tags:
            continue
        identity = derive_latinitas_id(skip.source_identity, SINGLE_LEXEME_OBJECT_KEY, source_scope=result.source_scope)
        # The current layout gives claims only if the note was refused after it had been read.
        parsed = parse_principal_parts(record, profile)
        own = isinstance(parsed, PrincipalPartParseFailure) and parsed.refused_reading is not None
        layouts = ((profile.principal_parts,) if own else ()) + tuple(earlier_layouts(profile.principal_parts))
        for layout in layouts:
            for bound in _note_claims(identity, record, profile.model_copy(update={"principal_parts": layout})):
                claim = bound.claim
                # Claims on the same form have the same fingerprints under every layout, unless only one of
                # them leaves the role unresolved, as for ``ab|x`` without compound pipes.
                same = (claim.candidate_text, claim.alternatives, claim.supported, bound.authorable)
                form = (claim.candidate_id, claim.kind, *same)
                refused.setdefault(form, bound)
    return review_state(tuple(bases), result.source_path, tuple(refused.values()))


def _note_claims(identity: str, record: CanonicalSourceRecord, profile: DeckProfile) -> list[BoundClaim]:
    """Every claim that ``profile`` gives one note, also if it refuses what it read; none if it cannot read it."""
    result = parse_principal_parts(record, profile)
    parsed = result.refused_reading if isinstance(result, PrincipalPartParseFailure) else result.value
    if parsed is None:
        return []
    bases: list[BoundClaim] = []
    meaning = record.fields.get(profile.fields.meaning_field or "", "")
    source_evidence = Evidence(
        "confirmed-source",
        record.provenance.location,
        "1",
        record.fields[profile.fields.principal_parts_field],
    )
    if parsed.verb_class is not None:
        claim = Claim(
            candidate_id=f"{identity}:{VERB_CLASS_FEATURE}",
            candidate_text=class_claim_text(parsed),
            kind="label",
            value=parsed.verb_class,
            analyzer="confirmed-source/v1",
            evidence=(source_evidence,),
            profile=profile,
            profile_version=VERB_CLASS_CLAIM_VERSION,
            alternatives=parsed.class_forms,
            extraction=parsed.evidence,
        )
        bases.append(BoundClaim(identity, VERB_CLASS_FEATURE, claim))
    for part in parsed.parts:
        if part.is_omitted or part.display is None:
            continue
        for kind in ("label", "segmentation", "explanation", "translation"):
            claim_kind: ClaimKind = kind
            claim = Claim(
                candidate_id=f"{identity}:{part.role}",
                candidate_text=part.display,
                kind=claim_kind,
                value=part.role if kind == "label" else "No proposal; reviewer-authored evidence required",
                analyzer="confirmed-source/v1",
                evidence=(source_evidence,)
                + (
                    (
                        Evidence(
                            "source-meaning",
                            record.provenance.location,
                            "1",
                            meaning if meaning.strip() else "No source meaning",
                        ),
                    )
                    if kind == "translation"
                    else ()
                ),
                profile=profile,
                profile_version=ROLE_CLAIM_VERSION,
                alternatives=part.candidates,
                supported=kind == "label" and not part.unresolved,
                extraction=parsed.evidence,
            )
            bases.append(BoundClaim(identity, part.role, claim, authorable=not part.unresolved))
    return bases


def principal_assessments(state: ReviewState) -> tuple[ClaimAssessment, ...]:
    # Missing optional proposals do not change the confirmed source-role gate.
    return assessments(tuple(b for b in state.claims if b.decision is not None))
