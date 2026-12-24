"""Versioned offline attestations, independent of identity and destination approval."""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from itertools import zip_longest
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .annotation_sidecar import Layer
from .claim_review import (
    Claim,
    ClaimAssessment,
    Evidence,
    ReviewDecision,
    assess_claim,
    claim_fingerprints,
    fingerprint_under,
    is_current,
    review_claim,
)
from .corpus_model import CorpusId, Sha256
from .profile import DeckProfile


@dataclass(frozen=True)
class BoundClaim:
    identity: str
    feature: str
    claim: Claim
    decision: ReviewDecision | None = None
    authorable: bool = True
    value_model: type[BaseModel] | None = None


class DecisionItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: Literal["accepted", "withheld"]
    reviewer: str
    reason: str
    value: str | None = None
    evidence: tuple[Evidence, ...] | None = None
    selected_sense: str | None = None


class StoredDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    base_fingerprint: str
    decision: ReviewDecision
    value: str | None = None
    evidence: tuple[Evidence, ...] | None = None
    selected_sense: str | None = None


class Sidecar(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    decisions: tuple[StoredDecision, ...] = ()


class CorpusBinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["corpus"] = "corpus"
    corpus_id: CorpusId
    passage_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{1,62}:(?:[A-Za-z0-9._-]|%[0-9A-F]{2})+$", max_length=256)
    passage_hash: Sha256
    annotation_id: Sha256
    layer: Layer

    @model_validator(mode="after")
    def corpus_identity(self) -> Self:
        if not self.passage_id.startswith(f"{self.corpus_id}:"):
            raise ValueError("passage_id must belong to corpus_id")
        return self


class StoredDecisionV2(StoredDecision):
    base_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$", strict=True)
    binding: CorpusBinding

    @model_validator(mode="after")
    def corpus_decision(self) -> Self:
        if self.base_fingerprint != self.decision.claim_fingerprint:
            raise ValueError("corpus decision fingerprint must equal base_fingerprint")
        if self.value is not None or self.evidence is not None or self.selected_sense is not None:
            raise ValueError("corpus decisions cannot author values, evidence or selected senses")
        return self


class SidecarV2(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[2] = 2
    decisions: tuple[StoredDecisionV2, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def version_type(cls, value: object) -> object:
        if isinstance(value, dict) and "version" in value and type(value["version"]) is not int:
            raise ValueError("version must be an integer")
        return value


class UnsupportedVersion(ValueError):
    code = "unsupported_version"


@dataclass(frozen=True)
class Diagnostic:
    code: str
    message: str
    item: int | None = None


def sidecar_path(source: Path) -> Path:
    return Path(f"{source}.claims.json")


def load_sidecar(path: Path) -> Sidecar:
    if not path.exists():
        return Sidecar()
    payload = path.read_text(encoding="utf-8")
    try:
        raw = json.loads(payload)
    except RecursionError as error:
        raise ValueError("deck decision JSON is nested too deeply") from error
    if isinstance(raw, dict) and "version" in raw and raw["version"] != 1:
        raise UnsupportedVersion("unsupported_version: deck claims require version 1")
    return Sidecar.model_validate_json(payload)


def authored_claim(
    base: Claim, value: str | None, evidence: tuple[Evidence, ...] | None, selected_sense: str | None = None
) -> Claim:
    if value is None:
        if evidence is not None or selected_sense is not None:
            raise ValueError("authored evidence requires a value")
        return base
    if not evidence:
        raise ValueError("authored values require their own evidence")
    # A form translation is in the profile's language, which therefore must be German or English.
    if base.kind == "translation" and base.profile.language_tag.lower().split("-")[0] not in {"de", "en"}:
        raise ValueError("Unsupported form translation language; German (de) or English (en) is required")
    return replace(
        base,
        value=value,
        evidence=evidence,
        analyzer="reviewer-authored/v1",
        supported=True,
        selected_sense=selected_sense if selected_sense is not None else base.selected_sense,
    )


@dataclass(frozen=True)
class RematchedDecision:
    """A stored deck decision that is current now, although v0.5.0 would call it stale."""

    entry: StoredDecision
    claim: BoundClaim


@dataclass(frozen=True)
class Resolution:
    """Which stored decision counts for each claim, keyed by the base claim's ``Claim.fingerprint``."""

    claims: tuple[BoundClaim, ...]
    diagnostics: tuple[Diagnostic, ...]
    counting: Mapping[str, StoredDecision]
    # File positions of every valid entry per claim, also of those that do not count.
    positions: Mapping[str, tuple[int, ...]]
    rematched: tuple[RematchedDecision, ...]
    stale_rejections: int


def _match(claims: Sequence[BoundClaim], wanted: Collection[str]) -> dict[str, tuple[int, DeckProfile]]:
    """Find the claim, and the profile that explains it, for each wanted fingerprint that is current."""
    found: dict[str, tuple[int, DeckProfile]] = {}
    missing = set(wanted)
    # One kind of fingerprint for all claims at a time: usually the first or second explains everything.
    for candidates in zip_longest(*(claim_fingerprints(b.claim) for b in claims)):
        if not missing:
            break
        for position, candidate in enumerate(candidates):
            if candidate is not None and candidate[1] in missing:
                found[candidate[1]] = (position, candidate[0])
        missing -= found.keys()
    return found


def _counting(matches: Sequence[tuple[int, StoredDecision, str]]) -> StoredDecision | None:
    """A rejection wins; acceptances of different values cancel out; otherwise the last entry speaks."""
    rejections = [entry for _, entry, _ in matches if entry.decision.status == "withheld"]
    if rejections:
        return rejections[-1]
    return matches[-1][1] if len({value for _, _, value in matches}) == 1 else None


def resolve_decisions(claims: Sequence[BoundClaim], sidecar: Sidecar) -> Resolution:
    found = _match(claims, {entry.base_fingerprint for entry in sidecar.decisions})
    matches: dict[str, list[tuple[int, StoredDecision, str]]] = {}
    seen: set[str] = set()
    diagnostics: list[Diagnostic] = []
    rematched: list[RematchedDecision] = []
    stale_rejections = 0
    for index, entry in enumerate(sidecar.decisions):
        match = found.get(entry.base_fingerprint)
        if match is None:
            diagnostics.append(Diagnostic("stale", "Stale or unmatched decision ignored", index))
            stale_rejections += entry.decision.status == "withheld"
            continue
        bound, profile = claims[match[0]], match[1]
        key = bound.claim.fingerprint
        if key in seen and not bound.claim.is_deck_claim:
            diagnostics.append(Diagnostic("conflict", "Duplicate decisions ignored", index))
            matches.pop(key, None)
            continue
        seen.add(key)
        claim = authored_claim(bound.claim, entry.value, entry.evidence, entry.selected_sense)
        if entry.decision.claim_fingerprint != fingerprint_under(claim, profile) or (
            entry.decision.status == "accepted" and not claim.supported
        ):
            diagnostics.append(Diagnostic("stale", "Invalid claim binding ignored", index))
            stale_rejections += entry.decision.status == "withheld"
            continue
        matches.setdefault(key, []).append((index, entry, claim.value))
        if entry.base_fingerprint != key:
            rematched.append(RematchedDecision(entry, bound))
    counting: dict[str, StoredDecision] = {}
    for key, entries in matches.items():
        winner = _counting(entries)
        if winner is not None:
            counting[key] = winner
        for index, entry, _ in entries:
            if winner is None:
                message = "Conflicting acceptances of the same claim ignored"
            elif entry.decision.status != winner.decision.status:
                message = "Acceptance ignored; a rejection of the same claim counts"
            else:
                continue
            diagnostics.append(Diagnostic("duplicate", message, index))
    return Resolution(
        claims=tuple(_decided(bound, counting.get(bound.claim.fingerprint)) for bound in claims),
        diagnostics=tuple(sorted(diagnostics, key=lambda d: -1 if d.item is None else d.item)),
        counting=counting,
        positions={key: tuple(index for index, _, _ in entries) for key, entries in matches.items()},
        rematched=tuple(rematched),
        stale_rejections=stale_rejections,
    )


def _decided(bound: BoundClaim, entry: StoredDecision | None) -> BoundClaim:
    if entry is None:
        return bound
    claim = authored_claim(bound.claim, entry.value, entry.evidence, entry.selected_sense)
    return replace(bound, claim=claim, decision=entry.decision)


def resolve_claims(
    claims: Sequence[BoundClaim], sidecar: Sidecar
) -> tuple[tuple[BoundClaim, ...], tuple[Diagnostic, ...]]:
    resolution = resolve_decisions(claims, sidecar)
    return resolution.claims, resolution.diagnostics


def assessments(claims: Sequence[BoundClaim]) -> tuple[ClaimAssessment, ...]:
    return tuple(assess_claim(b.claim, b.decision) for b in claims)


def claim_report(bound: BoundClaim) -> dict[str, object]:
    assessment = assess_claim(bound.claim, bound.decision)
    return {
        "identity": bound.identity,
        "candidate_id": bound.claim.candidate_id,
        "feature": bound.feature,
        "kind": bound.claim.kind,
        "selected_sense": bound.claim.selected_sense,
        "language": bound.claim.profile.language_tag if bound.claim.kind == "translation" else None,
        "form": bound.claim.candidate_text,
        "value": bound.claim.value if bound.claim.supported else None,
        "alternatives": list(bound.claim.alternatives),
        "evidence": [asdict(e) for e in bound.claim.evidence],
        "fingerprint": bound.claim.fingerprint,
        "status": assessment.status,
        "review_status": bound.decision.status
        if bound.decision is not None and is_current(bound.claim, bound.decision)
        else "open",
        "reason": assessment.reason,
    }


def _replace_entries(
    stored: Sequence[StoredDecision], positions: Mapping[str, tuple[int, ...]], written: Mapping[str, StoredDecision]
) -> tuple[StoredDecision, ...]:
    """Put each new entry where the first one it replaces was, drop the rest and append the others."""
    replaced = {index for key in written for index in positions.get(key, ())}
    first = {min(positions[key]): entry for key, entry in written.items() if key in positions}
    kept = (first.get(index, entry) for index, entry in enumerate(stored) if index in first or index not in replaced)
    return (*kept, *(entry for key, entry in written.items() if key not in positions))


def record_batch(path: Path, claims: Sequence[BoundClaim], items: Sequence[object]) -> tuple[Diagnostic, ...]:
    """Validate every item before one atomic replacement; serialize concurrent writers."""
    with Path(f"{path}.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sidecar = load_sidecar(path)
        resolution = resolve_decisions(claims, sidecar)
        blocking = tuple(d for d in resolution.diagnostics if d.code != "duplicate")
        if blocking:
            return blocking
        named = (raw.get("fingerprint") for raw in items if isinstance(raw, dict))
        lookup = _match(resolution.claims, {value for value in named if isinstance(value, str)})
        written: dict[str, StoredDecision] = {}
        proposals: dict[str, StoredDecision] = {}
        item_indexes: dict[str, int] = {}
        errors: list[Diagnostic] = []
        for index, raw in enumerate(items):
            try:
                item = DecisionItem.model_validate(raw)
                match = lookup.get(item.fingerprint)
                if match is None:
                    errors.append(Diagnostic("stale", "Fingerprint is not a current claim", index))
                    continue
                base, bound = claims[match[0]], resolution.claims[match[0]]
                if item.value is not None and not base.authorable:
                    raise ValueError("unresolved source forms require separate source correction")
                if item.value is not None and base.value_model is not None:
                    base.value_model.model_validate_json(item.value)
                claim = authored_claim(bound.claim, item.value, item.evidence, item.selected_sense)
                # Role labels are canonical slots, never free-text identity changes.
                if (
                    base.claim.profile_version == "principal-parts/v1"
                    and claim.kind == "label"
                    and claim.value != base.feature
                ):
                    raise ValueError("role label must match the confirmed canonical role")
                decision = review_claim(claim, status=item.status, reviewer=item.reviewer, reason=item.reason)
                key = base.claim.fingerprint
                previous = resolution.counting.get(key)
                entry = StoredDecision(
                    base_fingerprint=base.claim.primary_fingerprint,
                    decision=decision,
                    value=item.value if item.value is not None else (previous.value if previous else None),
                    evidence=item.evidence if item.value is not None else (previous.evidence if previous else None),
                    selected_sense=claim.selected_sense,
                )
                repeated = previous is not None and _same_value(claim, bound.claim)
                unchanged = (
                    repeated
                    and previous is not None
                    and replace(previous.decision, claim_fingerprint=decision.claim_fingerprint) == decision
                )
                if (repeated and not unchanged) or proposals.get(key, entry) != entry:
                    errors.append(Diagnostic("conflict", "Conflicting decision for the same claim", index))
                else:
                    proposals[key] = entry
                    item_indexes[key] = index
                    if not unchanged:
                        written[key] = entry
            except ValueError as error:
                errors.append(Diagnostic("invalid", str(error), index))
        updated = Sidecar(decisions=_replace_entries(sidecar.decisions, resolution.positions, written))
        proposed, _ = resolve_claims(claims, updated)
        accepted: dict[tuple[str, str], set[str]] = {}
        for bound in proposed:
            if assess_claim(bound.claim, bound.decision).status == "accepted":
                accepted.setdefault((bound.claim.candidate_id, bound.claim.kind), set()).add(bound.claim.value)
        for base, bound in zip(claims, proposed, strict=True):
            if len(accepted.get((bound.claim.candidate_id, bound.claim.kind), set())) > 1:
                errors.append(
                    Diagnostic(
                        "conflict", "Conflicting accepted alternatives", item_indexes.get(base.claim.fingerprint)
                    )
                )
        if errors:
            return tuple(errors)
        payload = updated.model_dump_json(indent=2) + "\n"
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
        return ()


def _same_value(claim: Claim, current: Claim) -> bool:
    """Whether an item repeats the decided value rather than writing a new one."""
    if not claim.is_deck_claim:
        return claim.fingerprint == current.fingerprint
    return (claim.value, claim.evidence, claim.selected_sense) == (
        current.value,
        current.evidence,
        current.selected_sense,
    )
