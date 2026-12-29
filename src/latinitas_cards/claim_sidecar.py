"""Versioned offline attestations, independent of identity and destination approval."""

from __future__ import annotations

import fcntl
import json
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from itertools import zip_longest
from pathlib import Path
from typing import Literal, NamedTuple, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .annotation_sidecar import Layer
from .atomic_io import atomic_replace
from .canonical import digest
from .claim_review import (
    NOMINAL_CLAIM_VERSION,
    ROLE_CLAIM_VERSION,
    VERB_CLASS_CLAIM_VERSION,
    Claim,
    ClaimAssessment,
    ClaimKind,
    Evidence,
    ReviewDecision,
    assess_claim,
    at_row,
    claim_fingerprints,
    claims_before_separation,
    csv_row,
    fingerprint_under,
    fingerprints_under_other_labels,
    is_current,
    review_claim,
)
from .corpus_model import CorpusId, Sha256
from .principal_parts import VERB_CLASSES
from .profile import DeckProfile

PARSING_CLAIM_VERSION = "contextual-form-parsing/v1"
ABSENT_FORM = "absent_form"
_ABSENT_FORM_MESSAGE = 'Stored acceptance of "-" ignored: it marks an absent form and is never a form itself'


@dataclass(frozen=True)
class BoundClaim:
    identity: str
    feature: str
    claim: Claim
    decision: ReviewDecision | None = None
    authorable: bool = True
    value_model: type[BaseModel] | None = None
    # ``decision`` rejects the form that this role had before a parsing setting changed it. It keeps
    # withholding the role until someone decides on the new form.
    rejected_before_separation: bool = False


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


class DecidedClaim(BaseModel):
    """Which claim a deck decision is about. It never makes a decision count: only the fingerprints do."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    note: str = Field(min_length=1)
    role: str = Field(min_length=1)
    kind: ClaimKind
    # The CSV row of the note at that time, which the fingerprints contain; None for a package.
    row: int | None = Field(ge=1)

    @classmethod
    def of(cls, claim: Claim) -> Self:
        note, _, role = claim.candidate_id.partition(":")
        return cls(note=note, role=role, kind=claim.kind, row=csv_row(claim))


class RecordedDecision(StoredDecision):
    """A deck decision that names its claim, so that it still counts after its CSV row has moved."""

    claim: DecidedClaim


class Sidecar(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    decisions: tuple[StoredDecision, ...] = ()


class ArchivedDecision(BaseModel):
    """A decision that never counts again, even if its exact source text returns."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entry: StoredDecision
    archived_at: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
    reason: Literal["stale", "duplicate"]


class PreviousFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ArchivedSidecar(BaseModel):
    """A deck decision file once entries are archived; one without archived entries stays version 1."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[3] = 3
    decisions: tuple[StoredDecision, ...] = ()
    archived: tuple[ArchivedDecision, ...] = Field(min_length=1)
    # The complete file that the last archiving replaced.
    previous_file: PreviousFile


class ArchivedDeckDecision(ArchivedDecision):
    entry: RecordedDecision | StoredDecision


class RecordedSidecar(BaseModel):
    """A deck decision file once a decision names its claim; earlier entries stay in it as they were."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[4] = 4
    decisions: tuple[RecordedDecision | StoredDecision, ...] = ()
    archived: tuple[ArchivedDeckDecision, ...] = ()
    # The complete file that the last archiving replaced.
    previous_file: PreviousFile | None = None

    @model_validator(mode="after")
    def archive_names_its_source(self) -> Self:
        if bool(self.archived) != (self.previous_file is not None):
            raise ValueError("previous_file must be given exactly if entries are archived")
        return self


type DeckSidecar = Sidecar | ArchivedSidecar | RecordedSidecar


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


class DecisionFileError(ValueError):
    """The message names the decision file and the next step."""


class UnsupportedVersion(DecisionFileError):
    code = "unsupported_version"


@dataclass(frozen=True)
class Diagnostic:
    code: str
    message: str
    item: int | None = None


def sidecar_path(source: Path) -> Path:
    return Path(f"{source}.claims.json")


def entry_sha256(entry: StoredDecision) -> str:
    """The digest of one whole stored decision, which names it in reports and for ``archive-stale --entry``."""
    return digest(entry.model_dump(mode="json")).removeprefix("sha256:")


def parse_sidecar(payload: bytes) -> DeckSidecar:
    try:
        raw = json.loads(payload)
    except RecursionError as error:
        raise ValueError("deck decision JSON is nested too deeply") from error
    if isinstance(raw, dict) and "version" in raw and raw["version"] != 1:
        if type(raw["version"]) is int and raw["version"] == 3:
            return ArchivedSidecar.model_validate_json(payload)
        if type(raw["version"]) is int and raw["version"] == 4:
            return RecordedSidecar.model_validate_json(payload)
        raise UnsupportedVersion("unsupported_version: deck claims require version 1, 3 or 4")
    return Sidecar.model_validate_json(payload)


def unreadable_decisions(path: Path, error: Exception) -> DecisionFileError:
    """Name the decision file and the next step for an error of ``parse_sidecar`` or of reading the file."""
    if isinstance(error, UnsupportedVersion):
        return UnsupportedVersion(
            f"{error}. The decision file {path} has another one. If a newer version of this tool wrote it, use that "
            "version."
        )
    # The reason comes last, because it can be so long that it is cut off.
    return DecisionFileError(
        f"The decision file {path} cannot be read. Make it readable or restore it from a backup, then repeat the "
        "command. If you move it away instead, its decisions no longer count, also its rejections. "
        f"Reason: {error}"
    )


def load_sidecar(path: Path) -> DeckSidecar:
    if not path.exists():
        return Sidecar()
    try:
        return parse_sidecar(path.read_bytes())
    except (OSError, ValueError) as error:
        raise unreadable_decisions(path, error) from error


def load_decisions(path: Path, claims: Sequence[BoundClaim]) -> DeckSidecar:
    """Load the decisions on ``claims``; only a deck file can have a later version than 1."""
    sidecar = load_sidecar(path)
    if not isinstance(sidecar, Sidecar) and not all(b.claim.is_deck_claim for b in claims):
        raise UnsupportedVersion("unsupported_version: phrase and form-parsing claims require version 1")
    return sidecar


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
    # Every current rejection of a form-parsing claim, also one that a later rejection hides.
    rejections: Mapping[str, ReviewDecision]
    # The claim that each current rejection is about, by file position, also for an earlier form.
    rejected_claims: Mapping[int, BoundClaim]
    # Why each stale entry matches no claim, by file position, as far as the file lets us tell.
    stale_reasons: Mapping[int, str]


def match_claims(claims: Sequence[BoundClaim], wanted: Collection[str]) -> dict[str, tuple[int, DeckProfile]]:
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


class Match(NamedTuple):
    """The claim that a stored decision names."""

    position: int
    profile: DeckProfile
    # The claim as it was when the decision was recorded: a CSV note can have moved since.
    claim: Claim


def match_entries(claims: Sequence[BoundClaim], entries: Iterable[StoredDecision]) -> dict[str, Match]:
    """Find the claim that each entry names, by its ``base_fingerprint``.

    An entry that records its claim is compared with that claim only, in the row that it had then. Its
    fingerprint contains the identity and the text of the note, so it can match no other note.
    """
    recorded = []
    unnamed = set()
    for entry in entries:
        if isinstance(entry, RecordedDecision):
            recorded.append(entry)
        else:
            unnamed.add(entry.base_fingerprint)
    found = {
        fingerprint: Match(position, profile, claims[position].claim)
        for fingerprint, (position, profile) in match_claims(claims, unnamed).items()
    }
    if not recorded:
        return found
    positions: dict[tuple[str, str], list[int]] = {}
    for position, bound in enumerate(claims):
        positions.setdefault((bound.claim.candidate_id, bound.claim.kind), []).append(position)
    for entry in recorded:
        for position in positions.get((f"{entry.claim.note}:{entry.claim.role}", entry.claim.kind), ()):
            claim = at_row(claims[position].claim, entry.claim.row)
            for profile, fingerprint in claim_fingerprints(claim):
                if fingerprint == entry.base_fingerprint:
                    found[fingerprint] = Match(position, profile, claim)
                    break
    return found


def claims_named_by(claims: Sequence[BoundClaim], entries: Iterable[StoredDecision]) -> Sequence[BoundClaim]:
    """The claims on every note that ``entries`` can be about; one that does not record its claim can name any."""
    notes = set()
    for entry in entries:
        if not isinstance(entry, RecordedDecision):
            return claims
        notes.add(entry.claim.note)
    return [bound for bound in claims if note_of(bound) in notes]


def note_of(bound: BoundClaim) -> str:
    """The note of a claim as a decision records it."""
    return bound.claim.candidate_id.partition(":")[0]


def _counting(matches: Sequence[tuple[int, StoredDecision, str]]) -> StoredDecision | None:
    """A rejection wins; acceptances of different values cancel out; otherwise the last entry speaks."""
    rejections = [entry for _, entry, _ in matches if entry.decision.status == "withheld"]
    if rejections:
        return rejections[-1]
    return matches[-1][1] if len({value for _, _, value in matches}) == 1 else None


def _reviewed_claim(match: Match, entry: StoredDecision, index: int) -> Claim | None:
    """The claim that a stored decision is about, unless the decision is not valid for it."""
    try:
        claim = authored_claim(match.claim, entry.value, entry.evidence, entry.selected_sense)
    except ValueError as error:
        raise ValueError(f"Stored decision {index}: {error} (entry {entry_sha256(entry)})") from error
    if entry.decision.claim_fingerprint != fingerprint_under(claim, match.profile) or (
        entry.decision.status == "accepted" and not claim.supported
    ):
        return None
    return claim


def _decided(bound: BoundClaim, entry: StoredDecision, match: Match) -> BoundClaim:
    claim = authored_claim(bound.claim, entry.value, entry.evidence, entry.selected_sense)
    decision = entry.decision
    if match.claim is not bound.claim:  # The note has moved, so the decision gets the fingerprint of its new row.
        decision = replace(decision, claim_fingerprint=fingerprint_under(claim, match.profile))
    return replace(bound, claim=claim, decision=decision)


def _decisions_before_separation(
    claims: Sequence[BoundClaim], refused: Sequence[BoundClaim], sidecar: DeckSidecar, unmatched: Collection[int]
) -> tuple[dict[str, ReviewDecision], dict[int, BoundClaim]]:
    """Find decisions on forms that a parsing setting changed, except acceptances, which become stale.

    Returns the rejection that counts for each current claim, and the earlier claim for the file position
    of each rejection and of each acceptance of ``-``.
    """
    if not unmatched:
        return {}, {}
    entries = [sidecar.decisions[index] for index in unmatched]
    earlier: list[tuple[BoundClaim | None, BoundClaim]] = [
        (b, replace(b, claim=claim))
        for b in claims_named_by(claims, entries)
        for claim in claims_before_separation(b.claim)
    ]
    earlier += ((None, b) for b in refused)
    found = match_entries([before for _, before in earlier], entries)
    rejected: dict[str, ReviewDecision] = {}
    positions: dict[int, BoundClaim] = {}
    for index in sorted(unmatched):
        entry = sidecar.decisions[index]
        match = found.get(entry.base_fingerprint)
        if match is None or _reviewed_claim(match, entry, index) is None:
            continue
        now, before = earlier[match.position]
        if entry.decision.status == "accepted" and not before.claim.is_lone_dash:
            continue
        positions[index] = before
        if (
            entry.decision.status == "withheld"
            and now is not None
            and now.claim.candidate_id == before.claim.candidate_id
        ):
            decision = _decided(before, entry, match).decision
            assert decision is not None
            rejected[now.claim.fingerprint] = decision
    return rejected, positions


def _is_parsing_claim(claim: Claim) -> bool:
    return claim.profile_version == PARSING_CLAIM_VERSION


def _currently(bound: BoundClaim, status: Literal["accepted", "withheld"]) -> bool:
    decision = bound.decision
    return decision is not None and decision.status == status and is_current(bound.claim, decision)


def _rejections(claims: Sequence[BoundClaim]) -> dict[str, ReviewDecision]:
    """The current rejections of form-parsing claims, which win over every acceptance of the same claim."""
    return {
        b.claim.fingerprint: b.decision
        for b in claims
        if b.decision is not None and _is_parsing_claim(b.claim) and _currently(b, "withheld")
    }


def _stored_rejections(
    claims: Sequence[BoundClaim], found: Mapping[str, Match], sidecar: DeckSidecar
) -> tuple[set[str], dict[str, ReviewDecision]]:
    """The valid rejections of form-parsing claims in the decision file.

    Returns the base fingerprints of their entries, and each rejection under the claim it is about,
    which has its own fingerprint if the reviewer authored a value.
    """
    rejected: set[str] = set()
    rejections: dict[str, ReviewDecision] = {}
    for index, entry in enumerate(sidecar.decisions):
        match = found.get(entry.base_fingerprint)
        if match is None or entry.decision.status != "withheld":
            continue
        bound = claims[match.position]
        if _is_parsing_claim(bound.claim) and (claim := _reviewed_claim(match, entry, index)) is not None:
            rejected.add(bound.claim.fingerprint)
            rejections[claim.fingerprint] = entry.decision
    return rejected, rejections


def _release_hint(fingerprint: str) -> str:
    return f"To release claim {fingerprint}, accept it with --value and new --evidence of your own"


def _let_rejections_win(
    claims: Sequence[BoundClaim],
    matches: Mapping[str, Sequence[tuple[int, StoredDecision, str]]],
    counting: dict[str, StoredDecision],
    rejections: Mapping[str, ReviewDecision],
    rejected: Collection[str],
    found: Mapping[str, Match],
) -> tuple[tuple[BoundClaim, ...], list[Diagnostic]]:
    """Decide the claims, replace each acceptance of a rejected form-parsing claim, and report what does not count.

    Stored acceptances that lose are removed from ``counting``.
    """
    decided = [
        _decided(bound, entry, found[entry.base_fingerprint])
        if (entry := counting.get(bound.claim.fingerprint)) is not None
        else bound
        for bound in claims
    ]
    resolved: list[BoundClaim] = []
    overridden: set[str] = set()
    diagnostics: list[Diagnostic] = []
    for base, bound in zip(claims, decided, strict=True):
        fingerprint = bound.claim.fingerprint
        if fingerprint not in rejections or not _currently(bound, "accepted"):
            resolved.append(bound)
            continue
        resolved.append(replace(bound, decision=rejections[fingerprint]))
        if bound is base:  # No stored decision counts here, so the acceptance is embedded.
            message = f"Embedded acceptance ({bound.feature}) does not count: the same claim is rejected"
            diagnostics.append(Diagnostic("duplicate", f"{message}. {_release_hint(fingerprint)}"))
        else:
            overridden.add(base.claim.fingerprint)
    for key in overridden:
        del counting[key]
    unreported = {key: entries for key, entries in matches.items() if key in rejected or key in overridden}
    for base, bound in zip(claims, resolved, strict=True):
        key = base.claim.fingerprint
        # An input can list a claim twice, but its entries are reported once.
        for index, entry, _ in unreported.pop(key, ()):
            if entry is counting.get(key):
                continue
            status, reviewed = entry.decision.status, entry.decision.claim_fingerprint
            if status == "withheld":
                effect = f"is not shown: a later one is. It still rejects claim {reviewed}"
            elif reviewed in rejections:
                effect = "does not count: the same claim is rejected"
            elif key in counting:
                effect = "does not count: a rejection of this proposal does"
            else:
                effect = "does not count: several entries for this proposal cancel each other"
            message = f"Stored decision {index} ({bound.feature}, {status}) {effect}"
            hint = _release_hint(bound.claim.fingerprint)
            if status == "withheld" and reviewed != bound.claim.fingerprint:
                hint += ". A release stored for this proposal also removes this hidden rejection"
            diagnostics.append(Diagnostic("duplicate", f"{message}. {hint}", index))
    return tuple(resolved), diagnostics


def _ignored(code: str, message: str, index: int, entry: StoredDecision) -> Diagnostic:
    """Name the entry by its digest, because its position moves when the file changes."""
    return Diagnostic(code, f"{message} (entry {entry_sha256(entry)})", index)


def _other_labels(claims: Sequence[BoundClaim], wanted: Collection[str]) -> dict[str, str]:
    """What each wanted decision was about, if it was made on a noun or adjective that is labelled differently now."""
    if not wanted:
        return {}
    return {
        fingerprint: f'"{claim.candidate_text}" ({role}, {claim.kind}) of {claim.evidence[0].reference}. This version '
        f"labels that note differently, so check its open claims: {claim.evidence[0].text}"
        for claim in (bound.claim for bound in claims)
        for role, fingerprint in fingerprints_under_other_labels(claim)
        if fingerprint in wanted
    }


def _why_stale(
    entry: StoredDecision,
    from_csv: bool,
    present: Mapping[str, BoundClaim],
    absent: Mapping[str, str],
) -> str:
    """What an entry that matches no claim was about, and what has changed since.

    ``present`` holds a claim of every note that makes some.
    """
    if not isinstance(entry, RecordedDecision):
        if not from_csv:
            return ""
        return (
            "It was recorded without its note, so it also stops counting if its row has moved. Put the rows back "
            "in their old order, or decide again"
        )
    about = entry.claim
    verb = "rejected" if entry.decision.status == "withheld" else "accepted"
    row = "" if about.row is None else f", then in row {about.row}"
    subject = f"It {verb} {about.role} ({about.kind}) of note {about.note}{row}"
    if about.note in present:
        location = present[about.note].claim.evidence[0].reference
        changed = "text" if from_csv else "text or the Anki note ID"
        return (
            f"{subject}. The {changed} of that note, now {location}, or a setting or a reference has changed since, "
            "or `claim` was edited in the decision file"
        )
    reason = absent.get(
        about.note,
        "No note has this identity now: the note was removed, its ID, its word class or the identity file of the "
        "source has changed, its row waits for an identity decision, or `claim` was edited in the decision file",
    )
    return f"{subject}. {reason}"


def resolve_decisions(
    claims: Sequence[BoundClaim],
    sidecar: DeckSidecar,
    refused: Sequence[BoundClaim] = (),
    absent: Mapping[str, str] | None = None,
) -> Resolution:
    """Apply the stored decisions to ``claims``.

    ``refused`` holds the claims that earlier parsing settings gave notes that make no claims now. A
    rejection of one of them has nothing to withhold, but it is not stale. ``absent`` says why a note of the
    source makes no claims.
    """
    found = match_entries(claims, sidecar.decisions)
    embedded = _rejections(claims)
    stored, stored_rejections = _stored_rejections(claims, found, sidecar)
    rejected = embedded.keys() | stored
    matches: dict[str, list[tuple[int, StoredDecision, str]]] = {}
    seen: Counter[str] = Counter()
    diagnostics: list[Diagnostic] = []
    rematched: list[RematchedDecision] = []
    stale_rejections = 0
    unmatched = {i for i, entry in enumerate(sidecar.decisions) if entry.base_fingerprint not in found}
    earlier, before = _decisions_before_separation(claims, refused, sidecar, unmatched)
    unknown = [sidecar.decisions[i] for i in unmatched - before.keys()]
    possible = claims_named_by(claims, unknown)
    relabelled = _other_labels(possible, {entry.base_fingerprint for entry in unknown})
    stale_reasons: dict[int, str] = {}
    from_csv = bool(claims) and csv_row(claims[0].claim) is not None
    present = {note_of(bound): bound for bound in possible}
    rejected_claims = {i: bound for i, bound in before.items() if sidecar.decisions[i].decision.status == "withheld"}
    for index, entry in enumerate(sidecar.decisions):
        match = found.get(entry.base_fingerprint)
        if index in before:
            if index not in rejected_claims:
                diagnostics.append(_ignored(ABSENT_FORM, _ABSENT_FORM_MESSAGE, index, entry))
            continue
        if match is None:
            stale = _ignored("stale", "Stale or unmatched decision ignored", index, entry)
            if (subject := relabelled.get(entry.base_fingerprint)) is not None:
                verb = "rejected" if entry.decision.status == "withheld" else "accepted"
                stale_reasons[index] = f"It {verb} {subject}"
                stale = replace(stale, message=f"{stale.message}: it {verb} {subject}")
            elif reason := _why_stale(entry, from_csv, present, absent or {}):
                stale_reasons[index] = reason
                stale = replace(stale, message=f"{stale.message}. {reason}")
            diagnostics.append(stale)
            stale_rejections += entry.decision.status == "withheld"
            continue
        bound = claims[match.position]
        key = bound.claim.fingerprint
        seen[key] += 1
        if seen[key] > 1 and not bound.claim.is_deck_claim and key not in rejected:
            diagnostics.append(_ignored("conflict", "Duplicate decisions ignored", index, entry))
            matches.pop(key, None)
            continue
        claim = _reviewed_claim(match, entry, index)
        if claim is None:
            diagnostics.append(_ignored("stale", "Invalid claim binding ignored", index, entry))
            stale_rejections += entry.decision.status == "withheld"
            continue
        matches.setdefault(key, []).append((index, entry, claim.value))
        if entry.decision.status == "withheld":
            rejected_claims[index] = bound
        if entry.base_fingerprint != key:
            rematched.append(RematchedDecision(entry, bound))
    counting: dict[str, StoredDecision] = {}
    dashes = {b.claim.fingerprint for b in claims if b.claim.is_lone_dash}
    for key, entries in matches.items():
        winner = _counting(entries)
        if key in dashes and (winner is None or winner.decision.status == "accepted"):
            diagnostics += (_ignored(ABSENT_FORM, _ABSENT_FORM_MESSAGE, index, entry) for index, entry, _ in entries)
            continue
        if key in rejected and seen[key] > 1 and winner is not None and winner.decision.status == "accepted":
            winner = None  # Several entries without a valid rejection cancel out, so they release nothing.
        if winner is not None:
            counting[key] = winner
        if key in rejected:
            continue
        for index, entry, _ in entries:
            if winner is None:
                message = "Conflicting acceptances of the same claim ignored"
            elif entry.decision.status != winner.decision.status:
                message = "Acceptance ignored; a rejection of the same claim counts"
            else:
                continue
            diagnostics.append(_ignored("duplicate", message, index, entry))
    rejections = embedded | stored_rejections
    resolved, ignored = _let_rejections_win(claims, matches, counting, rejections, rejected, found)
    diagnostics += ignored
    return Resolution(
        claims=tuple(
            replace(bound, decision=earlier[key], rejected_before_separation=True)
            if bound.decision is None and (key := bound.claim.fingerprint) in earlier
            else bound
            for bound in resolved
        ),
        diagnostics=tuple(sorted(diagnostics, key=lambda d: -1 if d.item is None else d.item)),
        counting=counting,
        positions={key: tuple(index for index, _, _ in entries) for key, entries in matches.items()},
        rematched=tuple(rematched),
        stale_rejections=stale_rejections,
        rejections=rejections,
        rejected_claims=rejected_claims,
        stale_reasons=stale_reasons,
    )


def resolve_claims(
    claims: Sequence[BoundClaim], sidecar: DeckSidecar
) -> tuple[tuple[BoundClaim, ...], tuple[Diagnostic, ...]]:
    resolution = resolve_decisions(claims, sidecar)
    return resolution.claims, resolution.diagnostics


def assessments(claims: Sequence[BoundClaim]) -> tuple[ClaimAssessment, ...]:
    return tuple(assess_claim(b.claim, b.decision) for b in claims)


def claim_report(bound: BoundClaim) -> dict[str, object]:
    assessment = assess_claim(bound.claim, bound.decision)
    reason = assessment.reason
    if bound.rejected_before_separation and bound.decision is not None:
        review_status, reason = "rejected_before_separation", bound.decision.reason
    elif bound.decision is not None and is_current(bound.claim, bound.decision):
        review_status = bound.decision.status
    else:
        review_status = "open"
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
        "review_status": review_status,
        "reason": reason,
    }


def _replace_entries(
    stored: Sequence[StoredDecision], positions: Mapping[str, tuple[int, ...]], written: Mapping[str, StoredDecision]
) -> tuple[StoredDecision, ...]:
    """Put each new entry where the first one it replaces was, drop the rest and append the others."""
    replaced = {index for key in written for index in positions.get(key, ())}
    first = {min(positions[key]): entry for key, entry in written.items() if key in positions}
    kept = (first.get(index, entry) for index, entry in enumerate(stored) if index in first or index not in replaced)
    return (*kept, *(entry for key, entry in written.items() if key not in positions))


def _with_decisions(sidecar: DeckSidecar, decisions: tuple[StoredDecision, ...]) -> DeckSidecar:
    """The file with other decisions; the first one that records its claim gives it version 4."""
    if isinstance(sidecar, RecordedSidecar) or not any(isinstance(entry, RecordedDecision) for entry in decisions):
        return sidecar.model_copy(update={"decisions": decisions})
    if isinstance(sidecar, Sidecar):
        return RecordedSidecar(decisions=decisions)
    return RecordedSidecar(
        decisions=decisions,
        archived=tuple(ArchivedDeckDecision(**dict(each)) for each in sidecar.archived),
        previous_file=sidecar.previous_file,
    )


def _still_listed(fingerprint: str, key: str, claims: Sequence[BoundClaim], proposed: Sequence[BoundClaim]) -> bool:
    """Whether a claim that ``key`` no longer rejects is accepted now or belongs to another proposal in the input.

    Another proposal no longer needs the rejection once another claim is accepted for it.
    """
    for base, bound in zip(claims, proposed, strict=True):
        if _currently(bound, "accepted"):
            if bound.claim.fingerprint == fingerprint:
                return True
        elif base.claim.fingerprint == fingerprint and fingerprint != key:
            return True
    return False


def _ended_rejection(fingerprint: str, shown: str, visible: bool) -> str:
    """Why a decision on the proposal that shows ``shown`` may not replace the rejection of ``fingerprint``."""
    if shown == fingerprint:
        return (
            f"Claim {fingerprint} is already rejected and stays rejected. This decision would replace that "
            "rejection, but another proposal in the input has the same claim"
        )
    first = f"first reject claim {fingerprint}" + ("" if visible else " in the input")
    return f"This would also end a hidden rejection that another proposal in the input needs. To keep it, {first}"


@contextmanager
def decisions_lock(path: Path) -> Iterator[None]:
    """Serialize every writer of one decision file; read its state only while holding this lock."""
    with Path(f"{path}.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


# Replaces the decision file for a caller that already holds its lock and gives this instead of taking it again.
type HeldWriter = Callable[[bytes], None]


def write_sidecar(path: Path, sidecar: DeckSidecar, held: HeldWriter | None = None) -> None:
    payload = (sidecar.model_dump_json(indent=2) + "\n").encode("utf-8")
    if held is None:
        atomic_replace(path, payload)
    else:
        held(payload)


def record_batch(
    path: Path,
    claims: Sequence[BoundClaim],
    items: Sequence[object],
    refused: Sequence[BoundClaim] = (),
    *,
    held: HeldWriter | None = None,
) -> tuple[Diagnostic, ...]:
    """Validate every item before one atomic replacement; serialize concurrent writers."""
    with decisions_lock(path) if held is None else nullcontext():
        sidecar = load_decisions(path, claims)
        updated, errors = plan_decisions(claims, sidecar, resolve_decisions(claims, sidecar, refused), items)
        if not errors and updated != sidecar:
            write_sidecar(path, updated, held)
        return errors


def plan_decisions(
    claims: Sequence[BoundClaim], sidecar: DeckSidecar, resolution: Resolution, items: Sequence[object]
) -> tuple[DeckSidecar, tuple[Diagnostic, ...]]:
    """The decision file with every item recorded, or why one of them cannot be; writes nothing.

    Stale entries stay where they are and block no other claim. In a phrase or form-parsing file, a stale
    entry blocks a decision on the claim it names, and entries that cancel each other block the whole file.
    """
    blocking = tuple(d for d in resolution.diagnostics if d.code == "conflict")
    if blocking:
        return sidecar, blocking
    named = (raw.get("fingerprint") for raw in items if isinstance(raw, dict))
    lookup = match_claims(resolution.claims, {value for value in named if isinstance(value, str)})
    rejections = resolution.rejections
    # Recording accepts the fingerprint of the claim shown, so a hint must not name a hidden one.
    shown = {
        base.claim.fingerprint: bound.claim.fingerprint for base, bound in zip(claims, resolution.claims, strict=True)
    }
    released: set[str] = set()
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
                base.claim.profile_version in {ROLE_CLAIM_VERSION, NOMINAL_CLAIM_VERSION}
                and claim.kind == "label"
                and claim.value != base.feature
            ):
                raise ValueError("role label must match the confirmed canonical role")
            if base.claim.profile_version == VERB_CLASS_CLAIM_VERSION and claim.value not in VERB_CLASSES:
                raise ValueError(f"verb class must be one of: {', '.join(VERB_CLASSES)}")
            decision = review_claim(claim, status=item.status, reviewer=item.reviewer, reason=item.reason)
            if item.status == "accepted" and item.value is not None:
                released.add(bound.claim.fingerprint)
            key = base.claim.fingerprint
            previous = resolution.counting.get(key)
            content: DecisionItem | StoredDecision | Claim | None = item if item.value is not None else previous
            if content is None and claim != base.claim:
                content = claim  # An authored acceptance that lost to a rejection does not count, but is shown.
            entry = StoredDecision(
                base_fingerprint=base.claim.primary_fingerprint,
                decision=decision,
                value=content.value if content else None,
                evidence=content.evidence if content else None,
                selected_sense=claim.selected_sense,
            )
            if base.claim.is_deck_claim:
                entry = RecordedDecision(**dict(entry), claim=DecidedClaim.of(base.claim))
            repeated = previous is not None and _same_value(claim, bound.claim)
            unchanged = (
                repeated
                and previous is not None
                and replace(previous.decision, claim_fingerprint=decision.claim_fingerprint) == decision
            )
            if (repeated and not unchanged) or proposals.get(key, entry) != entry:
                message = "Conflicting decision for the same claim"
                if claim.fingerprint in rejections and item.status == "accepted":
                    message += f". {_release_hint(claim.fingerprint)}"
                errors.append(Diagnostic("conflict", message, index))
            else:
                proposals[key] = entry
                item_indexes[key] = index
                if not unchanged:
                    written[key] = entry
        except ValueError as error:
            errors.append(Diagnostic("invalid", str(error), index))
    decisions = _replace_entries(sidecar.decisions, resolution.positions, written)
    updated = _with_decisions(sidecar, decisions)
    outcome = resolve_decisions(claims, updated)
    proposed = outcome.claims
    # The new entry of a phrase or form-parsing claim cancels out with a stale one that names the same claim.
    cancelled = {
        decisions[d.item].base_fingerprint for d in outcome.diagnostics if d.code == "conflict" and d.item is not None
    }
    for key in proposals:
        if key in cancelled:
            stale = next(i for i, entry in enumerate(sidecar.decisions) if entry.base_fingerprint == key)
            message = f"Stored decision {stale} is stale but names the same claim, so neither would count"
            errors.append(Diagnostic("conflict", message, item_indexes[key]))
        elif key not in outcome.counting:
            message = f"The same claim is rejected. {_release_hint(shown[key])}"
            errors.append(Diagnostic("conflict", message, item_indexes[key]))
    ended = rejections.keys() - outcome.rejections.keys() - released
    accepting = {e.decision.claim_fingerprint: key for key, e in written.items() if e.decision.status == "accepted"}
    for key in written:
        replaced = (sidecar.decisions[position].decision for position in resolution.positions.get(key, ()))
        for fingerprint in dict.fromkeys(d.claim_fingerprint for d in replaced if d.status == "withheld"):
            if fingerprint not in ended or not _still_listed(fingerprint, key, claims, proposed):
                continue
            culprit = accepting.get(fingerprint, key)
            if fingerprint in accepting:
                hint = _release_hint(shown[culprit])
                message = f"This would lift the rejection of a claim that stays rejected. {hint}"
            else:
                message = _ended_rejection(fingerprint, shown[key], fingerprint in shown.values())
            errors.append(Diagnostic("conflict", message, item_indexes[culprit]))
    accepted: dict[tuple[str, str], set[str]] = {}
    for bound in proposed:
        if assess_claim(bound.claim, bound.decision).status == "accepted":
            accepted.setdefault((bound.claim.candidate_id, bound.claim.kind), set()).add(bound.claim.value)
    for base, bound in zip(claims, proposed, strict=True):
        if len(accepted.get((bound.claim.candidate_id, bound.claim.kind), set())) > 1:
            errors.append(
                Diagnostic("conflict", "Conflicting accepted alternatives", item_indexes.get(base.claim.fingerprint))
            )
    return updated, tuple(errors)


def _same_value(claim: Claim, current: Claim) -> bool:
    """Whether an item repeats the decided value rather than writing a new one."""
    if not claim.is_deck_claim:
        return claim.fingerprint == current.fingerprint
    return (claim.value, claim.evidence, claim.selected_sense) == (
        current.value,
        current.evidence,
        current.selected_sense,
    )
