"""Strict records of delegated agent review; reading one never accepts a card.

Names, sessions, mandates and withdrawals are self-asserted. These types check form
and digests only. `delegated_rules` decides, and `delegation_store` reads and writes.
"""

from __future__ import annotations

import re
from datetime import datetime
from fractions import Fraction
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, field_validator, model_validator

from .acceptance_records import Assertion, Hash, Record, Text, canonical, digest
from .claim_review import Evidence as Evidence

ORIGIN: Literal["agent-delegated"] = "agent-delegated"
ACCEPTED_REASON = "delegated-review/1-accepted"
STATEMENT: Literal[
    "I ask agents to review the cards in this scope. This is my own statement and not proof of identity."
] = "I ask agents to review the cards in this scope. This is my own statement and not proof of identity."


class DelegationError(ValueError):
    """A refusal with its contract code; commands print the code beside the message."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


def instant(value: str) -> tuple[datetime, Fraction]:
    """A point in time that keeps every fractional digit, so comparisons never truncate."""
    match = re.fullmatch(r"([0-9]{4}-[0-9]{2}-[0-9]{2}T([0-9]{2}):[0-9]{2}:[0-9]{2})(?:\.([0-9]+))?Z", value)
    # Python 3.14 reads hour 24 as the next day and 3.13 refuses it, so it is never valid here.
    if match is None or match[2] == "24":
        raise ValueError("timestamp must be a UTC time such as 2026-01-31T09:30:00Z")
    fraction = match[3] or "0"
    return datetime.fromisoformat(match[1]), Fraction(int(fraction), 10 ** len(fraction))


def _moment(value: str) -> str:
    instant(value)
    return value


type Moment = Annotated[str, AfterValidator(_moment)]
type InputKind = Literal["pipeline", "authored"]


class DelegationRecord(Record):
    """Repeated entries stay readable: a rule refuses them, so an objection beside them is still stored."""

    @model_validator(mode="after")
    def unique_arrays(self) -> Self:
        return self


class NamedText(DelegationRecord):
    """One source field, supplied excerpt or reference text."""

    name: Text
    text: Text


class CsvScope(DelegationRecord):
    kind: Literal["csv-scope"]
    source_scope: Text


class PackageFiles(DelegationRecord):
    kind: Literal["files"]
    sha256s: tuple[Hash, ...] = Field(min_length=1)


class SourceStream(DelegationRecord):
    kind: Literal["stream"]
    stream_id: Text


class AuthoredFile(DelegationRecord):
    kind: Literal["authored-file"]
    namespace: Text
    path: Text


class ScopeEntry(DelegationRecord):
    input_kind: InputKind
    source_name: Text
    inventory: Annotated[CsvScope | PackageFiles | SourceStream | AuthoredFile, Field(discriminator="kind")]
    recipes: tuple[Text, ...] = Field(min_length=1)


class Mandate(DelegationRecord):
    format: Literal["latinitas-review-mandate"] = "latinitas-review-mandate"
    version: Literal[1] = 1
    mandate_id: Hash
    project: Text
    commissioned_by: Text
    mandate_reference: Text
    scope: tuple[ScopeEntry, ...] = Field(min_length=1)
    previous_mandate_id: Hash | None
    expires_at: Moment | None
    created_at: Moment
    statement: Literal[
        "I ask agents to review the cards in this scope. This is my own statement and not proof of identity."
    ]

    @model_validator(mode="after")
    def integrity(self) -> Self:
        if self.mandate_id != digest(self.model_dump(exclude={"mandate_id"})):
            raise ValueError("mandate digest mismatch")
        return self

    @classmethod
    def create(cls, **values: object) -> Mandate:
        data = {"format": "latinitas-review-mandate", "version": 1, "statement": STATEMENT, **values}
        return cls.read_json(canonical({**data, "mandate_id": digest(data)}))


class Revocation(DelegationRecord):
    format: Literal["latinitas-mandate-revocation"] = "latinitas-mandate-revocation"
    version: Literal[1] = 1
    revocation_id: Hash
    mandate_id: Hash
    revoked_by: Text
    reason: Text
    revoked_at: Moment

    @model_validator(mode="after")
    def integrity(self) -> Self:
        if self.revocation_id != digest(self.model_dump(exclude={"revocation_id"})):
            raise ValueError("revocation digest mismatch")
        return self

    @classmethod
    def create(cls, **values: object) -> Revocation:
        data = {"format": "latinitas-mandate-revocation", "version": 1, **values}
        return cls.read_json(canonical({**data, "revocation_id": digest(data)}))


class Projection(DelegationRecord):
    """What the reviewers saw of one card, without any value derived from the package digest."""

    format: Literal["latinitas-card-projection"] = "latinitas-card-projection"
    version: Literal[1] = 1
    input_kind: InputKind
    note_id: Text
    card_key: Text
    recipe: Text
    material: Text
    language: Literal["de", "en"]
    source_scope: Text
    source_identity: Text
    source_sha256: Hash
    content_sha256: Hash
    task_sha256: Hash
    note_mapping_sha256: Hash
    prompt: Text
    answer: Text
    assertions: tuple[Assertion, ...] = Field(min_length=1)


class Criterion(DelegationRecord):
    id: Text
    text: Text


class PolicyReference(DelegationRecord):
    name: Text
    sha256: Hash


class CheckingPolicy(DelegationRecord):
    format: Literal["latinitas-checking-policy"] = "latinitas-checking-policy"
    version: Literal[1] = 1
    recipe: Text
    criteria: tuple[Criterion, ...]
    references: tuple[PolicyReference, ...]
    rules_sha256: Hash


class Objection(DelegationRecord):
    session_id: Text
    assertion_id: Text
    text: Text
    judged_in_sha256: Hash


class ReviewPacket(DelegationRecord):
    format: Literal["latinitas-review-packet"] = "latinitas-review-packet"
    version: Literal[1] = 1
    stage: Literal["blind", "escalation"]
    run_id: Hash
    projection: Projection
    source_material: tuple[NamedText, ...]
    policy: CheckingPolicy
    references: tuple[NamedText, ...]
    objections: tuple[Objection, ...]


class Agent(DelegationRecord):
    name: Text
    model: Text
    configuration_sha256: Hash
    session_id: Text


class Judgment(DelegationRecord):
    assertion_id: Text
    verdict: Literal["pass", "object", "uncertain"]
    reason: Text
    evidence: tuple[Evidence, ...]


class Authorship(DelegationRecord):
    agent: Agent
    judgments: tuple[Judgment, ...]
    completed_at: Moment


class Review(DelegationRecord):
    stage: Literal["blind", "escalation"]
    agent: Agent
    input_sha256: Hash
    judgments: tuple[Judgment, ...]
    completed_at: Moment


class Withdrawal(DelegationRecord):
    session_id: Text
    withdrawn_at: Moment
    reason: Text


class ObjectionResolution(DelegationRecord):
    objection_sha256: Hash
    disposition: Literal["refuted", "sustained", "unresolved"]
    evidence: tuple[Evidence, ...]
    confirmed_by_session: Text
    withdrawal: Withdrawal | None
    reason: Text


class Observation(DelegationRecord):
    """A tool result kept beside the judgments; it never counts as support."""

    assertion_id: Text
    tool: Text
    agrees: bool
    text: Text


class SubmissionItem(DelegationRecord):
    projection: Projection
    excerpts: tuple[NamedText, ...]
    author: Authorship
    reviews: tuple[Review, ...]
    resolutions: tuple[ObjectionResolution, ...]
    observations: tuple[Observation, ...]


class DelegatedAcceptance(SubmissionItem):
    """Version 2 of the acceptance record; the v1 reader refuses it and the reverse."""

    format: Literal["latinitas-acceptance"] = "latinitas-acceptance"
    version: Literal[2] = 2
    decision_id: Hash
    origin: Literal["agent-delegated"] = "agent-delegated"
    run_id: Hash
    state: Literal["accepted", "withheld"]
    reason: Text
    policy_sha256: Hash
    mandate_id: Hash
    reauthorized_from: Hash | None
    produced_by: Text
    created_at: Moment

    @field_validator("version", mode="before")
    @classmethod
    def integer_version(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("unsupported_version: version must be integer 2")
        return value

    @model_validator(mode="after")
    def integrity(self) -> Self:
        if self.decision_id != digest(self.model_dump(exclude={"decision_id"})):
            raise ValueError("decision digest mismatch")
        return self

    @classmethod
    def create(cls, **values: object) -> DelegatedAcceptance:
        data = {"format": "latinitas-acceptance", "version": 2, "origin": ORIGIN, **values}
        return cls.read_json(canonical({**data, "decision_id": digest(data)}))
