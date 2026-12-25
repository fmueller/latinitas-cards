"""The rules that decide delegated acceptance, for pipeline and authored cards.

Every checking policy contains the digest of this file, so any edit here, even to a
comment, makes all earlier delegated decisions `policy_changed`. Keep out everything
that does not decide acceptance: storage, commands, reports, export and wording.

Import only the standard library and record types. Callers read the files, resolve
the paths and pass today's facts in; nothing here is taken from a submission.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from .acceptance_records import Acceptance, decode_json, digest
from .delegation_records import (
    AuthoredFile,
    Authorship,
    CheckingPolicy,
    CsvScope,
    DelegatedAcceptance,
    DelegationError,
    Evidence,
    Judgment,
    Mandate,
    NamedText,
    Objection,
    ObjectionResolution,
    PackageFiles,
    Projection,
    Review,
    ReviewPacket,
    Revocation,
    ScopeEntry,
    SourceStream,
    instant,
)

RESERVED_TAGS = ("latinitas::acceptance::", "latinitas::basis::")


@dataclass(frozen=True)
class SourceFacts:
    """What the current input files say about themselves, never what a submission claims."""

    run_id: str
    source_type: Literal["csv", "package", "authored"]
    file_sha256: str
    # The scope in the identity file directly next to a CSV, and whether the phrase input uses that file.
    adjacent_scope: str | None = None
    uses_adjacent_identity_file: bool = True
    # The confirmed source stream; None until a caller can supply it, which refuses every stream mandate.
    stream_id: str | None = None
    namespace: str | None = None
    # Every inventory path of the delegation directory that resolves to this authored file.
    paths: tuple[str, ...] = ()
    item_tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class AnalysisState:
    source_sha256: str
    content_sha256: str
    task_sha256: str
    language: str
    assertions_sha256: str
    configuration: Mapping[str, object]


@dataclass(frozen=True)
class AnalysisFacts:
    """Present only if a human review of the card would need a current analysis today."""

    stored: AnalysisState | None
    current: AnalysisState | None
    intact_complete_and_permitted: bool


@dataclass(frozen=True)
class Card:
    """One current card. `project` builds its projection for the excerpts of one record."""

    source: SourceFacts
    project: Callable[[tuple[NamedText, ...]], Projection]
    policy: CheckingPolicy
    references: tuple[NamedText, ...]
    # Source fields of a pipeline card; an authored card is supported by the excerpts of each record.
    fields: tuple[NamedText, ...] = ()
    analysis: AnalysisFacts | None = None

    def material(self, excerpts: tuple[NamedText, ...]) -> tuple[NamedText, ...]:
        return excerpts if self.source.source_type == "authored" else self.fields


@dataclass(frozen=True)
class Stored:
    """Everything stored for one note and card key, whatever its wording was."""

    records: tuple[DelegatedAcceptance, ...] = ()
    humans: tuple[Acceptance, ...] = ()
    # A delegated or human decision file that cannot be read might be an objection or a refusal.
    damaged: bool = False


@dataclass(frozen=True)
class Authority:
    mandates: Mapping[str, Mandate]
    revocations: tuple[Revocation, ...]
    damaged: bool
    now: str


@dataclass(frozen=True)
class Verdict:
    """`reason` is only the first code; the refusal and the objections are reported whichever it is."""

    decision: DelegatedAcceptance | None
    reason: str
    human_refusal: Acceptance | None
    objections: tuple[Objection, ...]
    earlier_objections: tuple[Objection, ...]


def review_packet(
    stage: Literal["blind", "escalation"],
    run_id: str,
    projection: Projection,
    material: tuple[NamedText, ...],
    policy: CheckingPolicy,
    references: tuple[NamedText, ...],
    objections: Sequence[Objection] = (),
) -> ReviewPacket:
    """The exact review input. Its digest must be the reviewer's `input_sha256`."""
    names = Counter(item.name for item in (*material, *references))
    if not material or max(names.values()) > 1:
        raise DelegationError("material_invalid", "material and references need at least one text and unique names")
    return ReviewPacket(
        stage=stage,
        run_id=run_id,
        projection=projection,
        source_material=material,
        policy=policy,
        references=references,
        # Sorted by digest, so the packet does not depend on the order in which records were stored.
        objections=tuple(sorted(objections, key=digest)) if stage == "escalation" else (),
    )


def blocks(record: DelegatedAcceptance) -> tuple[tuple[str, Authorship | Review], ...]:
    return (("author", record.author), *((review.stage, review) for review in record.reviews))


def objections_in(block: Authorship | Review) -> tuple[Objection, ...]:
    judged_in = digest(block)
    return tuple(
        Objection(
            session_id=block.agent.session_id, assertion_id=j.assertion_id, text=j.reason, judged_in_sha256=judged_in
        )
        for j in block.judgments
        if j.verdict != "pass"
    )


def open_objections(
    records: Sequence[DelegatedAcceptance], prompt: str, answer: str
) -> dict[str, tuple[Objection, Authorship | Review]]:
    """Every objection to this wording by digest, regardless of state, mandate, policy or run."""
    return {
        digest(objection): (objection, block)
        for record in records
        if (record.projection.prompt, record.projection.answer) == (prompt, answer)
        for _, block in blocks(record)
        for objection in objections_in(block)
    }


def mandate_family(mandate_id: str, mandates: Mapping[str, Mandate]) -> frozenset[str]:
    """Every mandate ID connected through extensions, including IDs whose record is missing."""
    family = {mandate_id}
    while True:
        linked = {
            identity
            for m in mandates.values()
            if m.previous_mandate_id is not None and family & {m.mandate_id, m.previous_mandate_id}
            for identity in (m.mandate_id, m.previous_mandate_id)
        }
        if linked <= family:
            return frozenset(family)
        family |= linked


def is_revoked(mandate_id: str, authority: Authority) -> bool:
    family = mandate_family(mandate_id, authority.mandates)
    return any(r.mandate_id in family for r in authority.revocations)


def mandate_code(mandate_id: str, authority: Authority) -> tuple[str | None, Mandate | None]:
    """The first problem of the whole chain, and its newest mandate if the chain is intact."""
    family = mandate_family(mandate_id, authority.mandates)
    if not family <= set(authority.mandates):
        return "mandate_missing", None
    chain = [authority.mandates[identity] for identity in family]
    extended = Counter(m.previous_mandate_id for m in chain if m.previous_mandate_id is not None)
    if any(count > 1 for count in extended.values()):
        return "mandate_conflict", None
    newest = next(m for m in chain if m.mandate_id not in extended)
    if len({(m.project, m.commissioned_by) for m in chain}) > 1:
        return "mandate_extension_invalid", newest
    if is_revoked(mandate_id, authority):
        return "mandate_revoked", newest
    if newest.expires_at is not None and instant(newest.expires_at) <= instant(authority.now):
        return "mandate_expired", newest
    return None, newest


def covers(entry: ScopeEntry, source: SourceFacts, projection: Projection) -> bool:
    if entry.input_kind != projection.input_kind or projection.recipe not in entry.recipes:
        return False
    if source.source_type == "csv" and not source.uses_adjacent_identity_file:
        return False
    match entry.inventory:
        case CsvScope(source_scope=scope):
            return source.source_type == "csv" and source.adjacent_scope == scope
        case PackageFiles(sha256s=listed):
            return source.source_type == "package" and source.file_sha256 in listed
        case SourceStream(stream_id=stream):
            return source.source_type != "authored" and source.stream_id == stream
        case AuthoredFile(namespace=namespace, path=path):
            return source.source_type == "authored" and source.namespace == namespace and path in source.paths


def human_refusal(humans: Sequence[Acceptance], prompt: str, answer: str) -> Acceptance | None:
    """The newest human decision on this wording if it is a refusal, also one from an older package."""

    def wording(decision: Acceptance) -> tuple[object, object] | None:
        for assertion in decision.assertions:
            if assertion.id == "rendered":
                try:
                    value = decode_json(assertion.value)
                except ValueError:
                    return None
                return (value.get("prompt"), value.get("answer")) if isinstance(value, dict) else None
        return None

    relevant = [
        decision
        for decision in humans
        if decision.origin == "human"
        # Without a readable wording a refusal still counts for the card, and an acceptance lifts nothing.
        and (wording(decision) == (prompt, answer) or (decision.state != "accepted" and wording(decision) is None))
    ]
    newest = max(relevant, key=lambda d: (instant(d.created_at), d.state != "accepted"), default=None)
    return newest if newest is not None and newest.state != "accepted" else None


def analysis_current(facts: AnalysisFacts | None) -> bool:
    def comparable(state: AnalysisState) -> tuple[object, ...]:
        # The checker digest covers the whole package, so any upgrade changes it.
        configuration = {k: v for k, v in state.configuration.items() if k != "checker_sha256"}
        return (
            state.source_sha256,
            state.content_sha256,
            state.task_sha256,
            state.language,
            state.assertions_sha256,
            configuration,
        )

    return facts is None or (
        facts.intact_complete_and_permitted
        and facts.stored is not None
        and facts.current is not None
        and comparable(facts.stored) == comparable(facts.current)
    )


def card_code(card: Card, stored: Stored, authority: Authority) -> str | None:
    """The first reason that withholds the whole card, before any single record is read."""
    current = card.project(())
    if stored.damaged:
        return "digest_mismatch"
    if authority.damaged:
        return "delegation_store_damaged"
    if any(tag.casefold().startswith(RESERVED_TAGS) for tag in card.source.item_tags):
        return "reserved_tag"
    if current.material == "curated/1":
        return "human_approval_required"
    if not analysis_current(card.analysis):
        return "required_cltk_analysis"
    if human_refusal(stored.humans, current.prompt, current.answer) is not None:
        return "human_refused"
    return None


def _occurs(quote: Evidence, texts: Mapping[str, str]) -> bool:
    return quote.source in texts and quote.text in texts[quote.source]


def _judgment_code(
    judgments: tuple[Judgment, ...], assertion_ids: Sequence[str], texts: Mapping[str, str]
) -> str | None:
    if sorted(j.assertion_id for j in judgments) != sorted(assertion_ids):
        return "incomplete_coverage"
    for judgment in judgments:
        if judgment.verdict == "pass" and not (judgment.evidence and all(_occurs(e, texts) for e in judgment.evidence)):
            return "evidence_not_in_source"
    return None


def same_session(record: DelegatedAcceptance, stored: Sequence[DelegatedAcceptance]) -> bool:
    """Whether a session acts in two roles, here or in a record stored before each block first was."""
    everything = (record, *stored)
    roles: dict[str, str] = {}
    for role, block in blocks(record):
        if roles.setdefault(block.agent.session_id, role) != role:
            return True
        identity = digest(block)
        # A copied block is judged as of its first record, so a later bad record cannot lock the card.
        # Records with one time were copied by hand, and each counts as stored before the other.
        first = min(instant(r.created_at) for r in everything if any(digest(b) == identity for _, b in blocks(r)))
        if any(
            other != role and earlier.agent.session_id == block.agent.session_id
            for r in everything
            if instant(r.created_at) <= first
            for other, earlier in blocks(r)
        ):
            return True
    return False


def _closed(
    objection: Objection,
    held_in: Authorship | Review,
    resolution: ObjectionResolution,
    confirming_session: str,
    texts: Mapping[str, str],
) -> bool:
    withdrawal = resolution.withdrawal
    return (
        resolution.disposition == "refuted"
        and any(_occurs(e, texts) for e in resolution.evidence)
        and resolution.confirmed_by_session == confirming_session != objection.session_id
        and withdrawal is not None
        and withdrawal.session_id == objection.session_id
        and instant(withdrawal.withdrawn_at) >= instant(held_in.completed_at)
    )


def record_code(record: DelegatedAcceptance, card: Card, stored: Stored, authority: Authority) -> str | None:
    """The first rule this record breaks today, or None. `card_code` must hold as well."""
    current = card.project(record.excerpts)
    if record.projection != current:
        return "projection_changed"
    if record.run_id != card.source.run_id:
        return "run_mismatch"

    supplied = tuple((r.name, hashlib.sha256(r.text.encode("utf-8")).hexdigest()) for r in card.references)
    if (
        not card.policy.criteria
        or record.policy_sha256 != digest(card.policy)
        or supplied != tuple((r.name, r.sha256) for r in card.policy.references)
    ):
        return "policy_changed"
    if any(not a.evidence for a in current.assertions):
        return "evidence_not_in_source"

    code, newest = mandate_code(record.mandate_id, authority)
    if code is not None or newest is None:
        return code
    if not any(covers(entry, card.source, current) for entry in newest.scope):
        return "mandate_scope"

    blind = [r for r in record.reviews if r.stage == "blind"]
    escalations = [r for r in record.reviews if r.stage == "escalation"]
    if len(blind) != 1 or len(escalations) > 1:
        return "independent_review_missing"
    if same_session(record, stored.records):
        return "same_session"
    material = card.material(record.excerpts)

    def input_matches(review: Review, objections: Sequence[Objection] = ()) -> bool:
        try:
            packet = review_packet(
                review.stage, card.source.run_id, current, material, card.policy, card.references, objections
            )
        except DelegationError:
            return False
        return digest(packet) == review.input_sha256

    if not input_matches(blind[0]):
        return "review_input_mismatch"

    texts = {item.name: item.text for item in (*material, *card.references)}
    assertion_ids = [a.id for a in current.assertions]
    for judgments in (record.author.judgments, *(r.judgments for r in record.reviews)):
        code = _judgment_code(judgments, assertion_ids, texts)
        if code is not None:
            return code
    if any(j.verdict != "pass" for j in record.author.judgments):
        return "author_not_confident"

    objections = open_objections((record, *stored.records), current.prompt, current.answer)
    if record.resolutions and not objections:
        return "objection_unresolved"
    if objections and not escalations:
        return "escalation_missing"
    if objections:
        resolutions = {r.objection_sha256: r for r in record.resolutions}
        if (
            len(resolutions) != len(record.resolutions)
            or set(resolutions) != set(objections)
            or not all(
                _closed(objection, held_in, resolutions[key], escalations[0].agent.session_id, texts)
                for key, (objection, held_in) in objections.items()
            )
        ):
            return "objection_unresolved"
    if escalations and not (objections and input_matches(escalations[0], [o for o, _ in objections.values()])):
        return "review_input_mismatch"
    return None if record.state == "accepted" else "recorded_withheld"


def assess(card: Card, stored: Stored, authority: Authority, *, exported: str | None = None) -> Verdict:
    """Decide the card today from everything stored for it.

    `exported` is the decision that the newest receipt names. It keeps supplying the
    decision ID while it qualifies; otherwise the oldest qualifying record does.
    """
    current = card.project(())
    ordered = sorted(stored.records, key=lambda r: (instant(r.created_at), r.decision_id))
    reason = card_code(card, stored, authority)
    decision = None
    if reason is None:
        codes = {r.decision_id: record_code(r, card, stored, authority) for r in ordered}
        qualifying = [r for r in ordered if codes[r.decision_id] is None]
        if qualifying:
            decision = next((r for r in qualifying if r.decision_id == exported), qualifying[0])
            reason = "accepted"
        else:
            # Files copied by hand can share a time; then a record of the current wording speaks for the card.
            newest = max(
                ordered,
                key=lambda r: (instant(r.created_at), r.projection == card.project(r.excerpts), r.decision_id),
                default=None,
            )
            reason = codes[newest.decision_id] if newest is not None else None
    standing = open_objections(ordered, current.prompt, current.answer)
    every = {digest(o): o for r in ordered for _, block in blocks(r) for o in objections_in(block)}
    return Verdict(
        decision=decision,
        reason=reason or "independent_review_missing",
        human_refusal=human_refusal(stored.humans, current.prompt, current.answer),
        objections=tuple(standing[key][0] for key in sorted(standing)),
        earlier_objections=tuple(every[key] for key in sorted(set(every) - set(standing))),
    )
