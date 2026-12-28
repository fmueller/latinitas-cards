"""Existing recipe adapters for the shared per-claim review contract."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from .cited_morphology import ANALYZER, CitedMorphology, Reason, basic_spelling, cited_morphology, reference_damaged
from .claim_review import (
    NOMINAL_CLAIM_VERSION,
    ROLE_CLAIM_VERSION,
    VERB_CLASS_CLAIM_VERSION,
    Claim,
    ClaimAssessment,
    ClaimKind,
    Evidence,
    ReviewStatus,
    at_row,
    claims_before_separation,
    earlier_layouts,
    is_current,
)
from .claim_sidecar import (
    BoundClaim,
    DeckSidecar,
    Diagnostic,
    RecordedDecision,
    RematchedDecision,
    StoredDecision,
    assessments,
    claims_named_by,
    load_decisions,
    load_sidecar,
    match_claims,
    match_entries,
    note_of,
    resolve_decisions,
    sidecar_path,
)
from .form_parsing import ParsingCase, ParsingInput, ParsingProposal
from .generation import SINGLE_LEXEME_OBJECT_KEY
from .identity import derive_latinitas_id
from .nominal_cards import NOMINAL_OBJECT_KEY
from .nominal_forms import NominalClass, RefusedEntry, read_nominal_entry
from .preview_export import PrincipalPartExportResult, prepare_principal_part_export
from .principal_parts import PrincipalPartParseFailure, parse_principal_parts
from .principal_relationships import VERB_CLASS_FEATURE, class_claim_text
from .profile import DeckProfile
from .source_extraction import SourceExtraction
from .sources import CanonicalSourceRecord, read_source_records

_EARLIER_DECISION = Reason(
    "earlier_decision",
    "A stored decision that no longer counts seems to be about this verb. Archive it to get the suggestion, or "
    "record your own value.",
)
_EARLIER_REJECTION = Reason(
    "earlier_decision",
    "You rejected a split or an explanation of this verb before its text, a setting or a reference changed. "
    "Decide on the open claim, or archive the rejection with --entry to get the suggestion.",
)
# Notes that the program cannot read, so their decisions match no claim although the note is still there.
_UNREADABLE = ("invalid_source_tags", "source_identity_unresolved", "duplicate_source_identity")


@dataclass(frozen=True)
class _Offer:
    """A cited suggestion that can stand in place of an empty claim."""

    bound: BoundClaim
    # Only a decision on it brings it back; see ``CitedMorphology.kept``.
    kept: bool
    names: frozenset[str]


@dataclass(frozen=True)
class _Choice:
    claims: tuple[BoundClaim, ...]
    # The notes whose suggestions are held back by an entry that does not count.
    held_back: Mapping[str, Reason] = field(default_factory=dict)
    # Whether only the text of an entry says that it is about one of these notes.
    guessed: bool = False
    # The positions of ``ReviewState.contested``.
    contested: tuple[int, ...] = ()
    # Rejected claims on an earlier reading of a form whose suggestion has been decided since.
    superseded: tuple[BoundClaim, ...] = ()
    # See ``ReviewState.cancelled``.
    cancelled: tuple[BoundClaim, ...] = ()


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
    # Why a note of the source makes no claims, by its identity.
    absent: Mapping[str, str] = field(default_factory=dict)
    # Why a verb gets no cited suggestion, or only some, by note identity.
    unsuggested: Mapping[str, Reason] = field(default_factory=dict)
    # Claims for which an acceptance would not count, because the file also decides the empty claim or the
    # suggestion that this one stands for.
    contested: tuple[BoundClaim, ...] = ()
    # Claims whose stored entries cancel each other, so that another decision counts instead: an accepted
    # suggestion, or a rejection from before a parsing setting changed the form.
    cancelled: tuple[BoundClaim, ...] = ()
    # Set if a damaged reference may hide suggestions of this deck, so that decisions on them look stale.
    unavailable: str | None = None
    # Whether a suggestion is held back only because the text of a stale entry seems to be about its verb.
    guessed: bool = False
    # The positions of stale entries about notes that only the tag filter or the word class leaves out, which
    # ``archive-stale`` does not list; None if nobody has looked for them.
    hidden: frozenset[int] | None = None

    @property
    def rejected_before_separation(self) -> int:
        return sum(claim.rejected_before_separation for claim in self.claims)

    def stale_report(self) -> dict[str, object]:
        """The stale entries, which block nothing, and how many of them are rejections; empty without any."""
        report: dict[str, object] = {}
        if self.stale_rejections:
            report["stale_rejections"] = self.stale_rejections
        entries = [asdict(d) for d in self.diagnostics if d.code == "stale"]
        if entries:
            report["stale_entries"] = entries
        return report


def review_state(
    bases: tuple[BoundClaim, ...],
    decisions: Path,
    refused: tuple[BoundClaim, ...] = (),
    absent: Mapping[str, str] | None = None,
) -> ReviewState:
    resolution = resolve_decisions(bases, load_decisions(decisions, bases), refused, absent)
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
        absent or {},
    )


def parsing_review(source: Path) -> tuple[ParsingInput, ReviewState]:
    data = ParsingInput.model_validate_json(source.read_text(encoding="utf-8"))
    data = data.model_copy(update={"cases": tuple(_open_features(case) for case in data.cases)})
    bases = tuple(
        BoundClaim(case.latinitas_id, p.feature, p.to_claim(case, data.profile), p.decision)
        for case in data.cases
        for p in case.proposals
    )
    state = review_state(bases, sidecar_path(source))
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


def principal_review(result: PrincipalPartExportResult, *, shown: Collection[str] = ()) -> ReviewState:
    """The claims of a deck with its stored decisions, and a cited suggestion where nobody has decided yet.

    ``shown`` holds the fingerprints of a sheet: a claim that it shows without a suggestion stays without one.
    """
    state = _review(result, shown=shown)
    # Only an entry that ``archive-stale`` would list holds a suggestion back. It takes long to find out, as it does
    # whether a note that a setting leaves out needs a damaged reference.
    if state.guessed or (state.unavailable is None and reference_damaged()):
        state = with_hidden_entries(result, state)
        if state.guessed and state.hidden:
            return replace(_review(result, shown=shown, hidden=state.hidden), hidden=state.hidden)
    return state


def _review(
    result: PrincipalPartExportResult,
    *,
    shown: Collection[str] = (),
    settings: Mapping[str, object] | None = None,
    hidden: Collection[int] = (),
) -> ReviewState:
    """One reading of the deck. An entry at a position in ``hidden`` holds no suggestion back.

    ``settings`` replaces profile settings in the claims only, not in how the notes are read.
    """
    profile = result.profile
    records = {r.provenance.location: r for r in read_source_records(result.source_path)}
    bases: list[BoundClaim] = []
    offers: dict[int, _Offer] = {}
    unsuggested: dict[str, Reason] = {}
    unavailable: str | None = None
    for note in result.generation.notes:
        claims, offered = _read_note(note.latinitas_id, records[note.provenance.location], profile)
        for position, bound in enumerate(claims, start=len(bases)):
            if (offer := _offer(bound, offered)) is not None:
                offers[position] = offer
        bases += claims
        unavailable = unavailable or offered.unavailable
        if offered.reason is not None:
            unsuggested[note.latinitas_id] = offered.reason
    for nominal in result.generation.nominal_notes:
        record = records[nominal.provenance.location]
        bases += _nominal_claims(nominal.latinitas_id, nominal.content.word_class, record, profile)
    # Verb notes that the current settings refuse. Nouns and adjectives are left out: a parsing setting
    # hardly ever refuses one that is read without it (``mit, mitis f.`` with usage notes is such a case).
    # Decisions on notes that the tag filter or the routing leaves out stay stale.
    classes = result.generation.classes
    generated = {note.provenance.location for note in result.generation.all_notes}
    refused: dict[tuple[object, ...], BoundClaim] = {}
    for skip in result.generation.skips:
        if skip.source_identity is None or skip.source_location is None or skip.source_location in generated:
            continue
        if skip.evidence is None and skip.code != "multi_object_source":
            continue
        if classes and classes[skip.source_location].word_class != "verb":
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
            claims, offered = _read_note(identity, record, profile.model_copy(update={"principal_parts": layout}))
            unavailable = unavailable or offered.unavailable
            offers_then = (_offer(bound, offered) for bound in claims)
            for bound in (*claims, *(offer.bound for offer in offers_then if offer is not None)):
                claim = bound.claim
                # Claims on the same form have the same fingerprints under every layout, unless only one of
                # them leaves the role unresolved, as for ``ab|x`` without compound pipes.
                same = (claim.candidate_text, claim.alternatives, claim.supported, bound.authorable)
                form = (claim.candidate_id, claim.kind, *same)
                refused.setdefault(form, bound)
    if settings is not None:
        bases = [_with_settings(bound, settings) for bound in bases]
        refused = {key: _with_settings(bound, settings) for key, bound in refused.items()}
    choice = _choose(bases, offers, load_decisions(result.decisions_path, bases), shown, hidden)
    state = review_state(
        choice.claims, result.decisions_path, (*refused.values(), *choice.superseded), _absent_notes(result)
    )
    return replace(
        _with_unavailable(state, unavailable),
        cancelled=choice.cancelled,
        unsuggested={**unsuggested, **choice.held_back},
        guessed=choice.guessed,
        contested=tuple(state.claims[position] for position in choice.contested),
    )


def _absent_notes(result: PrincipalPartExportResult) -> dict[str, str]:
    """Why a note of the source makes no claims, by the identity that a decision on it records."""
    generated = {note.provenance.source_identity for note in result.generation.all_notes}
    return {
        derive_latinitas_id(skip.source_identity, key, source_scope=result.source_scope): (
            f"That note is skipped now ({skip.code}, {skip.source_location}): {skip.message.rstrip('.')}"
        )
        for skip in reversed(result.generation.skips)  # The first reason for a note is the one to give.
        if skip.source_identity is not None and skip.source_identity not in generated
        for key in (SINGLE_LEXEME_OBJECT_KEY, NOMINAL_OBJECT_KEY)
    }


def refuse_contested(state: ReviewState, items: Sequence[object]) -> tuple[Diagnostic, ...]:
    """The acceptances among ``items`` that would be stored without counting, as problems."""
    accepting = {
        fingerprint: index
        for index, item in enumerate(items)
        if isinstance(item, dict)
        and item.get("status") == "accepted"
        and isinstance(fingerprint := item.get("fingerprint"), str)
    }
    message = (
        "The file holds another decision on this statement, which would count instead. Find it with claims "
        "archive-stale, archive it with --entry, and decide again"
    )
    found = match_claims(state.contested, accepting)
    return tuple(Diagnostic("conflict", message, accepting[fingerprint]) for fingerprint in found)


def _with_settings(bound: BoundClaim, settings: Mapping[str, object]) -> BoundClaim:
    return replace(bound, claim=replace(bound.claim, profile=bound.claim.profile.model_copy(update=settings)))


def _offer(bound: BoundClaim, offered: CitedMorphology) -> _Offer | None:
    """The claim with the cited value in place of the empty one, if there is a suggestion for it."""
    key = (bound.feature, bound.claim.kind)
    suggestion = offered.suggestions.get(key) or offered.kept.get(key)
    if suggestion is None:
        return None
    evidence = (*bound.claim.evidence, *suggestion.evidence)
    claim = replace(bound.claim, value=suggestion.value, analyzer=ANALYZER, evidence=evidence, supported=True)
    return _Offer(replace(bound, claim=claim), key not in offered.suggestions, offered.names)


def _choose(
    bases: Sequence[BoundClaim],
    offers: Mapping[int, _Offer],
    sidecar: DeckSidecar,
    shown: Collection[str],
    hidden: Collection[int],
) -> _Choice:
    """Put each suggestion in place of its empty claim, unless the learner has decided on that claim already.

    The two have different fingerprints, so an entry of the decision file belongs to one of them. If both are
    decided, a rejection counts; otherwise the decision on the empty claim does.
    """
    entries = sidecar.decisions
    chosen = list(bases)
    if not offers or (not entries and not shown):
        for position, offer in offers.items():
            if not offer.kept:
                chosen[position] = offer.bound
        return _Choice(tuple(chosen))
    # Every claim that an entry can name, with the suggestions after the claims that they would replace.
    suggestions = [offer.bound for offer in offers.values()]
    claims = (*bases, *suggestions)
    wanted = {*(entry.base_fingerprint for entry in entries), *shown}
    rows: dict[tuple[str, ClaimKind], set[int | None]] = {}
    for entry in entries:
        if isinstance(entry, RecordedDecision):
            about = (f"{entry.claim.note}:{entry.claim.role}", entry.claim.kind)
            rows.setdefault(about, {None}).add(entry.claim.row)
    found: dict[str, int] = {}
    # v0.5.0 made no suggestions, so only these two of ``claim_fingerprints`` can name one.
    for position, bound in enumerate(suggestions, start=len(bases)):
        for row in rows.get((bound.claim.candidate_id, bound.claim.kind), (None,)):
            claim = at_row(bound.claim, row)
            found |= dict.fromkeys({claim.primary_fingerprint, claim.fingerprint} & wanted, position)
    # Looking for a fingerprint that no claim has takes long, so those of the suggestions are left out.
    unfound = [entry for entry in entries if entry.base_fingerprint not in found]
    found |= {fingerprint: match.position for fingerprint, match in match_entries(bases, unfound).items()}
    others = set(shown) - found.keys()
    found |= {fingerprint: position for fingerprint, (position, _) in match_claims(bases, others).items()}
    named = {found[entry.base_fingerprint] for entry in entries if entry.base_fingerprint in found}
    displayed = {found[fingerprint] for fingerprint in shown if fingerprint in found}
    relevant = named.intersection((*offers, *range(len(bases), len(claims))))
    possible = tuple(e for e in entries if e.base_fingerprint not in found or found[e.base_fingerprint] in relevant)
    try:
        decided = _statuses(claims, relevant, sidecar.model_copy(update={"decisions": possible}))
    except ValueError:  # The message names the position of the damaged entry, which must be the one in the file.
        decided = _statuses(claims, relevant, sidecar)
    unmatched = tuple(
        entry for i, entry in enumerate(entries) if entry.base_fingerprint not in found and i not in hidden
    )
    earlier = _decided_before_separation(bases, offers, unmatched)
    longest = max((len(name) for offer in offers.values() for name in offer.names), default=0)
    notes = {note_of(bound) for bound in bases}
    rejected: set[tuple[str, ClaimKind]] = set()
    own_texts: set[tuple[str, ClaimKind]] = set()
    unknown: list[StoredDecision] = []
    for entry in unmatched:
        if not isinstance(entry, RecordedDecision) or entry.claim.note not in notes:
            unknown.append(entry)
            continue
        about = (f"{entry.claim.note}:{entry.claim.role}", entry.claim.kind)
        if entry.decision.status == "withheld":
            rejected.add(about)
        elif entry.value is not None:
            own_texts.add(about)
    texts = {
        spelling
        for entry in unknown
        if entry.value is not None and entry.selected_sense is None
        for spelling in _spellings(entry.value, longest)
    }
    held_back: dict[str, Reason] = {}
    guessed = False
    contested: list[int] = []
    superseded: list[BoundClaim] = []
    cancelled: list[BoundClaim] = []
    for offer_position, (position, offer) in enumerate(offers.items(), start=len(bases)):
        empty, suggested = decided.get(position), decided.get(offer_position)
        about = (offer.bound.claim.candidate_id, offer.bound.claim.kind)
        if suggested == "withheld" and empty is not None:
            contested.append(position)
        if suggested == "accepted" and empty is None and position in named:
            cancelled.append(bases[position])
        if suggested is None and offer_position in named and earlier.get(position) == "withheld":
            cancelled.append(offer.bound)
        if suggested is not None:
            if empty is None or (suggested == "withheld" and empty != "withheld"):
                chosen[position] = offer.bound
                if earlier.get(position) == "withheld":
                    superseded += _before_separation(bases[position])
        elif offer.kept and offer_position not in displayed:
            continue
        elif position in named:
            if empty is None:
                held_back.setdefault(offer.bound.identity, _EARLIER_DECISION)
        elif earlier.get(position) == "withheld" or (position in displayed and offer_position not in named):
            continue
        elif about in rejected:
            held_back[offer.bound.identity] = _EARLIER_REJECTION
        elif offer_position not in named and (position in earlier or about in own_texts):
            held_back.setdefault(offer.bound.identity, _EARLIER_DECISION)
        elif offer_position not in named and not texts.isdisjoint(offer.names):
            held_back.setdefault(offer.bound.identity, _EARLIER_DECISION)
            guessed = True
        else:
            chosen[position] = offer.bound
    return _Choice(
        tuple(chosen),
        held_back=held_back,
        guessed=guessed,
        contested=tuple(contested),
        superseded=tuple(superseded),
        cancelled=tuple(cancelled),
    )


def _statuses(
    claims: Sequence[BoundClaim], positions: Collection[int], sidecar: DeckSidecar
) -> dict[int, ReviewStatus]:
    """The stored decision that counts for each of the claims at ``positions``, if one does."""
    if not positions:
        return {}
    resolved = resolve_decisions([claims[position] for position in positions], sidecar).claims
    return {
        position: bound.decision.status
        for position, bound in zip(positions, resolved, strict=True)
        if bound.decision is not None
    }


def _decided_before_separation(
    bases: Sequence[BoundClaim], positions: Collection[int], unmatched: Sequence[StoredDecision]
) -> dict[int, ReviewStatus]:
    """The claims that were decided for the form that an earlier parsing setting gave them; a rejection wins."""
    if not unmatched:
        return {}
    named = {note_of(bound) for bound in claims_named_by([bases[position] for position in positions], unmatched)}
    earlier = [
        (position, bound)
        for position in positions
        if note_of(bases[position]) in named
        for bound in _before_separation(bases[position])
    ]
    found = match_entries([bound for _, bound in earlier], unmatched)
    decided: dict[int, ReviewStatus] = {}
    for entry in unmatched:
        if (match := found.get(entry.base_fingerprint)) is not None:
            position = earlier[match.position][0]
            if decided.get(position) != "withheld":
                decided[position] = entry.decision.status
    return decided


def _before_separation(bound: BoundClaim) -> Iterator[BoundClaim]:
    """The claims on the same role with the form that an earlier parsing setting gave it."""
    for claim in claims_before_separation(bound.claim):
        if claim.candidate_id == bound.claim.candidate_id:
            yield replace(bound, claim=claim)


def _spellings(text: str, longest: int) -> set[str]:
    """Every run of neighbouring words, joined in basic spelling: a split divides a form into several words.

    If an entry of v0.5.0 is stale, or the note of an entry is gone, only its text can tell which verb it names.
    """
    letters = "".join(char for char in unicodedata.normalize("NFD", text) if unicodedata.category(char) != "Mn")
    words = [word for word in map(basic_spelling, re.split(r"[\W\d_]+", letters)) if word]
    found: set[str] = set()
    for start in range(len(words)):
        joined = ""
        for word in words[start:]:
            joined += word
            if len(joined) > longest:
                break
            found.add(joined)
    return found


def nominal_readings(result: PrincipalPartExportResult) -> ReviewState:
    """The claims of every note of ``result`` read as a noun and as an adjective, whatever its class says.

    ``claims`` and ``diagnostics`` stay empty: this shows which decisions a missing class or a setting hides.
    """
    layout = result.profile.principal_parts
    profiles = [result.profile.model_copy(update={"principal_parts": each}) for each in earlier_layouts(layout)]
    identities: dict[str | None, str | None] = {
        note.provenance.location: note.provenance.source_identity for note in result.generation.all_notes
    }
    # Notes of another type do not have the fields of the profile.
    skips = (skip for skip in result.generation.skips if skip.code != "note_type_mismatch")
    identities |= {skip.source_location: skip.source_identity for skip in skips}
    bases: list[BoundClaim] = []
    refused: list[BoundClaim] = []
    for record in read_source_records(result.source_path):
        source_identity = identities.get(record.provenance.location)
        if source_identity is None:
            continue
        identity = derive_latinitas_id(source_identity, NOMINAL_OBJECT_KEY, source_scope=result.source_scope)
        classes: tuple[NominalClass, ...] = ("noun", "adjective")
        for word_class in classes:
            for found, profile in ((bases, result.profile), *((refused, earlier) for earlier in profiles)):
                with suppress(RefusedEntry):
                    found += _nominal_claims(identity, word_class, record, profile)
    return ReviewState(tuple(bases), (), (), refused=tuple(refused))


def readings(result: PrincipalPartExportResult) -> tuple[ReviewState, ...]:
    """The claims of the deck, then those of every note read as a verb, and as a noun and an adjective.

    The last two ignore the source-tag filter and the word classes. An entry that is current in one of the
    readings can count again. Refuses while a note cannot be read.
    """
    current = _review(result)
    return (current, *_wider_readings(result, current))


def _wider_readings(result: PrincipalPartExportResult, current: ReviewState) -> tuple[ReviewState, ReviewState]:
    if result.manifest_reviews:
        raise ValueError("Some rows wait for an identity decision, so their decisions only look stale; decide first")
    profile = result.profile
    settings = {"include_source_tag": profile.include_source_tag, "nominal": profile.nominal}
    # Without these settings every note is already read as a verb, and reading a large deck again takes long.
    limited = any(value is not None for value in settings.values())
    verbs = result
    if limited:
        verbs = prepare_principal_part_export(
            result.source_path,
            profile.model_copy(update=dict.fromkeys(settings)),
            profile_path=result.profile_path,
            manifest_path=result.manifest_path,
            read_review_sidecar=False,
            require_checkpoint=False,
        )
        # A caller can have read the deck for a stream that is not saved yet.
        verbs = replace(verbs, stream=result.stream)
    unreadable = [
        f"{skip.source_location} ({skip.code})" for skip in verbs.generation.skips if skip.code in _UNREADABLE
    ]
    if unreadable:
        raise ValueError(
            "Some notes cannot be read, so their decisions only look stale; "
            f"repair them in the source first: {', '.join(unreadable)}"
        )

    # Fingerprints of v0.5.0 can contain the tag, so the claims keep the settings of the profile.
    nominal = nominal_readings(verbs)
    return (
        _review(verbs, settings=settings) if limited else current,
        replace(
            nominal,
            bases=tuple(_with_settings(bound, settings) for bound in nominal.bases),
            refused=tuple(_with_settings(bound, settings) for bound in nominal.refused),
        ),
    )


def stale_positions(diagnostics: Iterable[Diagnostic]) -> set[int]:
    """The positions of the stored entries that match no claim."""
    return {each.item for each in diagnostics if each.code == "stale" and each.item is not None}


def with_hidden_entries(result: PrincipalPartExportResult, state: ReviewState) -> ReviewState:
    """``state`` with ``hidden``, and with the damaged reference that a note needs which a setting leaves out.

    If a note cannot be read, ``archive-stale`` refuses and names it, and nothing is known here.
    """
    stale = stale_positions(state.diagnostics)
    if state.hidden is not None or not stale:
        return state
    # A decision on a note that has claims here is stale in the wider readings too, which take long.
    entries = load_sidecar(result.decisions_path).decisions
    notes = {note_of(bound) for bound in state.bases}
    here = (isinstance(entry := entries[i], RecordedDecision) and entry.claim.note in notes for i in stale)
    if all(here) and not reference_damaged():
        return replace(state, hidden=frozenset())
    try:
        verbs, nominal = _wider_readings(result, state)
    except ValueError:
        return replace(state, hidden=frozenset())
    listed = stale & stale_positions(verbs.diagnostics)
    if listed:
        found = resolve_decisions(nominal.bases, load_sidecar(result.decisions_path), nominal.refused)
        listed &= stale_positions(found.diagnostics)
    state = replace(state, hidden=frozenset(stale - listed))
    return state if state.unavailable else _with_unavailable(state, verbs.unavailable)


def _with_unavailable(state: ReviewState, cause: str | None) -> ReviewState:
    """``state`` with the damaged reference, which is a problem only if decisions look stale."""
    diagnostics = state.diagnostics
    if cause is not None and stale_positions(diagnostics):
        diagnostics += (Diagnostic("reference_unavailable", cause),)
    return replace(state, unavailable=cause, diagnostics=diagnostics)


def _read_note(
    identity: str, record: CanonicalSourceRecord, profile: DeckProfile
) -> tuple[list[BoundClaim], CitedMorphology]:
    """Every claim that ``profile`` gives one note, and the cited suggestions for them.

    A note that is refused after it was read has claims too; one that cannot be read has none.
    """
    result = parse_principal_parts(record, profile)
    parsed = result.refused_reading if isinstance(result, PrincipalPartParseFailure) else result.value
    if parsed is None:
        return [], CitedMorphology()
    bases: list[BoundClaim] = []
    if parsed.verb_class is not None:
        claim = Claim(
            candidate_id=f"{identity}:{VERB_CLASS_FEATURE}",
            candidate_text=class_claim_text(parsed),
            kind="label",
            value=parsed.verb_class,
            analyzer="confirmed-source/v1",
            evidence=(_source_evidence(record, profile),),
            profile=profile,
            profile_version=VERB_CLASS_CLAIM_VERSION,
            alternatives=parsed.class_forms,
            extraction=parsed.evidence,
        )
        bases.append(BoundClaim(identity, VERB_CLASS_FEATURE, claim))
    for part in parsed.parts:
        if part.is_omitted or part.display is None:
            continue
        bases += _role_claims(
            identity,
            part.role,
            part.display,
            record,
            profile,
            profile_version=ROLE_CLAIM_VERSION,
            alternatives=part.candidates,
            extraction=parsed.evidence,
            resolved=not part.unresolved,
        )
    return bases, cited_morphology(parsed, profile.language_tag)


def _nominal_claims(
    identity: str, word_class: NominalClass, record: CanonicalSourceRecord, profile: DeckProfile
) -> list[BoundClaim]:
    """Every claim of a noun or adjective note; its labels also rest on the class evidence."""
    raw = record.fields[profile.fields.principal_parts_field]
    entry = read_nominal_entry(raw, word_class, profile.principal_parts)
    support = Evidence("word-class", record.provenance.location, "1", word_class)
    return [
        claim
        for role, form in entry.by_role.items()
        for claim in _role_claims(
            identity,
            role,
            form,
            record,
            profile,
            profile_version=NOMINAL_CLAIM_VERSION,
            alternatives=(form,),
            extraction=entry.evidence,
            label_support=(support,),
        )
    ]


def _source_evidence(record: CanonicalSourceRecord, profile: DeckProfile) -> Evidence:
    text = record.fields[profile.fields.principal_parts_field]
    return Evidence("confirmed-source", record.provenance.location, "1", text)


def _role_claims(
    identity: str,
    role: str,
    form: str,
    record: CanonicalSourceRecord,
    profile: DeckProfile,
    *,
    profile_version: str,
    alternatives: tuple[str, ...],
    extraction: SourceExtraction | None,
    resolved: bool = True,
    label_support: tuple[Evidence, ...] = (),
) -> list[BoundClaim]:
    """The four claims on one role: its label, and three analyses that are empty until someone supplies a value."""
    meaning = record.fields.get(profile.fields.meaning_field or "", "")
    translated = Evidence(
        "source-meaning", record.provenance.location, "1", meaning if meaning.strip() else "No source meaning"
    )
    support: dict[ClaimKind, tuple[Evidence, ...]] = {
        "label": label_support,
        "segmentation": (),
        "explanation": (),
        "translation": (translated,),
    }
    return [
        BoundClaim(
            identity,
            role,
            Claim(
                candidate_id=f"{identity}:{role}",
                candidate_text=form,
                kind=kind,
                value=role if kind == "label" else "No proposal; reviewer-authored evidence required",
                analyzer="confirmed-source/v1",
                evidence=(_source_evidence(record, profile), *more),
                profile=profile,
                profile_version=profile_version,
                alternatives=alternatives,
                supported=kind == "label" and resolved,
                extraction=extraction,
            ),
            authorable=resolved,
        )
        for kind, more in support.items()
    ]


def principal_assessments(state: ReviewState) -> tuple[ClaimAssessment, ...]:
    # Missing optional proposals do not change the confirmed source-role gate.
    return assessments(tuple(b for b in state.claims if b.decision is not None))
