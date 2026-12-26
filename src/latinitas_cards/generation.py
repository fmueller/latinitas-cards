"""Generate coherent learning-object notes from confirmed source records.

Generation consumes the parser's successful semantic output and the confirmed
profile.  Each eligible source note becomes exactly one learning-object note
for its single confirmed lexeme; multi-object or ambiguous rows are reported
for review instead of being merged or split silently.  Card semantic keys are
derived per eligible recipe and role but never participate in note identity,
and no recipe or wording is part of the identifier.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Literal

from .cards import render_cards, role_display_label
from .claim_review import ClaimAssessment
from .html_text import source_html_to_text
from .identity import (
    IdentityError,
    ResolvedSourceIdentity,
    derive_latinitas_id,
    resolve_source_identity,
)
from .nominal_cards import (
    NOMINAL_LAYOUT,
    NOMINAL_OBJECT_KEY,
    RECOGNITION_RECIPE,
    identical_roles,
    render_nominal_cards,
)
from .nominal_forms import ClassEvidence, NominalClass, NominalEntry, RefusedEntry, read_nominal_entry, route
from .notes import (
    GeneratedNote,
    GeneratedNoteProvenance,
    GenerationMetadata,
    ManagedNoteContent,
    NominalNote,
    NominalNoteContent,
)
from .principal_parts import (
    ParsedPrincipalParts,
    PrincipalPartParseFailure,
    PrincipalPartParseResult,
    PrincipalPartValue,
    normalize_principal_part_for_comparison,
    parse_principal_parts,
)
from .principal_relationships import PrincipalPartComparison, compare_nominal_forms, compare_principal_parts
from .profile import DeckProfile, WithheldAnalysis, tag_character_violation
from .profile_setup import encode_unsafe_controls
from .source_extraction import SourceExtraction, mask_parenthetical_notes
from .sources import CanonicalSourceRecord
from .terminology import card_text

GenerationSkipStatus = Literal["incomplete", "unsupported", "ambiguous", "identity_error", "collision"]

SINGLE_LEXEME_OBJECT_KEY = "lexeme-1"
# These codes name single roles of a note that is generated anyway.
_ROLE_CODES = frozenset(
    {"omitted_principal_part", "unresolved_source_evidence", "linguistic_review_required", "identical_forms"}
)
_MULTI_OBJECT_SPLIT = re.compile(r"[,;\n\t|]| / | — | - ")


@dataclass(frozen=True, slots=True)
class GenerationSkip:
    """A source or object that was not safe to generate."""

    status: GenerationSkipStatus
    code: str
    message: str
    source_identity: str | None = None
    source_location: str | None = None
    evidence: SourceExtraction | None = None
    # The refused text, if the parser can name it.
    fragment: str | None = None
    # The roles that make no card for this reason, if the note itself is not refused.
    roles: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LearningObjectGenerationResult:
    """Typed generated notes and structured skips for one profile run."""

    notes: tuple[GeneratedNote, ...]
    skips: tuple[GenerationSkip, ...]
    source_entry_count: int | None = None
    # Current bound evidence for generated objects, before export/checkpoint filtering.
    principal_part_comparisons: tuple[PrincipalPartComparison, ...] = ()
    nominal_notes: tuple[NominalNote, ...] = ()
    nominal_comparisons: tuple[PrincipalPartComparison, ...] = ()
    # The class evidence of each note by location; empty unless the profile turns nominal cards on.
    classes: Mapping[str, ClassEvidence] = field(default_factory=dict)

    @property
    def all_notes(self) -> tuple[GeneratedNote | NominalNote, ...]:
        return (*self.notes, *self.nominal_notes)

    @property
    def generated_count(self) -> int:
        return len(self.all_notes)

    @property
    def skipped_count(self) -> int:
        if self.source_entry_count is not None:
            return self.source_entry_count - self.generated_count
        return sum(skip.code not in _ROLE_CODES for skip in self.skips)

    @property
    def generated_warning_count(self) -> int:
        generated = {note.provenance.source_identity for note in self.all_notes}
        return len({skip.source_identity for skip in self.skips if skip.source_identity in generated})


def profile_digest(profile: DeckProfile) -> str:
    """Return the deterministic digest of one effective profile for provenance."""

    canonical = json.dumps(
        profile.to_machine_readable(),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return f"profile-sha256:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}"


def generate_learning_object_notes(
    records: Sequence[CanonicalSourceRecord],
    profile: DeckProfile,
    *,
    manifest_identities: Sequence[str | None] | None = None,
    source_scope: str | None = None,
    claim_assessments: Sequence[ClaimAssessment] = (),
    recipes: Sequence[str] | None = None,
) -> LearningObjectGenerationResult:
    """Generate one coherent learning-object note per eligible source record.

    The profile's ``selected_recipes`` (or a run-time recipe filter) enable card semantic keys on each note;
    they never change which note exists.  A manifest identity sequence is
    required only for profiles using the manifest source-identity strategy.
    """

    if manifest_identities is not None and len(manifest_identities) != len(records):
        raise ValueError("manifest source identities must match the selected record count")

    selected_records = tuple(
        (index, record)
        for index, record in enumerate(records)
        if record.note_type is None or record.note_type == profile.note_type
    )
    skipped: list[GenerationSkip] = [
        GenerationSkip(
            status="unsupported",
            code="note_type_mismatch",
            message="The source record does not match the confirmed profile note type.",
            source_identity=record.source_identity,
            source_location=record.provenance.location,
        )
        for record in records
        if record.note_type is not None and record.note_type != profile.note_type
    ]

    resolved_records: list[tuple[CanonicalSourceRecord, ResolvedSourceIdentity | None]] = []
    for original_index, record in selected_records:
        manifest_identity = None if manifest_identities is None else manifest_identities[original_index]
        try:
            source_identity = resolve_source_identity(
                record,
                profile,
                manifest_identity=manifest_identity,
                source_scope=source_scope,
            )
        except IdentityError as error:
            source_identity = None
            skipped.append(
                GenerationSkip(
                    status="identity_error",
                    code="source_identity_unresolved",
                    message=str(error),
                    source_identity=record.source_identity,
                    source_location=record.provenance.location,
                )
            )
        resolved_records.append((record, source_identity))

    duplicate_identities = {
        identity
        for identity, count in Counter(identity for _, identity in resolved_records).items()
        if identity is not None and count > 1
    }
    render_profile = profile if recipes is None else profile.apply_overrides({"selected_recipes": tuple(recipes)})
    # Verb notes keep their digest when nominal cards are turned on, off or changed.
    metadata = GenerationMetadata(profile_digest(render_profile.model_copy(update={"nominal": None})))
    classes = (
        {}
        if profile.nominal is None
        else {record.provenance.location: route(record, profile.nominal) for _, record in selected_records}
    )
    nominal_notes: list[NominalNote] = []
    nominal_comparisons: list[PrincipalPartComparison] = []
    notes: list[GeneratedNote] = []
    comparisons: list[PrincipalPartComparison] = []
    note_ids: set[str] = set()
    for record, source_identity in resolved_records:
        if source_identity is None:
            continue
        if source_identity in duplicate_identities:
            skipped.append(
                GenerationSkip(
                    status="collision",
                    code="duplicate_source_identity",
                    message="The source identity is assigned to more than one source record.",
                    source_identity=source_identity.value,
                    source_location=record.provenance.location,
                )
            )
            continue

        invalid_tag = tag_refusal(record, source_identity.value)
        if invalid_tag is not None:
            skipped.append(invalid_tag)
            continue

        evidence = classes.get(record.provenance.location)
        if evidence is not None and evidence.word_class != "verb":
            entry = nominal_reading(record, profile, evidence, source_identity.value)
            if isinstance(entry, GenerationSkip):
                skipped.append(entry)
                continue
            nominal_note, comparison = _nominal_note(record, entry, source_identity, profile, claim_assessments)
            skipped.extend(_nominal_role_skips(record, entry, comparison, profile, source_identity.value))
            nominal_notes.append(nominal_note)
            nominal_comparisons.append(comparison)
            continue

        parsed, refusals = entry_refusals(record, profile, source_identity.value)
        if refusals or isinstance(parsed, PrincipalPartParseFailure):
            skipped.append(refusals[0])
            continue

        omitted_roles = tuple(part.role for part in parsed.value.parts if part.is_omitted)
        if omitted_roles:
            skipped.append(
                GenerationSkip(
                    status="incomplete",
                    code="omitted_principal_part",
                    message=(
                        "The confirmed source explicitly omits these principal-part roles: "
                        + ", ".join(omitted_roles)
                        + "."
                    ),
                    source_identity=source_identity.value,
                    source_location=record.provenance.location,
                    evidence=parsed.value.evidence,
                    roles=omitted_roles,
                )
            )

        unresolved_roles = tuple(part.role for part in parsed.value.parts if part.unresolved)
        if unresolved_roles:
            skipped.append(
                GenerationSkip(
                    status="ambiguous",
                    code="unresolved_source_evidence",
                    message="Extraction matched, but linguistic/selection uncertainty withholds targets for: "
                    + ", ".join(unresolved_roles)
                    + ". Review alternatives/hints; no answer was selected.",
                    source_identity=source_identity.value,
                    source_location=record.provenance.location,
                    evidence=parsed.value.evidence,
                    roles=unresolved_roles,
                )
            )

        comparison = compare_principal_parts(
            parsed.value,
            profile,
            claim_assessments,
            source_identity=derive_latinitas_id(
                source_identity.value, SINGLE_LEXEME_OBJECT_KEY, source_scope=source_identity.scope
            ),
        )
        review_roles = tuple(
            role.role
            for role in comparison.roles
            if role.status == "withheld" and not parsed.value.by_role[role.role].unresolved
        )
        if review_roles:
            skipped.append(
                GenerationSkip(
                    status="ambiguous",
                    code="linguistic_review_required",
                    message=_class_review_hint(comparison)
                    + "Linguistic review required; targets withheld for: "
                    + ", ".join(review_roles)
                    + ". Review individual role claims; successful extraction is not linguistic approval.",
                    source_identity=source_identity.value,
                    source_location=record.provenance.location,
                    evidence=parsed.value.evidence,
                    roles=review_roles,
                )
            )
        note = _render_note(
            record,
            parsed.value,
            source_identity,
            profile=render_profile,
            metadata=metadata,
            comparison=comparison,
        )
        if note.latinitas_id in note_ids:
            skipped.append(
                GenerationSkip(
                    status="collision",
                    code="duplicate_logical_identity",
                    message="Two learning objects resolved to the same logical identity.",
                    source_identity=source_identity.value,
                    source_location=record.provenance.location,
                )
            )
            continue
        note_ids.add(note.latinitas_id)
        notes.append(note)
        comparisons.append(comparison)

    return LearningObjectGenerationResult(
        notes=tuple(notes),
        skips=tuple(skipped),
        source_entry_count=len(records),
        principal_part_comparisons=tuple(comparisons),
        nominal_notes=tuple(nominal_notes),
        nominal_comparisons=tuple(nominal_comparisons),
        classes=classes,
    )


_NOMINAL_REFUSALS: dict[str, tuple[GenerationSkipStatus, str]] = {
    "word_class_missing": (
        "ambiguous",
        "The note has no confirmed evidence for its word class, and its form alone never decides that.",
    ),
    "word_class_conflict": ("ambiguous", "The evidence of the note names more than one word class."),
    "missing_principal_parts": ("incomplete", "The principal-parts value is empty."),
    "abbreviated_form": (
        "incomplete",
        "A form is abbreviated or does not start like the first one; write every form in full in the source.",
    ),
    "ambiguous_termination": (
        "ambiguous",
        "The adjective's endings do not show which genders or cases its forms are.",
    ),
    "nominal_form_mismatch": ("unsupported", "The entry does not match a supported noun or adjective layout."),
    "ambiguous_annotation": (
        "ambiguous",
        "No usage-note rule recognizes a part of the entry, so it could belong to a form.",
    ),
    "ambiguous_pipe": ("ambiguous", "A | that does not stand between two letters is no compound pipe."),
    "unbalanced_parenthetical_note": ("unsupported", "The entry contains an unbalanced parenthetical note."),
}


def nominal_reading(
    record: CanonicalSourceRecord, profile: DeckProfile, evidence: ClassEvidence, source_identity: str | None
) -> NominalEntry | GenerationSkip:
    """Read a note that the routing did not send to the verbs, or say why it makes no note."""
    if evidence.code is not None:
        status, message = _NOMINAL_REFUSALS[evidence.code]
        return GenerationSkip(
            status=status,
            code=evidence.code,
            message=f"{message} Found: {evidence.basis}.",
            source_identity=source_identity,
            source_location=record.provenance.location,
        )
    raw = record.fields.get(profile.fields.principal_parts_field, "")
    word_class: NominalClass = "noun" if evidence.word_class == "noun" else "adjective"
    try:
        return read_nominal_entry(raw, word_class, profile.principal_parts)
    except RefusedEntry as refused:
        status, message = _NOMINAL_REFUSALS[refused.code]
        return GenerationSkip(
            status=status,
            code=refused.code,
            message=message,
            source_identity=source_identity,
            source_location=record.provenance.location,
            evidence=SourceExtraction(raw, (), "unsupported", None, rules=(refused.code,)),
            fragment=refused.fragment,
        )


def _nominal_role_skips(
    record: CanonicalSourceRecord,
    entry: NominalEntry,
    comparison: PrincipalPartComparison,
    profile: DeckProfile,
    source_identity: str,
) -> list[GenerationSkip]:
    """Name the roles of a generated note that make fewer cards."""
    rejected = tuple(role.role for role in comparison.roles if role.status == "withheld")
    recipes = () if profile.nominal is None else profile.nominal.recipes
    identical = identical_roles(entry) if RECOGNITION_RECIPE in recipes else ()
    reasons: tuple[tuple[GenerationSkipStatus, str, str, tuple[str, ...]], ...] = (
        (
            "ambiguous",
            "linguistic_review_required",
            f"Linguistic review required; targets withheld for: {', '.join(rejected)}.",
            rejected,
        ),
        (
            "unsupported",
            "identical_forms",
            f"No recognition card, because these roles show the same form: {', '.join(identical)}.",
            identical,
        ),
    )
    return [
        GenerationSkip(
            status=status,
            code=code,
            message=message,
            source_identity=source_identity,
            source_location=record.provenance.location,
            evidence=entry.evidence,
            roles=roles,
        )
        for status, code, message, roles in reasons
        if roles
    ]


def _nominal_note(
    record: CanonicalSourceRecord,
    entry: NominalEntry,
    source_identity: ResolvedSourceIdentity,
    profile: DeckProfile,
    assessments: Sequence[ClaimAssessment],
) -> tuple[NominalNote, PrincipalPartComparison]:
    identity = derive_latinitas_id(source_identity.value, NOMINAL_OBJECT_KEY, source_scope=source_identity.scope)
    comparison = compare_nominal_forms(entry, profile, assessments, identity=identity)
    language_tag = profile.language_tag
    review = f" <em>{card_text('part_review_required', language_tag)}</em>"
    withheld = {role.role for role in comparison.roles if role.status == "withheld"}
    withheld_analysis = profile.presentation.withheld_analysis
    if withheld and withheld_analysis != "placeholders":
        forms = _unblocked_dictionary_form(entry, withheld)
    else:
        forms = entry.dictionary_form(
            {role: _escape_text(form) + review * (role in withheld) for role, form in entry.by_role.items()}
        )
    meaning = source_html_to_text(_meaning(record, profile))
    note = GeneratedNote[NominalNoteContent].create(
        source_identity=source_identity.value,
        source_scope=source_identity.scope,
        provenance=_provenance(record, source_identity),
        object_key=NOMINAL_OBJECT_KEY,
        metadata=GenerationMetadata(profile_digest(profile), note_schema=NOMINAL_LAYOUT),
        content=NominalNoteContent(
            lemma=_escape_text(entry.lemma),
            dictionary_form=_hidden_extraction(entry.evidence) + forms + _hidden_review(comparison, withheld_analysis),
            word_class=entry.word_class,
            meaning=_escape_normalized_lines(meaning),
            tags=_combined_tags(record, profile),
        ),
        cards=render_nominal_cards(
            entry,
            comparison,
            recipes=() if profile.nominal is None else profile.nominal.recipes,
            meaning="" if profile.presentation.meaning_front == "hide" else meaning,
            morphology=profile.morphology,
            language_tag=language_tag,
            withheld_analysis=withheld_analysis,
        ),
    )
    return note, comparison


def _unblocked_dictionary_form(entry: NominalEntry, withheld: set[str]) -> str:
    """The dictionary form without its blocked roles, which would look confirmed without a marker."""
    shown = {role: _escape_text(form) for role, form in entry.by_role.items() if role not in withheld}
    gender = shown.pop("gender", "")
    genitive_plural = ""
    plural_only = next(iter(entry.by_role)) == "nominative_plural"
    if not plural_only and "genitive_plural" in shown:
        genitive_plural = f"(Gen. Pl. {shown.pop('genitive_plural')})"
    pieces = (", ".join(shown.values()), gender, genitive_plural, "(Pl.)" * plural_only)
    return " ".join(piece for piece in pieces if piece)


def entry_refusals(
    record: CanonicalSourceRecord, profile: DeckProfile, source_identity: str | None
) -> tuple[PrincipalPartParseResult, tuple[GenerationSkip, ...]]:
    """Read one entry and give every reason to make no note from it; generation reports only the first."""
    location = record.provenance.location
    refusals: list[GenerationSkip] = []
    parsed = parse_principal_parts(record, profile)
    failure = parsed if isinstance(parsed, PrincipalPartParseFailure) else None
    # Empty if the lexical field could not be read: then the parser code says why.
    lexical_entry = (
        parsed.lexical_entry if isinstance(parsed, PrincipalPartParseFailure) else parsed.value.lexical_entry
    )
    lemma = _bare(lexical_entry or "", profile)
    multiple = _names_multiple_lexemes(lemma)
    if (
        not has_confirmed_tag(record, profile)
        or (lemma and not multiple and not _plausible_verb_lemma(lemma))
        or (
            not isinstance(parsed, PrincipalPartParseFailure)
            and any(
                not _plausible_verb_form(part.role, _bare(candidate, profile))
                for part in parsed.value.parts
                for candidate in part.candidates
            )
        )
    ):
        refusals.append(
            GenerationSkip(
                status="unsupported",
                code="not_a_verb_entry",
                message="The entry does not match the source-tag filter or plausible Latin verb forms.",
                source_identity=source_identity,
                source_location=location,
                evidence=parsed.evidence,
                fragment=None if failure is None else failure.fragment,
            )
        )
    if failure is not None:
        refusals.append(
            GenerationSkip(
                status=failure.status,
                code=failure.code,
                message=failure.message,
                source_identity=source_identity,
                source_location=location,
                evidence=failure.evidence,
                fragment=failure.fragment,
            )
        )
    if multiple:
        refusals.append(
            GenerationSkip(
                status="ambiguous",
                code="multi_object_source",
                message=(
                    "The lexical entry names more than one distinct lexeme; confirm one coherent "
                    "learning object or review explicit object boundaries. Spelling variants that "
                    "normalize to one comparison form remain one object."
                ),
                source_identity=source_identity,
                source_location=location,
            )
        )
    return parsed, tuple(refusals)


def tag_refusal(record: CanonicalSourceRecord, source_identity: str | None) -> GenerationSkip | None:
    """Refuse a note with a tag that cannot be exported safely."""
    invalid_tag = _first_invalid_tag(record.source_tags)
    if invalid_tag is None:
        return None
    position, reason = invalid_tag
    return GenerationSkip(
        status="unsupported",
        code="invalid_source_tags",
        message=(
            f"The source note has an invalid tag at position {position} containing {reason}; "
            "fix the tag in the source deck."
        ),
        source_identity=source_identity,
        source_location=record.provenance.location,
    )


def has_confirmed_tag(record: CanonicalSourceRecord, profile: DeckProfile) -> bool:
    """Whether the note passes the tag filter; a profile without one lets every note pass."""
    return profile.include_source_tag is None or profile.include_source_tag in record.source_tags


def _bare(text: str, profile: DeckProfile) -> str:
    """The text as one word: a confirmed compound pipe separates neither lexemes nor forms."""
    return text.replace("|", "") if profile.principal_parts.compound_pipes else text


def _class_review_hint(comparison: PrincipalPartComparison) -> str:
    if comparison.verb_class is None or comparison.verb_class.accepted is not None:
        return ""
    return f"Accept the verb_class claim first (proposed: {comparison.verb_class.proposed}). "


def _plausible_verb_form(role: str, value: str) -> bool:
    if "|" in value:
        return all(_plausible_verb_form(role, alternative) for alternative in value.split("|"))
    text = normalize_principal_part_for_comparison(value.partition("\n")[0])
    if role == "present_infinitive":
        return text.endswith(("re", "ri", "i", "esse"))
    if role == "present_1s":
        return text.endswith(("o", "or", "sum"))
    if role == "perfect_1s":
        return text.endswith(("i", "sum"))
    return True


def _plausible_verb_lemma(value: str) -> bool:
    try:
        value = mask_parenthetical_notes(value)
    except ValueError:
        return False
    return bool(value.strip()) and all(
        _plausible_verb_form("present_1s", variant) or _plausible_verb_form("present_infinitive", variant)
        for variant in _MULTI_OBJECT_SPLIT.split(value)
        if variant.strip()
    )


def _names_multiple_lexemes(lemma_text: str) -> bool:
    """Report whether one lexical entry names more than one distinct lexeme.

    Spelling variants of the same lexeme (for example macron and plain forms)
    normalize to one comparison form and stay one coherent object; genuinely
    distinct lemmas in one entry remain a review item instead of being merged.
    """

    try:
        lemma_text = mask_parenthetical_notes(lemma_text)
    except ValueError:
        return False
    segments = [segment.strip() for segment in _MULTI_OBJECT_SPLIT.split(lemma_text) if segment.strip()]
    comparisons = {normalize_principal_part_for_comparison(segment) for segment in segments}
    return len(comparisons) > 1


def _first_invalid_tag(source_tags: tuple[str, ...]) -> tuple[int, str] | None:
    for position, tag in enumerate(source_tags, start=1):
        if tag_character_violation(tag) is not None:
            return position, "whitespace or control characters"
        if any(character in tag for character in "&<>"):
            return position, "the characters '&', '<', or '>' which cannot be exported safely"
    return None


def _combined_tags(record: CanonicalSourceRecord, profile: DeckProfile) -> tuple[str, ...]:
    """Combine inherited parent tags first with configured tags, without duplicates."""

    return tuple(dict.fromkeys((*record.source_tags, *profile.tags)))


def _render_note(
    record: CanonicalSourceRecord,
    parsed: ParsedPrincipalParts,
    source_identity: ResolvedSourceIdentity,
    *,
    profile: DeckProfile,
    metadata: GenerationMetadata,
    comparison: PrincipalPartComparison,
) -> GeneratedNote:
    meaning = _meaning(record, profile)
    meaning_text = source_html_to_text(meaning)
    tags = _combined_tags(record, profile)
    withheld = {role.role for role in comparison.roles if role.status == "withheld"}
    withheld_analysis = profile.presentation.withheld_analysis
    parts = (
        parsed.parts
        if withheld_analysis == "placeholders"
        else [part for part in parsed.parts if not part.unresolved and part.role not in withheld]
    )
    content = ManagedNoteContent(
        lemma=_escape_normalized_lines(parsed.full_lexical_entry),
        principal_parts=("" if parsed.evidence is None else _hidden_extraction(parsed.evidence))
        + _render_parts(parts, withheld, profile.language_tag, comparison.accepted_class)
        + _hidden_review(comparison, withheld_analysis),
        meaning=_escape_normalized_lines(meaning_text),
        tags=tags,
    )
    cards = render_cards(
        parsed,
        selected_recipes=profile.selected_recipes,
        meaning="" if profile.presentation.meaning_front == "hide" else meaning_text,
        comparison=comparison,
        morphology=profile.morphology,
        language_tag=profile.language_tag,
        withheld_analysis=withheld_analysis,
    )
    return GeneratedNote.create(
        source_identity=source_identity.value,
        source_scope=source_identity.scope,
        provenance=_provenance(record, source_identity),
        object_key=SINGLE_LEXEME_OBJECT_KEY,
        metadata=metadata,
        content=content,
        cards=cards,
    )


def _provenance(record: CanonicalSourceRecord, source_identity: ResolvedSourceIdentity) -> GeneratedNoteProvenance:
    return GeneratedNoteProvenance(
        source_kind=record.source_kind,
        location=record.provenance.location,
        source_scope=source_identity.scope,
    )


def _hidden_extraction(evidence: SourceExtraction) -> str:
    data = _escape_text(json.dumps(asdict(evidence), ensure_ascii=False))
    return f'<span hidden class="source-extraction">{data}</span>'


def _hidden_review(comparison: PrincipalPartComparison, withheld_analysis: WithheldAnalysis) -> str:
    review = comparison.to_review_data()
    if withheld_analysis != "placeholders":
        for role in review["roles"]:
            if role["status"] != "absent":
                role["reason"] = ""
    data = json.dumps(
        review,
        ensure_ascii=False,
        # Neither is part of a claim, so changing them must not change the stored claims.
        default=lambda value: value.model_dump(mode="json", exclude={"presentation", "nominal"}),
    )
    return f'<span hidden class="principal-part-review">{_escape_text(data)}</span>'


def _render_parts(
    parts: Sequence[PrincipalPartValue], withheld: set[str], language_tag: str, verb_class: str | None
) -> str:
    lines = []
    for part in parts:
        value = "—" if part.is_omitted else _escape_normalized_lines(part.with_kept_parentheses(part.display or ""))
        if part.unresolved:
            value += f" <em>{card_text('part_unresolved', language_tag)}</em>"
        elif part.role in withheld:
            value += f" <em>{card_text('part_review_required', language_tag)}</em>"
        label = role_display_label(part.role, language_tag, verb_class)
        lines.append(f"<strong>{_escape_text(label)}:</strong> {value}")
    return "<br>".join(lines)


def _meaning(record: CanonicalSourceRecord, profile: DeckProfile) -> str:
    field = profile.fields.meaning_field
    return "" if field is None else record.fields.get(field, "").strip()


def _escape_normalized_lines(value: str) -> str:
    return "<br>".join(_escape_text(line) for line in value.split("\n"))


def _escape_text(value: str) -> str:
    return html.escape(encode_unsafe_controls(value), quote=True)


__all__ = [
    "GenerationSkip",
    "GenerationSkipStatus",
    "LearningObjectGenerationResult",
    "SINGLE_LEXEME_OBJECT_KEY",
    "entry_refusals",
    "generate_learning_object_notes",
    "has_confirmed_tag",
    "nominal_reading",
    "profile_digest",
    "tag_refusal",
]
