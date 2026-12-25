"""Parse confirmed principal-part fields into semantic roles.

The parser is deliberately limited to the layout confirmed in a
:class:`~latinitas_cards.profile.DeckProfile`.  Source markup is normalized to
semantic display text exactly once here, while the raw source segments are
preserved separately as provenance; comparison normalization stays a separate
derived value and the parser never chooses a semantic role for an unmarked
omission.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Literal

from .html_text import source_html_boundary_text, source_html_to_text
from .profile import DeckProfile, PrincipalPartLayout
from .source_extraction import (
    SourceExtraction,
    extract_segments,
    mask_parenthetical_notes,
    separated_extraction,
    separator_rules,
)
from .sources import CanonicalSourceRecord
from .usage_notes import (
    FormText,
    RefusalCode,
    RefusedText,
    SourceField,
    is_word,
    read_lexical_entry,
    read_principal_parts,
    refused_pipe,
)

ParseFailureStatus = Literal["incomplete", "unsupported", "ambiguous"]
type VerbClass = Literal["deponent", "semi_deponent"]

VERB_CLASSES: tuple[VerbClass, ...] = ("deponent", "semi_deponent")
#: Marks an absent form. No profile may show it as a form, whether or not its parsing reads it that way.
LONE_DASH = "-"

# A Unicode noncharacter, which source text cannot sensibly contain.
_SEPARATOR_MARK = "\ufdd0"
_SEPARATOR_HINTS = (",", ";", " / ", "|", " - ", " — ", "\n", "\t")


@dataclass(frozen=True, slots=True)
class PrincipalPartValue:
    """One named principal-part role and its preserved/normalized values."""

    role: str
    display: str | None
    comparison: str | None
    raw: str = ""
    candidates: tuple[str, ...] = ()
    unresolved: bool = False
    # Kept parentheses: other forms and grammatical notes, for the back of a card only.
    alternatives: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.role.strip():
            raise ValueError("principal-part roles must be non-empty")
        if (self.display is None) != (self.comparison is None):
            raise ValueError("omitted principal parts must have no display or comparison value")

    @property
    def identity_role(self) -> str:
        """Return the semantic role used by downstream exercise identity."""

        return self.role

    @property
    def is_omitted(self) -> bool:
        return self.display is None

    @property
    def is_lone_dash(self) -> bool:
        return self.display == LONE_DASH

    @property
    def forms(self) -> tuple[str, ...]:
        """Every form of this role; `` / `` inside a role lists forms."""

        return tuple(form.strip() for candidate in self.candidates for form in candidate.split(" / "))

    def with_kept_parentheses(self, text: str) -> str:
        """Append what may be shown on the back of a card but never on a front."""

        return _with_parentheses(text, (*self.alternatives, *self.notes))


def _with_parentheses(text: str, kept: tuple[str, ...]) -> str:
    return " ".join((text, *(f"({item})" for item in kept)))


@dataclass(frozen=True, slots=True)
class ParsedPrincipalParts:
    """A successfully parsed lexical entry with values keyed by semantic role."""

    lexical_entry: str
    lexical_entry_comparison: str
    parts: tuple[PrincipalPartValue, ...]
    source_identity: str | None = None
    source_location: str | None = None
    raw_lexical_entry: str = ""
    evidence: SourceExtraction | None = None
    # Proposed by the three forms of a deponent entry; a reviewer confirms it.
    verb_class: VerbClass | None = None
    lexical_parentheses: tuple[str, ...] = ()
    _by_role: Mapping[str, PrincipalPartValue] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        parts = tuple(self.parts)
        roles = tuple(part.role for part in parts)
        if len(set(roles)) != len(roles):
            raise ValueError("parsed principal-part roles must be distinct")
        object.__setattr__(self, "parts", parts)
        object.__setattr__(self, "_by_role", MappingProxyType({part.role: part for part in parts}))

    @property
    def by_role(self) -> Mapping[str, PrincipalPartValue]:
        """Return the parsed values keyed by the profile's semantic role names."""

        return self._by_role

    @property
    def semantic_roles(self) -> tuple[str, ...]:
        """Return roles in confirmed profile order, including omitted roles."""

        return tuple(part.role for part in self.parts)

    @property
    def identity_roles(self) -> tuple[str, ...]:
        """Return the role keys that downstream recipes may use for identity."""

        return self.semantic_roles

    @property
    def omitted_roles(self) -> tuple[str, ...]:
        return tuple(part.role for part in self.parts if part.is_omitted)

    @property
    def full_lexical_entry(self) -> str:
        """The lexical entry with its kept parentheses, for the back of a card only."""

        return _with_parentheses(self.lexical_entry, self.lexical_parentheses)

    @property
    def class_forms(self) -> tuple[str, ...]:
        """The three forms that propose ``verb_class``."""

        return tuple(part.display or "" for part in self.parts)

    def confirmed_form(self, role: str) -> str | None:
        """The form that the source and the profile confirm for ``role`` without a recorded decision."""

        part = self.by_role.get(role)
        if part is None or part.unresolved or part.is_lone_dash or self.verb_class is not None:
            return None
        return part.display


@dataclass(frozen=True, slots=True)
class PrincipalPartParseSuccess:
    """Typed successful parser output."""

    value: ParsedPrincipalParts
    status: Literal["success"] = "success"

    @property
    def evidence(self) -> SourceExtraction | None:
        return self.value.evidence


@dataclass(frozen=True, slots=True)
class PrincipalPartParseFailure:
    """Structured parser output for an assumption that was not satisfied."""

    status: ParseFailureStatus
    code: str
    assumption: str
    message: str
    source_identity: str | None = None
    source_location: str | None = None
    observed_count: int | None = None
    expected_count: int | None = None
    evidence: SourceExtraction | None = None
    # The refused text, if the parser can name it, and the field that contains it.
    fragment: str | None = None
    field: SourceField | None = None
    # The lexical entry, unless that field itself could not be read.
    lexical_entry: str | None = None
    # What the parser made of an entry before it refused a dash beside a form or cut markup. It only
    # keeps recorded decisions matched and must never reach a card.
    refused_reading: ParsedPrincipalParts | None = None


type PrincipalPartParseResult = PrincipalPartParseSuccess | PrincipalPartParseFailure


def normalize_principal_part_for_comparison(value: str) -> str:
    """Normalize only for comparison; never use this value for display output."""

    decomposed = unicodedata.normalize("NFD", value).casefold()
    without_marks = "".join(character for character in decomposed if unicodedata.category(character) != "Mn")
    return " ".join(without_marks.split())


def parse_principal_parts(record: CanonicalSourceRecord, profile: DeckProfile) -> PrincipalPartParseResult:
    """Parse the profile-selected fields from one canonical source record."""

    lexical_field = profile.fields.lexical_entry_field
    principal_parts_field = profile.fields.principal_parts_field
    source_identity = record.source_identity
    source_location = record.provenance.location

    if lexical_field not in record.fields:
        return _failure(
            "incomplete",
            "missing_lexical_entry",
            "the confirmed lexical-entry field is present in every canonical source record",
            "The confirmed lexical-entry field is missing from this source record.",
            source_identity=source_identity,
            source_location=source_location,
        )
    raw_lexical_entry = record.fields[lexical_field]
    if not raw_lexical_entry.strip():
        return _failure(
            "incomplete",
            "missing_lexical_entry",
            "the confirmed lexical-entry field contains a non-empty value",
            "The confirmed lexical-entry field is empty.",
            source_identity=source_identity,
            source_location=source_location,
        )
    if principal_parts_field not in record.fields:
        failure = _failure(
            "incomplete",
            "missing_principal_parts_field",
            "the confirmed principal-parts field is present in every canonical source record",
            "The confirmed principal-parts field is missing from this source record.",
            source_identity=source_identity,
            source_location=source_location,
        )
        return replace(
            failure, lexical_entry=_lexical_text(_read_lexical_entry(raw_lexical_entry, profile.principal_parts))
        )

    return parse_principal_part_value(
        record.fields[principal_parts_field],
        profile.principal_parts,
        lexical_entry=raw_lexical_entry,
        source_identity=source_identity,
        source_location=source_location,
    )


def parse_principal_part_value(
    value: str,
    layout: PrincipalPartLayout,
    *,
    lexical_entry: str,
    source_identity: str | None = None,
    source_location: str | None = None,
) -> PrincipalPartParseResult:
    """Parse one principal-parts value using one already-confirmed layout."""

    if _display_value(lexical_entry) is None:
        return _failure(
            "incomplete",
            "missing_lexical_entry",
            "the confirmed lexical-entry value contains readable text",
            "The lexical-entry value carries no readable text.",
            source_identity=source_identity,
            source_location=source_location,
        )

    lexical = _read_lexical_entry(lexical_entry, layout)
    if not value.strip():
        failure = _failure(
            "incomplete",
            "missing_principal_parts",
            "the confirmed principal-parts value is non-empty",
            "The principal-parts value is empty.",
            source_identity=source_identity,
            source_location=source_location,
            expected_count=len(layout.roles),
        )
        return replace(failure, fragment="", field="principal_parts", lexical_entry=_lexical_text(lexical))
    if isinstance(lexical, RefusedText):
        return _with_source(_refusal(lexical, value, layout, "lexical"), source_identity, source_location)

    reading = (
        _read_separated_parts(value, layout) if layout.usage_notes is not None else _read_confirmed_parts(value, layout)
    )
    if isinstance(reading, PrincipalPartParseFailure):
        return replace(_with_source(reading, source_identity, source_location), lexical_entry=lexical.text)
    if any(part.is_omitted for part in reading.parts[:2]):
        if reading.refusal is not None:
            return replace(_with_source(reading.refusal, source_identity, source_location), lexical_entry=lexical.text)
        failure = _failure(
            "incomplete",
            "required_role_omitted",
            "the first two confirmed semantic roles are present",
            "A required leading principal-part role is explicitly omitted.",
            source_identity=source_identity,
            source_location=source_location,
            observed_count=len(reading.parts),
            expected_count=len(layout.roles),
        )
        return replace(failure, evidence=reading.evidence, lexical_entry=lexical.text)

    evidence = reading.evidence
    if lexical.separated:
        evidence = replace(
            evidence,
            hints=(*(item.hint for item in lexical.separated), *evidence.hints),
            rules=(*separator_rules(layout), *(item.rule for item in lexical.separated), *reading.hint_rules),
        )
    parsed = ParsedPrincipalParts(
        lexical_entry=lexical.text,
        lexical_entry_comparison=_comparison(lexical.text, layout),
        parts=reading.parts,
        source_identity=source_identity,
        source_location=source_location,
        raw_lexical_entry=lexical_entry,
        evidence=evidence,
        verb_class=reading.verb_class,
        lexical_parentheses=(*lexical.alternatives, *lexical.notes),
    )
    if reading.refusal is not None:
        refusal = _with_source(reading.refusal, source_identity, source_location)
        return replace(refusal, lexical_entry=lexical.text, refused_reading=parsed)
    return PrincipalPartParseSuccess(parsed)


@dataclass(frozen=True, slots=True)
class _Reading:
    parts: tuple[PrincipalPartValue, ...]
    evidence: SourceExtraction
    verb_class: VerbClass | None = None
    hint_rules: tuple[str, ...] = ()
    # Why the entry makes no cards although every part could be read.
    refusal: PrincipalPartParseFailure | None = None


def _comparison(text: str, layout: PrincipalPartLayout) -> str:
    return normalize_principal_part_for_comparison(text.replace("|", "") if layout.compound_pipes else text)


def _read_lexical_entry(raw: str, layout: PrincipalPartLayout) -> FormText | RefusedText:
    try:
        if layout.usage_notes is not None:
            return read_lexical_entry(raw, layout)
        text = _display_value(raw) or ""
        if layout.compound_pipes and refused_pipe(text):
            raise RefusedText("ambiguous_pipe", text)
        return FormText(text, raw)
    except RefusedText as refused:
        return refused


def _lexical_text(lexical: FormText | RefusedText) -> str | None:
    return None if isinstance(lexical, RefusedText) else lexical.text


def _role_value(
    role: str, candidates: tuple[str, ...], raw: str, layout: PrincipalPartLayout, *, hinted: bool = False
) -> PrincipalPartValue:
    if layout.compound_pipes:
        for candidate in candidates:
            if refused_pipe(candidate):
                raise RefusedText("ambiguous_pipe", candidate)
    display = " | ".join(candidates) or None
    return PrincipalPartValue(
        role=role,
        display=display,
        comparison=None if display is None else _comparison(display, layout),
        raw=raw,
        candidates=candidates,
        unresolved=len(candidates) > 1
        or hinted
        or "\n" in (display or "")
        or ("|" in (display or "") and not layout.compound_pipes),
    )


def _read_separated_parts(value: str, layout: PrincipalPartLayout) -> _Reading | PrincipalPartParseFailure:
    """Read the field with the closed usage-note rules."""
    try:
        forms = read_principal_parts(value, layout)
    except RefusedText as refused:
        return _refusal(refused, value, layout, "principal_parts")
    reading = _read_forms(value, forms, layout)
    dash = next((form.text for form in forms if _lists_dash(form.text, layout)), None)
    if dash is None:
        return reading
    refusal = _refusal(RefusedText("ambiguous_annotation", dash), value, layout, "principal_parts")
    return replace(reading, refusal=refusal) if isinstance(reading, _Reading) else refusal


def _lists_dash(text: str, layout: PrincipalPartLayout) -> bool:
    """Whether `` / `` lists a ``-`` beside a form, so that it is unclear if the form is absent."""
    return any(
        " / " in candidate and any(form.strip(" /") == LONE_DASH for form in candidate.split(" / "))
        for candidate in (text.split("|") if layout.pipe_alternatives else (text,))
    )


def _read_forms(
    value: str, forms: tuple[FormText, ...], layout: PrincipalPartLayout
) -> _Reading | PrincipalPartParseFailure:
    """Assign the separated forms to their roles."""
    try:
        used = layout if len(forms) == len(layout.roles) else _three_role_layout(layout)
        parts = []
        for role, form in zip(used.roles, forms, strict=True):
            candidates: tuple[str, ...] = () if form.text in ("", LONE_DASH) else (form.text,)
            if layout.pipe_alternatives and "|" in form.text:
                candidates = tuple(candidate.strip() for candidate in form.text.split("|"))
                if not all(candidates):
                    return _unconfirmed_evidence(
                        SourceExtraction(
                            value,
                            layout.roles,
                            "unsupported",
                            None,
                            rules=(*separator_rules(layout), "reject empty alternative"),
                        )
                    )
            part = _role_value(role, candidates, form.raw, layout, hinted=form.poet)
            parts.append(replace(part, alternatives=form.alternatives, notes=form.notes))
        verb_class = None if used is layout else _verb_class(parts, layout)
        if used is not layout and verb_class is None:
            raise RefusedText("unmarked_omission", _display_value(value) or "")
    except RefusedText as refused:
        return _refusal(refused, value, layout, "principal_parts")
    separated = sorted(
        (item for form in forms for item in form.separated), key=lambda item: (item.position, item.offset)
    )
    hint_rules = tuple(item.rule for item in separated)
    evidence = separated_extraction(
        value, tuple(part.candidates for part in parts), used, tuple(item.hint for item in separated), hint_rules
    )
    return _Reading(tuple(parts), evidence, verb_class, hint_rules)


def _three_role_layout(layout: PrincipalPartLayout) -> PrincipalPartLayout:
    """The layout of a deponent entry, which has no fourth role."""
    separators = layout.separators if len(layout.separators) == 1 else layout.separators[:2]
    return layout.model_copy(update={"roles": layout.roles[:3], "separators": separators, "deponent_layouts": False})


def _verb_class(parts: Sequence[PrincipalPartValue], layout: PrincipalPartLayout) -> VerbClass | None:
    """Propose a class if every form of the three parts fits its pattern completely."""
    forms = {part.role: [_comparison(form, layout) for form in part.forms] for part in parts}
    perfects = [form.split() for form in forms["perfect_1s"]]
    if not all(forms.values()) or not all(
        len(words) == 2 and is_word(words[0]) and words[1] == "sum" for words in perfects
    ):
        return None
    endings: dict[VerbClass, tuple[str, str]] = {"deponent": ("i", "or"), "semi_deponent": ("re", "o")}
    for verb_class, (infinitive, present) in endings.items():
        if all(form.endswith(infinitive) for form in forms["present_infinitive"]) and all(
            form.endswith(present) for form in forms["present_1s"]
        ):
            return verb_class
    return None


def _unconfirmed_evidence(evidence: SourceExtraction) -> PrincipalPartParseFailure:
    return PrincipalPartParseFailure(
        status="unsupported",
        code="unconfirmed_source_evidence",
        assumption="alternatives and hints match explicitly reviewed profile rules",
        message=(
            "Source evidence cannot be assigned safely; review the hint grammar, "
            "role order, or pipe confirmation in the profile."
        ),
        evidence=evidence,
    )


def _read_confirmed_parts(value: str, layout: PrincipalPartLayout) -> _Reading | PrincipalPartParseFailure:
    """Read the field without usage-note rules as v0.5.0 does, but refuse what it could not read and cuts that show."""
    segments = _split_value(value, layout)
    if layout.deponent_layouts and (isinstance(segments, PrincipalPartParseFailure) or len(segments) == 3):
        short = _three_role_layout(layout)
        three = _split_value(value, short)
        if (
            not isinstance(three, PrincipalPartParseFailure)
            and len(three) == 3
            and not _contain_separator(three, layout.separators)
        ):
            reading = _read_segments(value, three, short)
            if isinstance(reading, _Reading) and (verb_class := _verb_class(reading.parts, layout)) is not None:
                return replace(reading, verb_class=verb_class)
    if isinstance(segments, PrincipalPartParseFailure):
        rule = "reject extra slot" if segments.code == "extra_separator" else segments.code
        return replace(
            segments,
            evidence=SourceExtraction(
                value, layout.roles, segments.status, None, rules=(*separator_rules(layout), rule)
            ),
        )

    if len(segments) != len(layout.roles):
        status: ParseFailureStatus = "incomplete" if len(segments) < len(layout.roles) - 1 else "ambiguous"
        code = "too_few_parts" if status == "incomplete" else "unmarked_omission"
        assumption = (
            "the confirmed layout contains enough segments for every required role"
            if status == "incomplete"
            else "each omitted role is explicitly represented by a blank slot or a confirmed shorter layout"
        )
        message = (
            "The principal-parts value does not contain enough segments for the confirmed layout."
            if status == "incomplete"
            else "The principal-parts value omits a role without an explicit blank slot."
        )
        failure = _failure(
            status,
            code,
            assumption,
            message,
            observed_count=len(segments),
            expected_count=len(layout.roles),
        )
        return replace(
            failure,
            evidence=SourceExtraction(
                value, layout.roles, status, None, rules=(*separator_rules(layout), "reject unmarked short layout")
            ),
        )
    return _read_segments(value, segments, layout)


def _read_segments(
    value: str, segments: tuple[str, ...], layout: PrincipalPartLayout
) -> _Reading | PrincipalPartParseFailure:
    evidence = extract_segments(value, segments, layout)
    if evidence.candidates is None:
        return _unconfirmed_evidence(evidence)
    hinted = {hint.position for hint in evidence.hints}
    try:
        parts = tuple(
            _role_value(role, candidates, segment, layout, hinted=position in hinted)
            for position, (role, segment, candidates) in enumerate(
                zip(layout.roles, segments, evidence.candidates, strict=True), start=1
            )
        )
    except RefusedText as refused:
        return _refusal(refused, value, layout, "principal_parts")
    refusal = _cut_markup(value, layout) if _cuts_markup(value, segments, layout) else None
    return _Reading(parts, evidence, refusal=refusal)


def _cuts_markup(value: str, segments: tuple[str, ...], layout: PrincipalPartLayout) -> bool:
    """Whether a separator matched partly inside a tag or a character reference and this changes the visible text."""
    if "<" not in value and "&" not in value:
        return False
    separators = layout.separators * (len(segments) - 1) if len(layout.separators) == 1 else layout.separators
    # Each part is read alone, as for a card. If the parts and separators spell the visible text, no cut shows.
    if _spells(value, [source_html_to_text(segment) for segment in segments], separators):
        return False
    # Hidden markup counts as spaces, so a match that touches it is not the literal separator.
    if _joined(segments, separators) != value:
        return True
    # Any other match is whole if a neutral character in its place leaves the rest of the text as it is.
    shown = source_html_to_text(_SEPARATOR_MARK.join(segments)).split(_SEPARATOR_MARK)
    return len(shown) != len(segments) or not _spells(value, shown, separators)


def _spells(value: str, parts: Sequence[str], separators: Sequence[str]) -> bool:
    """Whether the displayed parts and separators give the visible text of the field, apart from spaces."""
    text = _joined(parts, [source_html_to_text(separator) for separator in separators])
    return "".join(text.split()) == "".join(source_html_to_text(value).split())


def _joined(segments: Sequence[str], separators: Sequence[str]) -> str:
    return "".join(part for pair in zip(segments, (*separators, ""), strict=True) for part in pair)


def _cut_markup(value: str, layout: PrincipalPartLayout) -> PrincipalPartParseFailure:
    failure = _failure(
        "unsupported",
        "separator_mismatch",
        "no configured separator cuts a markup tag or character reference so that the visible text changes",
        "A separator would cut a tag or character reference open and change the visible text. "
        "Replace such a reference with its character, or &nbsp; with a space. "
        "Write the whole separator, including its spaces, outside tags and character references.",
    )
    rules = (*separator_rules(layout), "reject cut markup")
    return replace(failure, evidence=SourceExtraction(value, layout.roles, "unsupported", None, rules=rules))


_REFUSALS: dict[RefusalCode, tuple[ParseFailureStatus, str, str]] = {
    "ambiguous_annotation": (
        "ambiguous",
        "text beside a form matches a rule of usage-notes/1",
        "No usage-note rule recognizes a part of the entry, so it could belong to a form.",
    ),
    "ambiguous_pipe": (
        "ambiguous",
        "a compound pipe stands between two letters",
        "A | that does not stand between two letters is no compound pipe.",
    ),
    "extra_separator": (
        "ambiguous",
        "the confirmed separator occurs only between the confirmed number of roles",
        "The principal-parts value contains more configured separators than the confirmed layout.",
    ),
    "missing_lexical_entry": (
        "incomplete",
        "the lexical-entry value contains a word besides usage notes",
        "The lexical-entry value contains only usage notes.",
    ),
    "too_few_parts": (
        "incomplete",
        "the confirmed layout contains enough segments for every required role",
        "The principal-parts value does not contain enough configured separators.",
    ),
    "unbalanced_parenthetical_note": (
        "unsupported",
        "parenthetical notes have balanced boundaries",
        "A source field contains an unbalanced parenthetical note.",
    ),
    "unmarked_omission": (
        "ambiguous",
        "each omitted role is explicitly represented by a blank slot or a confirmed shorter layout",
        "The principal-parts value omits a role without an explicit blank slot.",
    ),
}


def _refusal(
    refused: RefusedText, value: str, layout: PrincipalPartLayout, field: SourceField
) -> PrincipalPartParseFailure:
    status, assumption, message = _REFUSALS[refused.code]
    return PrincipalPartParseFailure(
        status=status,
        code=refused.code,
        assumption=assumption,
        message=message,
        evidence=SourceExtraction(value, layout.roles, status, None, rules=(*separator_rules(layout), refused.code)),
        fragment=refused.fragment,
        field=field,
    )


def refused_text(failure: PrincipalPartParseFailure, layout: PrincipalPartLayout) -> str:
    """The text that a failure is about, also if the parser itself names none; empty for an empty field."""
    if failure.fragment is not None or failure.evidence is None:
        return failure.fragment or ""
    raw = failure.evidence.raw
    refused = raw
    if failure.code == "extra_separator":
        separators = layout.separators * (len(layout.roles) - 1) if len(layout.separators) == 1 else layout.separators
        masked = mask_parenthetical_notes(source_html_boundary_text(raw))
        refused = (_segment_value(raw, separators, masked) or (raw,))[-1]
    elif failure.code == "unconfirmed_source_evidence" and layout.usage_notes is not None:
        # With usage-note rules, only an empty alternative gets here.
        forms = (form.text for form in read_principal_parts(raw, layout))
        return next(text for text in forms if "|" in text and not all(part.strip() for part in text.split("|")))
    elif failure.code == "unconfirmed_source_evidence":
        segments = _split_value(raw, layout)
        if not isinstance(segments, PrincipalPartParseFailure):
            # Parts are read in order, so the first one that adds a refusal is the refused one.
            refused = next(
                part
                for count, part in enumerate(segments, start=1)
                if extract_segments(raw, segments[:count], layout).candidates is None
            )
    return source_html_to_text(refused)


def _split_value(value: str, layout: PrincipalPartLayout) -> tuple[str, ...] | PrincipalPartParseFailure:
    expected_separator_count = len(layout.roles) - 1
    separators = layout.separators
    try:
        masked = mask_parenthetical_notes(source_html_boundary_text(value))
    except ValueError:
        return _failure(
            "unsupported",
            "unbalanced_parenthetical_note",
            "parenthetical notes have balanced boundaries",
            "The principal-parts value contains an unbalanced parenthetical note.",
        )
    if len(separators) == 1:
        separator = separators[0]
        occurrences = masked.count(separator)
        if occurrences > expected_separator_count:
            return _failure(
                "ambiguous",
                "extra_separator",
                "the confirmed separator occurs only between the confirmed number of roles",
                "The principal-parts value contains more configured separators than the confirmed layout.",
                observed_count=occurrences + 1,
                expected_count=len(layout.roles),
            )
        if occurrences < expected_separator_count - 1:
            if _has_unconfigured_separator(masked, layout):
                return _failure(
                    "unsupported",
                    "separator_mismatch",
                    "the configured separators match the source principal-parts field",
                    "The source principal-parts separators do not match the confirmed layout.",
                    observed_count=occurrences + 1,
                    expected_count=len(layout.roles),
                )
            return _failure(
                "incomplete",
                "too_few_parts",
                "the confirmed layout contains enough segments for every required role",
                "The principal-parts value does not contain enough configured separators.",
                observed_count=occurrences + 1,
                expected_count=len(layout.roles),
            )
        return _segment_value(value, (separator,) * occurrences, masked) or ()

    segments = _segment_value(value, separators, masked)
    if segments is None:
        if _has_unconfigured_separator(masked, layout):
            return _failure(
                "unsupported",
                "separator_mismatch",
                "the configured separators match the source principal-parts field",
                "The source principal-parts separators do not match the confirmed layout.",
                expected_count=len(layout.roles),
            )
        return _failure(
            "incomplete",
            "too_few_parts",
            "the confirmed layout contains every position-specific separator",
            "The principal-parts value is missing a configured separator.",
            expected_count=len(layout.roles),
        )

    if _contain_separator(segments, separators):
        return _failure(
            "ambiguous",
            "extra_separator",
            "the configured separators occur only at the confirmed role boundaries",
            "The principal-parts value contains an additional configured separator.",
            observed_count=len(segments) + 1,
            expected_count=len(layout.roles),
        )
    return segments


def _contain_separator(segments: tuple[str, ...], separators: tuple[str, ...]) -> bool:
    for segment in segments:
        try:
            masked = mask_parenthetical_notes(source_html_boundary_text(segment))
        except ValueError:
            # A separator usually matched inside ``&nbsp;`` or at a masked ``(``. Refuse the note, because its
            # forms could be cut off.
            return True
        if any(separator in masked for separator in separators):
            return True
    return False


def _segment_value(value: str, separators: tuple[str, ...], masked: str) -> tuple[str, ...] | None:
    segments: list[str] = []
    start = 0
    for separator in separators:
        position = masked.find(separator, start)
        if position < 0:
            return None
        segments.append(value[start:position])
        start = position + len(separator)
    return tuple((*segments, value[start:]))


def _has_unconfigured_separator(value: str, layout: PrincipalPartLayout) -> bool:
    known = {*layout.separators, "|"} if layout.compound_pipes else set(layout.separators)
    return any(hint not in known and hint in value for hint in _SEPARATOR_HINTS)


def _display_value(value: str) -> str | None:
    """Normalize source markup to semantic display text exactly once.

    A value that carries no readable text (markup-only, comment-only, or
    encoded-whitespace-only content) has no semantic display and represents an
    omitted role, exactly like an explicit blank slot.
    """

    normalized = source_html_to_text(value)
    return normalized or None


def _failure(
    status: ParseFailureStatus,
    code: str,
    assumption: str,
    message: str,
    *,
    source_identity: str | None = None,
    source_location: str | None = None,
    observed_count: int | None = None,
    expected_count: int | None = None,
) -> PrincipalPartParseFailure:
    return PrincipalPartParseFailure(
        status=status,
        code=code,
        assumption=assumption,
        message=message,
        source_identity=source_identity,
        source_location=source_location,
        observed_count=observed_count,
        expected_count=expected_count,
    )


def _with_source(
    failure: PrincipalPartParseFailure,
    source_identity: str | None,
    source_location: str | None,
) -> PrincipalPartParseFailure:
    return replace(
        failure,
        source_identity=source_identity,
        source_location=source_location,
    )


__all__ = [
    "LONE_DASH",
    "ParseFailureStatus",
    "ParsedPrincipalParts",
    "PrincipalPartParseFailure",
    "PrincipalPartParseResult",
    "PrincipalPartParseSuccess",
    "PrincipalPartValue",
    "VERB_CLASSES",
    "VerbClass",
    "normalize_principal_part_for_comparison",
    "parse_principal_parts",
    "parse_principal_part_value",
    "refused_text",
]
