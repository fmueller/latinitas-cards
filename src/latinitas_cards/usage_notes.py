"""The closed rule set ``usage-notes/1``: separate recognized usage text from Latin forms.

The rules never guess. Text that no rule recognizes refuses the whole entry and is
named, because cutting a real form would be worse than skipping a note. Everything
that is separated keeps its raw source text and the name of the rule.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from .html_text import source_html_readable_spans
from .profile import PrincipalPartLayout
from .source_extraction import SourceHint, mask_parenthetical_notes

type SourceField = Literal["lexical", "principal_parts"]
type RefusalCode = Literal[
    "ambiguous_annotation",
    "ambiguous_pipe",
    "extra_separator",
    "missing_lexical_entry",
    "too_few_parts",
    "unbalanced_parenthetical_note",
    "unmarked_omission",
]

POET_LINE = "poet."
POET_RULE = "confirmed trailing poet. hint"

_MARKS = r"\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff\ufe20-\ufe2f"
_LETTER = rf"[^\W\d_][{_MARKS}]*"
_WORD = rf"{_LETTER}(?:[|'’-]?{_LETTER})*"
_MARKER = r"(?:\+ (?:Dat\.|Abl\.|Akk\.|Gen\.|AcI|Konj\.|Inf\.)|mit (?:Dat\.|Abl\.|Akk\.|Gen\.))"
_EQUATION = rf"{_WORD}(?:, {_WORD})?(?: {_MARKER})? = \S.*"
_EQUATION_LINE = re.compile(_EQUATION)
# ``ausus sum = ...`` must not be cut apart, so an inline equation cannot start with a form of esse.
_INLINE_EQUATION = re.compile(rf"(?:{_WORD}|-)( )(?!(?i:sum|est|esse)[ ,]){_EQUATION}")
_MARKER_LINE = re.compile(_MARKER)
_TRAILING_MARKER = re.compile(rf"(?:^| )({_MARKER})$")
_ANY_MARKER = re.compile(rf"(?:^|(?<=[\s(])){_MARKER}", re.MULTILINE)
_ONE_WORD = re.compile(_WORD)
_FINITE_HINT = re.compile(rf"{_WORD} - {_WORD}")
_COMPOUND_PIPE = re.compile(rf"{_LETTER}\|(?={_LETTER})")
_ABBREVIATIONS = frozenset({"Perf.", "Präs.", "Sg.", "Pl.", "m.", "f.", "n.", "c."})


class RefusedText(ValueError):
    """The entry cannot be separated safely; ``fragment`` is the text that no rule covers."""

    def __init__(self, code: RefusalCode, fragment: str) -> None:
        super().__init__(code)
        self.code = code
        self.fragment = fragment


@dataclass(frozen=True, slots=True)
class SourceText:
    """Readable text whose characters still know their raw source offsets."""

    raw: str
    chars: tuple[tuple[str, int, int], ...]

    @classmethod
    def read(cls, raw: str) -> SourceText:
        return cls._normalized(raw, source_html_readable_spans(raw))

    @classmethod
    def _normalized(cls, raw: str, chars: Iterable[tuple[str, int, int]]) -> SourceText:
        """Trim lines, drop empty ones and join each run of spaces, like ``source_html_to_text``."""
        result: list[tuple[str, int, int]] = []
        for char, start, end in chars:
            if not char.isspace():
                result.append((char, start, end))
            elif char == "\n":
                while result and result[-1][0].isspace():
                    result.pop()
                if result:
                    result.append((char, start, end))
            elif result and not result[-1][0].isspace():
                result.append((" ", start, end))
        while result and result[-1][0].isspace():
            result.pop()
        return cls(raw, tuple(result))

    @property
    def text(self) -> str:
        return "".join(char for char, _, _ in self.chars)

    @property
    def offset(self) -> int:
        return self.chars[0][1] if self.chars else 0

    @property
    def source(self) -> str:
        """The raw source text from the first to the last character."""
        return self.raw[self.offset : self.chars[-1][2]] if self.chars else ""

    def part(self, start: int, end: int | None = None) -> SourceText:
        return self._normalized(self.raw, self.chars[start:end])

    def without(self, start: int, end: int) -> SourceText:
        gap = (" ", self.chars[start][1], self.chars[start][1])
        return self._normalized(self.raw, (*self.chars[:start], gap, *self.chars[end:]))

    def lines(self) -> list[tuple[int, int]]:
        """Start and end of every line."""
        breaks = [index for index, (char, _, _) in enumerate(self.chars) if char == "\n"]
        return list(zip([0, *(index + 1 for index in breaks)], [*breaks, len(self.chars)], strict=True))

    def separable(self) -> str:
        """The text with everything blanked that cannot separate roles: parentheses and character references."""
        result = []
        for char, (source, start, end) in zip(_outside_parentheses(self.text), self.chars, strict=True):
            if char.isspace():
                result.append(" ")
            else:
                result.append(char if self.raw[start:end] == source else "\0")
        return "".join(result)


@dataclass(frozen=True, slots=True)
class Separated:
    """One piece of separated text, sortable by its place in the source."""

    position: int
    offset: int
    rule: str
    hint: SourceHint


@dataclass(frozen=True, slots=True)
class FormText:
    """One lexical entry or role after separation. Alternatives and notes are kept parentheses."""

    text: str
    raw: str
    alternatives: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    separated: tuple[Separated, ...] = ()
    poet: bool = False


def contains_usage_note(text: str, separators: Iterable[str]) -> bool:
    """Whether readable text holds a marker, an equation or a lone ``-``, so that setup asks about the rules."""
    if _ANY_MARKER.search(text) or any(_EQUATION_LINE.search(line) for line in text.split("\n")):
        return True
    pieces = re.split("|".join(["\n", *(re.escape(separator.strip()) for separator in separators)]), text)
    return any(piece.strip() == "-" for piece in pieces)


def refused_pipe(text: str) -> bool:
    """Whether a ``|`` outside parentheses stands anywhere but between two letters."""
    try:
        visible = mask_parenthetical_notes(text)
    except ValueError:
        visible = text
    return visible.count("|") != len(_COMPOUND_PIPE.findall(visible))


def _outside_parentheses(text: str) -> str:
    try:
        return mask_parenthetical_notes(text)
    except ValueError as error:
        raise RefusedText("unbalanced_parenthetical_note", text) from error


def _separated(piece: SourceText, position: int, rule: str) -> Separated:
    return Separated(position, piece.offset, f"usage-notes/1:{rule}", SourceHint(position, piece.source, piece.text))


def _split(text: SourceText, layout: PrincipalPartLayout) -> list[tuple[int, int]]:
    """Find at most one part per role at the confirmed separators."""
    separable = _padded(text)
    single = len(layout.separators) == 1
    parts: list[tuple[int, int]] = []
    start = 1
    for separator in layout.separators * (len(layout.roles) - 1) if single else layout.separators:
        found = _separator_pattern(separator).search(separable, start)
        if found is None:
            break
        parts.append((start - 1, found.start() - 1))
        start = found.end()
    return [*parts, (start - 1, len(text.chars))]


def _padded(text: SourceText) -> str:
    # The text is trimmed, but `` — `` also separates an empty first or last part.
    return f" {text.separable()} "


def _separator_pattern(separator: str) -> re.Pattern[str]:
    # A space at the edge is shared with the next separator, because ``a —  — c`` has an empty part.
    core = " ".join(separator.split())
    before = "(?<= )" if separator[0].isspace() else ""
    after = "(?= )" if separator[-1].isspace() else ""
    return re.compile(before + re.escape(core) + after)


def _drop_equation_lines(
    text: SourceText, position: int, layout: PrincipalPartLayout | None
) -> tuple[SourceText, list[SourceText]]:
    """Remove every later line that is a complete equation, unless it could hold the form of an empty part."""
    kept = text
    equations: list[SourceText] = []
    index = 1
    while index < len(lines := kept.lines()):
        start, end = lines[index]
        line, before = kept.part(start, end), kept.part(0, start)
        if _EQUATION_LINE.fullmatch(line.text) and _ends_with_form(before, position, layout):
            equations.append(line)
            kept = kept.without(start, end)
        else:
            index += 1
    return kept, equations


def _ends_with_form(before: SourceText, position: int, layout: PrincipalPartLayout | None) -> bool:
    try:
        if layout is not None:
            before = before.part(*_split(before, layout)[-1])
        return bool(_strip_annotations(before, position)[0].text)
    except RefusedText as refused:
        # An open parenthesis reaches into the line. Other refusals keep their own reason.
        return refused.code != "unbalanced_parenthetical_note"


def touches_letter(text: str, start: int, end: int) -> bool:
    neighbours = text[max(start - 1, 0) : start] + text[end : end + 1]
    return any(char.isalpha() or unicodedata.combining(char) for char in neighbours)


def _strip_annotations(
    part: SourceText, position: int, *, compound: bool = False, poet: bool = False
) -> tuple[SourceText, FormText]:
    """Classify the parentheses of one part and remove its markers, in the order of the contract."""
    whole = part.text
    _outside_parentheses(whole)
    parentheses = [match.span() for match in re.finditer(r"\([^()]*\)", whole)]
    if whole.count("(") != len(parentheses) or any(touches_letter(whole, *span) for span in parentheses):
        raise RefusedText("ambiguous_annotation", whole)
    separated: list[Separated] = []
    alternatives: list[str] = []
    notes: list[str] = []
    for start, end in parentheses:
        text = whole[start + 1 : end - 1].strip()
        piece = part.part(start, end)
        if _MARKER_LINE.fullmatch(text):
            separated.append(_separated(piece, position, "marker"))
        elif position == 0 and _FINITE_HINT.fullmatch(text):
            separated.append(_separated(piece, position, "finite-hint"))
        elif unicodedata.normalize("NFC", text) in _ABBREVIATIONS:
            notes.append(text)
        elif _is_latin_word(text, compound=compound):
            alternatives.append(text)
        else:
            raise RefusedText("ambiguous_annotation", piece.text)
    rest = part
    for start, end in reversed(parentheses):
        rest = rest.without(start, end)
    has_poet = False
    if poet:
        for start, end in rest.lines()[1:]:
            if (piece := rest.part(start, end)).text == POET_LINE:
                separated.append(
                    Separated(position, piece.offset, POET_RULE, SourceHint(position, piece.source, piece.text))
                )
                rest, has_poet = rest.without(start, end), True
                break
    while (span := _marker_span(rest)) is not None:
        separated.append(_separated(rest.part(*span), position, "marker"))
        rest = rest.without(*span)
    form = FormText(rest.text, part.source, tuple(alternatives), tuple(notes), tuple(separated), has_poet)
    return rest, form


def is_word(text: str) -> bool:
    """Whether ``text`` is letters only, with single ``|``, ``-`` or apostrophes between letters."""
    return _ONE_WORD.fullmatch(text) is not None


def _is_latin_word(text: str, *, compound: bool) -> bool:
    """A macron or a confirmed compound pipe is the only sign that tells Latin from a German remark."""
    if not is_word(text):
        return False
    decomposed = unicodedata.normalize("NFD", text)
    macron = re.search(rf"[aeiouyæœ](?:(?!\u0304)[{_MARKS}])*\u0304", decomposed, re.IGNORECASE)
    return macron is not None or (compound and "|" in text)


def _marker_span(text: SourceText) -> tuple[int, int] | None:
    lines = text.lines()
    for start, end in lines:
        if _MARKER_LINE.fullmatch(text.part(start, end).text):
            return start, end
    start, end = lines[-1]
    trailing = _TRAILING_MARKER.search(text.part(start, end).text)
    return None if trailing is None else (start + trailing.start(1), end)


def _read_form(
    part: SourceText, position: int, layout: PrincipalPartLayout, equations: Iterable[SourceText] = ()
) -> FormText:
    poet = layout.trailing_poet_hint and position == 3 and layout.roles[2] == "perfect_1s"
    rest, form = _strip_annotations(part, position, compound=layout.compound_pipes, poet=poet)
    lines = [rest.part(*span).text for span in rest.lines()]
    if len(lines) > 1:
        raise RefusedText("ambiguous_annotation", lines[1])
    if (
        any(sign in form.text for sign in "+=")
        or any(word.strip(".,;:").casefold() == "mit" for word in form.text.split())
        or (form.text not in ("", "-") and not any(char.isalpha() for char in form.text))
    ):
        raise RefusedText("ambiguous_annotation", form.text)
    if (form.alternatives or form.notes) and (form.text == "-" or (not form.text and position > 0)):
        raise RefusedText("ambiguous_annotation", part.text)
    found = [*form.separated, *(_separated(line, position, "equation") for line in equations)]
    return FormText(form.text, form.raw, form.alternatives, form.notes, tuple(found), form.poet)


def read_lexical_entry(raw: str, layout: PrincipalPartLayout) -> FormText:
    """Separate usage text from the lexical field; there it belongs to position 0."""
    whole = SourceText.read(raw)
    text, equations = _drop_equation_lines(whole, 0, None)
    form = _read_form(text, 0, layout, equations)
    if not form.text:
        raise RefusedText("missing_lexical_entry", whole.text)
    if layout.compound_pipes and refused_pipe(form.text):
        raise RefusedText("ambiguous_pipe", form.text)
    return form


def read_principal_parts(raw: str, layout: PrincipalPartLayout) -> tuple[FormText, ...]:
    """Split the principal-parts field and separate usage text from every role."""
    whole = SourceText.read(raw)
    text, equations = _drop_equation_lines(whole, 1, layout)
    roles = len(layout.roles)
    spans = _split(text, layout)
    pieces = [text.part(*span) for span in spans]
    last = pieces[-1]
    complete = len(pieces) == roles or (layout.deponent_layouts and len(pieces) == 3)
    extra = [_contains_separator(piece, layout) for piece in pieces] if complete else [False]
    equals = next((line for piece in pieces if (line := _line_with_equals(piece)) is not None), None)
    if any(extra) or equals is not None:
        inline = None if any(extra[:-1]) else _INLINE_EQUATION.fullmatch(last.text)
        if inline is None:
            if any(extra) and len(pieces) == roles:
                raise RefusedText("extra_separator", last.text)
            if equals is not None:
                raise RefusedText("ambiguous_annotation", equals)
            raise RefusedText("unmarked_omission", whole.text)
        equations.append(last.part(inline.end(1)))
        pieces[-1] = last.part(0, inline.start(1))
    if len(pieces) < roles - 1:
        raise RefusedText("too_few_parts", whole.text)
    if not complete:
        raise RefusedText("unmarked_omission", whole.text)
    return tuple(
        _read_form(piece, position, layout, equations if position == len(pieces) else ())
        for position, piece in enumerate(pieces, start=1)
    )


def read_nominal_forms(text: SourceText, *, usage_notes: bool, compound_pipes: bool) -> tuple[FormText, ...]:
    """Split a noun or adjective entry at its commas and separate its markers and equation lines, if asked to."""
    roles = tuple(f"form_{number}" for number in range(text.text.count(",") + 2))
    layout = PrincipalPartLayout(roles=roles, separators=(",",), compound_pipes=compound_pipes)
    equations: list[SourceText] = []
    if usage_notes:
        text, equations = _drop_equation_lines(text, 1, layout)
    pieces = [text.part(*span) for span in _split(text, layout)]
    if not usage_notes:
        return tuple(FormText(piece.text, piece.source) for piece in pieces)
    forms = tuple(
        _read_form(piece, position, layout, equations if position == len(pieces) else ())
        for position, piece in enumerate(pieces, start=1)
    )
    # A verb keeps these on the back of a card; on a noun or adjective they could change what a form is.
    for form in forms:
        for kept in (*form.alternatives, *form.notes):
            raise RefusedText("ambiguous_annotation", f"({kept})")
    return forms


def _contains_separator(piece: SourceText, layout: PrincipalPartLayout) -> bool:
    return any(_separator_pattern(separator).search(_padded(piece)) for separator in layout.separators)


def _line_with_equals(piece: SourceText) -> str | None:
    index = _outside_parentheses(piece.text).find("=")
    return next((piece.part(*line).text for line in piece.lines() if line[0] <= index < line[1]), None)
