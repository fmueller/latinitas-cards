"""Cited splits and explanations for regular verbs like ``laudāre``; a suggestion is never an acceptance.

The rule is the one approved in ``docs/v0.5.1-calibration-plan.md``. Lewis & Short says which verbs are regular
and transitive, and Bennett says how their forms are built. Every other verb gets a reason instead.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal

from .claim_review import ClaimKind, Evidence
from .principal_parts import ParsedPrincipalParts, PrincipalPartValue

ANALYZER = "cited-morphology/v1"
VERB_TABLE = Path(__file__).parent / "references" / "lewis-short-verbs.tsv"
# scripts/build-verb-table.py writes this line. It shows damage only and is not evidence: a changed table makes
# the suggestions stale whose own entry has changed.
VERB_TABLE_SHA256 = "fbcea816ed6baa7e5c55cebe105b157874da25a3b0388c630bd9535fa5a985d7"
VERB_COLUMNS = ("entry", "headword", "part_of_speech")
#: What every entry of the table prints as its inflection.
INFLECTION = "āvi, ātum, 1"

_MACRON, _BREVE = "\N{COMBINING MACRON}", "\N{COMBINING BREVE}"
_LIGATURES = {"æ": "ae", "œ": "oe"}
_SAME_LETTER = {"j": "i", "v": "u"}
# The first-conjugation verbs with special forms in Bennett §120, in basic spelling.
# fmt: off
IRREGULAR = frozenset({
    "poto", "crepo", "cubo", "domo", "frico", "mico", "dimico", "explico", "implico", "seco", "sono", "tono", "ueto",
    "iuuo", "lauo", "sto",
})
# fmt: on
# The endings that follow the shared beginning of the four forms, such as ``laud``.
_ENDINGS = {
    "present_infinitive": ("āre",),
    "present_1s": ("ō",),
    "perfect_1s": ("āvī",),
    "perfect_passive_participle": ("ātum", "ātus"),
}
_EXPLANATIONS = {
    "de": {
        "āre": "{stem} ist der Präsensstamm, -re die Endung des Infinitivs.",
        "āvī": "{stem} ist der Stamm, -v- das Perfektzeichen, -ī die Endung der 1. Person Singular.",
        "ātum": "{stem} ist der Stamm, -t- bildet das Partizip, -um ist die Endung im Neutrum Singular.",
        "ātus": "{stem} ist der Stamm, -t- bildet das Partizip, -us ist die Endung im Maskulinum Singular.",
    },
    "en": {
        "āre": "{stem} is the present stem, -re the infinitive ending.",
        "āvī": "{stem} is the stem, -v- marks the perfect, -ī is the first person singular ending.",
        "ātum": "{stem} is the stem, -t- forms the participle, -um is the neuter singular ending.",
        "ātus": "{stem} is the stem, -t- forms the participle, -us is the masculine singular ending.",
    },
}
_SPLITS = {"āre": "-re", "āvī": "-v- | -ī", "ātum": "-t- | -um", "ātus": "-t- | -us"}
_MODEL = (120, "All regular verbs of the First Conjugation follow this model.")
_PARTICIPLE = (119, "By adding -tus (sometimes to the Present Stem, …); as, amā-re, Participle amā-tus.")
#: The sections of Bennett that support each form, with the words that they say.
GRAMMAR = {
    "present_infinitive": (
        (97, "Present Stem, from which are formed … The Present Infinitive"),
        _PARTICIPLE,
        _MODEL,
    ),
    "perfect_1s": ((118, "By adding v (in case of Vowel Stems); as, amāv-ī"), _MODEL),
    "perfect_passive_participle": (_PARTICIPLE, _MODEL),
}

type ReasonCode = Literal[
    "profile_roles",
    "deponent",
    "irregular",
    "missing_form",
    "alternatives",
    "other_pattern",
    "long_marks_missing",
    "long_marks_contradict",
    "not_in_table",
    "reference_unavailable",
    "explanation_language",
    "earlier_decision",
]


class ReferenceUnavailable(RuntimeError):
    """A bundled reference is missing or damaged, which says nothing about a verb."""

    def __init__(self, reference: str) -> None:
        super().__init__(f"the bundled {reference} is missing or damaged")

    @property
    def advice(self) -> str:
        return (
            f"Suggestions cannot be checked, because {self}. Archive nothing until you have reinstalled the package: "
            "your decisions on suggestions then count again."
        )


@dataclass(frozen=True, slots=True)
class Reason:
    """Why a verb, or one kind of statement about it, gets no suggestion."""

    code: ReasonCode
    message: str


@dataclass(frozen=True, slots=True)
class Suggestion:
    value: str
    evidence: tuple[Evidence, ...]


#: Suggestions by the role of their form and the kind of claim.
type Suggestions = dict[tuple[str, ClaimKind], Suggestion]


@dataclass(frozen=True, slots=True)
class CitedMorphology:
    suggestions: Suggestions = field(default_factory=dict)
    reason: Reason | None = None
    # For a verb without suggestions: those of each form that is regular by itself. Another parsing setting
    # may have offered them, so a decision on one still counts, but nobody is asked about them.
    kept: Suggestions = field(default_factory=dict)
    # What a text about this verb can call it, in basic spelling: its forms, and its stem with more letters.
    names: frozenset[str] = frozenset()
    # Set if a damaged reference may hide suggestions of this verb, so that decisions on them look stale.
    unavailable: str | None = None


@dataclass(frozen=True, slots=True)
class Letter:
    """One letter in basic spelling, with the length marks of the character it was written as."""

    basic: str
    written: str
    marks: frozenset[str]


@dataclass(frozen=True, slots=True)
class _Form:
    """A form of the deck, divided into the beginning that all forms share and a regular ending."""

    written: str
    letters: tuple[Letter, ...]
    ending: str
    # In basic spelling.
    beginning: str

    @property
    def stem_letters(self) -> tuple[Letter, ...]:
        return self.letters[: len(self.beginning)]

    @property
    def ending_letters(self) -> tuple[Letter, ...]:
        return self.letters[len(self.beginning) :]

    @property
    def stem(self) -> str:
        """The text before the last sounds of the ending, such as ``laudā`` in ``laudāvī``."""
        return _without_end(self.written, len(self.ending) - 1)


@dataclass(frozen=True, slots=True)
class VerbEntry:
    entry: str
    headword: str
    part_of_speech: str


@dataclass(frozen=True, slots=True)
class VerbTable:
    source: str
    version: str
    entries: Mapping[str, VerbEntry]


def spelled(text: str) -> tuple[Letter, ...] | None:
    """The letters of one word, or None if it holds anything else.

    Case, ``j``/``i``, ``v``/``u``, ligatures, composed accents, and pipes or hyphens inside the word make no
    difference to the basic letters. Every comparison of spellings goes through here.
    """
    letters: list[Letter] = []
    decomposed = unicodedata.normalize("NFD", text.casefold())
    for char in re.sub(rf"(?<=[\w{_MACRON}{_BREVE}])[|-](?=\w)", "", decomposed):
        if char in (_MACRON, _BREVE):
            if not letters:
                return None
            # A mark on a ligature belongs to both of its letters.
            for position in range(-2 if letters[-1].written in _LIGATURES else -1, 0):
                last = letters[position]
                letters[position] = Letter(last.basic, last.written, last.marks | {char})
            continue
        for basic in _LIGATURES.get(char, _SAME_LETTER.get(char, char)):
            if not "a" <= basic <= "z":
                return None
            letters.append(Letter(basic, char, frozenset()))
    return tuple(letters)


def basic_spelling(text: str) -> str:
    """The letters a to z that decide whether two words are spelled alike; empty if it is not one word."""
    return "".join(letter.basic for letter in spelled(text) or ())


@lru_cache(maxsize=2)
def read_verb_table(path: Path) -> VerbTable:
    """The verbs of the bundled table by basic spelling, with the source that its header names."""
    try:
        content = path.read_bytes()
    except OSError as error:
        raise ReferenceUnavailable("verb table") from error
    if hashlib.sha256(content).hexdigest() != VERB_TABLE_SHA256:
        raise ReferenceUnavailable("verb table")
    header: dict[str, str] = {}
    rows: list[VerbEntry] = []
    for line in content.decode("utf-8").splitlines():
        if line.startswith("#"):
            key, _, value = line.removeprefix("#").partition(":")
            header.setdefault(key.strip(), value.strip())
        elif tuple(cells := line.split("\t")) != VERB_COLUMNS:
            rows.append(VerbEntry(*cells))
    return VerbTable(
        f"{header['Source']}#",
        f"1879; Perseus Digital Library; sha256:{header['Source SHA-256']}",
        {basic_spelling(row.headword): row for row in rows},
    )


@lru_cache(maxsize=1)
def _grammar() -> Mapping[str, tuple[Evidence, ...]]:
    """The evidence from Bennett for each form. It binds the cited sections only, not the rest of the book."""
    # ``latin_library`` needs the phrase inputs, which need the review state that uses this module.
    from .latin_library import ProcessingUnavailable, bennett_sections

    sections = sorted({section for cited in GRAMMAR.values() for section, _ in cited})
    try:
        found = dict(zip(sections, bennett_sections(*sections), strict=True))
    except ProcessingUnavailable as error:
        raise ReferenceUnavailable("grammar") from error

    def cite(section: int, words: str) -> Evidence:
        text = found[section].text
        version = f"1918; GITenberg HTML; section-sha256:{hashlib.sha256(text.encode()).hexdigest()}"
        return Evidence(found[section].source, found[section].reference, version, f"§{section}: {words}")

    return {role: tuple(cite(*item) for item in cited) for role, cited in GRAMMAR.items()}


def reference_damaged() -> bool:
    try:
        read_verb_table(VERB_TABLE)
        _grammar()
    except ReferenceUnavailable:
        return True
    return False


def _marked(letters: tuple[Letter, ...]) -> tuple[tuple[str, frozenset[str]], ...]:
    return tuple((letter.basic, letter.marks) for letter in letters)


def _word(text: str) -> tuple[Letter, ...]:
    letters = spelled(text)
    assert letters is not None
    return letters


def _without_end(written: str, count: int) -> str:
    """The word without its last ``count`` letters, pipes and hyphens, in composed characters."""
    letters = re.findall(r"[^\W\d_][\u0300-\u036f]*", unicodedata.normalize("NFD", written))
    return unicodedata.normalize("NFC", "".join(letters[:-count]))


def _divide(role: str, written: str, beginning: str | None = None) -> _Form | None:
    """The form with the ending that a regular verb has in this role, after ``beginning`` if that is known."""
    letters = spelled(written) or ()
    basic = "".join(letter.basic for letter in letters)
    for ending in _ENDINGS[role]:
        own = basic.removesuffix(basic_spelling(ending))
        if own and own != basic and beginning in (None, own):
            return _Form(written, letters, ending, own)
    return None


def _forms(parsed: ParsedPrincipalParts) -> dict[str, PrincipalPartValue] | Reason:
    """The four forms of a verb that may be regular, or why it is not one."""
    present = parsed.by_role.get("present_1s")
    # Without deponent layouts, a deponent is read as a verb whose fourth form is missing.
    if parsed.verb_class is not None or (present and basic_spelling(present.display or "").endswith("or")):
        return Reason("deponent", "Deponent and semi-deponent verbs are not covered.")
    if set(parsed.semantic_roles) != set(_ENDINGS):
        return Reason(
            "profile_roles",
            "Suggestions need a profile with four forms: infinitive, present, perfect and perfect passive participle.",
        )
    parts = {role: parsed.by_role[role] for role in _ENDINGS}
    if any(basic_spelling(form) in IRREGULAR for form in parts["present_1s"].forms):
        shown = parts["present_1s"].display
        return Reason("irregular", f"Bennett §120 lists {shown} among the verbs with special forms.")
    for part in parts.values():
        if part.is_omitted or part.is_lone_dash:
            return Reason("missing_form", "One of the four forms is missing.")
    for part in parts.values():
        if part.unresolved or len(part.forms) != 1 or part.alternatives:
            shown = part.with_kept_parentheses(part.display or "")
            return Reason("alternatives", f"Only verbs with exactly one form for each part are covered, not {shown}.")
    return parts


def cited_morphology(parsed: ParsedPrincipalParts, language_tag: str) -> CitedMorphology:
    """Suggest the splits and explanations of one verb, or say why there are none."""
    texts = _EXPLANATIONS.get(language_tag.lower().split("-")[0])
    forms = _regular_forms(parsed)
    if isinstance(forms, Reason):
        try:
            return CitedMorphology(reason=forms, kept=_kept(parsed, texts))
        except ReferenceUnavailable as error:
            return CitedMorphology(reason=forms, unavailable=error.advice)
    try:
        dictionary = _dictionary(forms["present_1s"])
        if isinstance(dictionary, Reason):
            return CitedMorphology(reason=dictionary)
        suggestions: Suggestions = {}
        for role in GRAMMAR:
            suggestions |= _suggest(role, forms[role], dictionary, texts)
    except ReferenceUnavailable as error:
        unknown = Reason("reference_unavailable", f"No suggestion is possible: {error}.")
        return CitedMorphology(reason=unknown, unavailable=error.advice)
    reason = None
    if texts is None:
        reason = Reason("explanation_language", "Explanations can only be suggested in German and English.")
    return CitedMorphology(suggestions, reason, names=_names(forms.values()))


def _regular_forms(parsed: ParsedPrincipalParts) -> dict[str, _Form] | Reason:
    """The four forms, if they are written like those of ``laudāre``, or the first reason why they are not."""
    parts = _forms(parsed)
    if isinstance(parts, Reason):
        return parts
    forms: dict[str, _Form] = {}
    for role, part in parts.items():
        written = part.display or ""
        if not spelled(written):
            message = f"Only single words of Latin letters, long marks and short marks can be compared, not {written}."
            return Reason("other_pattern", message)
        first = forms.get("present_infinitive")
        form = _divide(role, written, first.beginning if first else None)
        if form is None:
            shared = _without_end(first.written, 3) if first else "-"
            wanted = " or ".join(f"{shared}{ending}" for ending in _ENDINGS[role])
            message = f"Only regular verbs like laudāre, laudō, laudāvī, laudātum are covered: {written}"
            return Reason("other_pattern", f"{message} {'is not' if first else 'does not end in'} {wanted}.")
        forms[role] = form
    return _ending_marks(forms) or forms


def _ending_marks(forms: Mapping[str, _Form]) -> Reason | None:
    """Why the marks of the deck do not fit: those of the endings, and a beginning marked in different ways."""
    wrong = [form for form in forms.values() if not _has_regular_marks(form)]
    if wrong:
        missing = all(
            own.marks <= wanted.marks
            for form in wrong
            for own, wanted in zip(form.ending_letters, _word(form.ending), strict=True)
        )
        # Whole words would show the vowels before the ending as the deck writes them, which can be wrong too.
        written, endings = ", ".join(form.written for form in wrong), ", ".join(f"-{form.ending}" for form in wrong)
        message = (
            f"Long marks {'are missing in' if missing else 'do not fit in'} {written}. Regular endings: {endings}."
        )
        code: ReasonCode = "long_marks_missing" if missing else "long_marks_contradict"
        return Reason(code, f"{message} Check the vowels before the ending too.")
    first = forms["present_infinitive"]
    for form in forms.values():
        if _marked(form.stem_letters) != _marked(first.stem_letters):
            message = "The long or short marks before the ending differ between"
            return Reason("long_marks_contradict", f"{message} {first.written} and {form.written}.")
    return None


def _has_regular_marks(form: _Form) -> bool:
    return _marked(form.ending_letters) == _marked(_word(form.ending))


def _dictionary(form: _Form) -> Evidence | Reason:
    """The dictionary entry of the verb with this form, or why it does not support a suggestion."""
    table = read_verb_table(VERB_TABLE)
    entry = table.entries.get(f"{form.beginning}o")
    if entry is None:
        return Reason(
            "not_in_table",
            f"The verb table does not mark {form.written} as a transitive verb with regular forms. This does not say "
            "that it is intransitive or irregular: its dictionary entry may only be incomplete, written "
            "differently, or share its spelling with another verb.",
        )
    printed = _word(entry.headword)[:-1]
    for own, theirs in zip(form.stem_letters, printed, strict=True):
        if (theirs.marks == {_MACRON} and own.marks != {_MACRON}) or (
            theirs.marks == {_BREVE} and _MACRON in own.marks
        ):
            length = "long" if theirs.marks == {_MACRON} else "short"
            printed_as = f"{entry.headword} with a {length} {theirs.basic}"
            message = f"The dictionary writes {printed_as}, but the deck {form.written}."
            return Reason("long_marks_contradict", message)
    text = f"{entry.headword}, {INFLECTION}, {entry.part_of_speech} (entry {entry.entry})"
    unchecked = [
        letter.written
        for before, letter in zip(("", *(letter.basic for letter in printed)), printed, strict=False)
        if letter.written in "aeiouy" and len(letter.marks) != 1 and before + letter.basic != "qu"
    ]
    if unchecked:
        text += f". Length not checked, because the dictionary does not settle it: {', '.join(unchecked)}"
    return Evidence("Lewis and Short, A Latin Dictionary", f"{table.source}{entry.entry}", table.version, text)


def _suggest(role: str, form: _Form, dictionary: Evidence, texts: Mapping[str, str] | None) -> Suggestions:
    evidence = (dictionary, *_grammar()[role])
    stem = f"{form.stem}-"
    found: Suggestions = {(role, "segmentation"): Suggestion(f"{stem} | {_SPLITS[form.ending]}", evidence)}
    if texts is not None:
        found[role, "explanation"] = Suggestion(texts[form.ending].format(stem=stem), evidence)
    return found


def _kept(parsed: ParsedPrincipalParts, texts: Mapping[str, str] | None) -> Suggestions:
    """The suggestions for each form that fits the rule and the table, whatever the other forms look like."""
    kept: Suggestions = {}
    for part in parsed.parts:
        form = _divide(part.role, part.display or "") if part.role in GRAMMAR else None
        # No setting suggests anything for the verbs of Bennett §120.
        if form is None or not _has_regular_marks(form) or f"{form.beginning}o" in IRREGULAR:
            continue
        dictionary = _dictionary(form)
        if isinstance(dictionary, Evidence):
            kept |= _suggest(part.role, form, dictionary, texts)
    return kept


def _names(forms: Iterable[_Form]) -> frozenset[str]:
    names: set[str] = set()
    for form in forms:
        basic = basic_spelling(form.written)
        names.add(basic)
        names.update(basic[:length] for length in range(len(form.beginning) + 1, len(basic)))
    return frozenset(names)
