"""Route source notes by configured class evidence and read noun and adjective entries.

The form of a word never decides its class. An entry gives only the forms it spells out: a missing
or abbreviated form refuses the whole note, because completing it would invent a form.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from .principal_parts import normalize_principal_part_for_comparison
from .profile import NominalSettings, PrincipalPartLayout
from .source_extraction import SourceExtraction
from .sources import CanonicalSourceRecord
from .usage_notes import RefusedText, SourceText, is_word, read_nominal_forms, refused_pipe, touches_letter

type NominalClass = Literal["noun", "adjective"]
type WordClass = Literal["noun", "adjective", "verb"]
type RoutingCode = Literal["word_class_missing", "word_class_conflict"]

NOMINAL_ROLES = (
    "nominative_singular",
    "genitive_singular",
    "gender",
    "nominative_plural",
    "genitive_plural",
    "masculine",
    "feminine",
    "neuter",
    "masculine_feminine",
    "all_genders",
)

# The labels that a pair of forms can have. A plural-only noun has its mark, so it is never read as another pair.
_PAIRS: Mapping[NominalClass, tuple[tuple[str, str], ...]] = {
    "noun": (("nominative_singular", "genitive_singular"), ("nominative_singular", "nominative_plural")),
    "adjective": (
        ("masculine_feminine", "neuter"),
        ("masculine_feminine", "genitive_singular"),
        ("neuter", "genitive_singular"),
        ("all_genders", "genitive_singular"),
    ),
}

# The only noun that is known by its word: no ending rule can tell this genitive from an ablative such as manū.
_IESUS = ("iesus", "iesu", "m.")

_RULES = "nominal-forms/1"
_PLURAL_ONLY = re.compile(r"\(\s*Pl\.\s*\)")
_GENITIVE_PLURAL = re.compile(r"\(\s*Gen\.\s*Pl\.\s+(?P<word>[^\s(),]+)\s*\)")
_GENDER = re.compile(r"(?:(?P<form>.*) )?(?P<gender>[mfnc]\.)")
_BARE_ENDINGS = frozenset(
    ("ae", "i", "is", "us", "ei", "um", "arum", "orum", "ium", "uum", "erum", "a", "e")
    + ("oris", "onis", "inis", "eris", "etis", "atis", "itis", "utis", "tis")
)


class RefusedEntry(ValueError):
    """The entry fits no approved row; ``fragment`` is the text that the refusal is about."""

    def __init__(self, code: str, fragment: str) -> None:
        super().__init__(code)
        self.code = code
        self.fragment = fragment


@dataclass(frozen=True, slots=True)
class ClassEvidence:
    """The word class of one source note, or why it has none, with the evidence in words."""

    basis: str
    word_class: WordClass | None = None
    code: RoutingCode | None = None


@dataclass(frozen=True, slots=True)
class NominalEntry:
    """The roles of one entry in reading order; every form is spelled out in the source."""

    word_class: NominalClass
    by_role: Mapping[str, str]
    evidence: SourceExtraction

    @property
    def lemma(self) -> str:
        return next(iter(self.by_role.values()))

    def dictionary_form(self, shown: Mapping[str, str]) -> str:
        """The entry as a dictionary writes it, with ``shown`` in place of each role's text."""
        if self.word_class == "adjective":
            return ", ".join(shown[role] for role in self.by_role)
        first, second = tuple(self.by_role)[:2]
        text = f"{shown[first]}, {shown[second]} {shown['gender']}"
        if first == "nominative_plural":
            return f"{text} (Pl.)"
        return f"{text} (Gen. Pl. {shown['genitive_plural']})" if "genitive_plural" in self.by_role else text


def route(record: CanonicalSourceRecord, settings: NominalSettings) -> ClassEvidence:
    """Decide the word class from the configured tags or field only."""
    source = settings.class_source
    lists: tuple[tuple[WordClass, tuple[str, ...]], ...] = (
        ("noun", source.noun),
        ("adjective", source.adjective),
        ("verb", source.verb),
    )
    present = record.source_tags if source.field is None else (record.fields.get(source.field, "").strip(),)
    matches = [(name, value) for name, values in lists for value in values if value in present]
    if not matches:
        return ClassEvidence(
            "no configured class tag" if source.field is None else f"no configured class value in field {source.field}",
            code="word_class_missing",
        )
    named = ", ".join(value for _, value in matches)
    place = f"source tag{'s' * (len(matches) > 1)}" if source.field is None else f"field {source.field}:"
    basis = f"{place} {named}"
    if len({name for name, _ in matches}) > 1:
        return ClassEvidence(basis, code="word_class_conflict")
    return ClassEvidence(basis, matches[0][0])


def read_nominal_entry(raw: str, word_class: NominalClass, layout: PrincipalPartLayout) -> NominalEntry:
    """Read one principal-parts field as a noun or an adjective, or raise ``RefusedEntry``."""
    if not raw.strip():
        raise RefusedEntry("missing_principal_parts", "")
    whole = text = SourceText.read(raw)
    plural_only = False
    genitive_plural: str | None = None
    if word_class == "noun":
        text, found = _set_aside(text, _PLURAL_ONLY)
        plural_only = found is not None
        text, found = _set_aside(text, _GENITIVE_PLURAL)
        genitive_plural = None if found is None else found["word"]
    separate = layout.usage_notes is not None
    try:
        pieces = read_nominal_forms(text, usage_notes=separate, compound_pipes=layout.compound_pipes)
    except RefusedText as refused:
        if separate:
            raise RefusedEntry(refused.code, refused.fragment) from refused
        raise RefusedEntry("nominal_form_mismatch", whole.text) from refused
    forms = [piece.text for piece in pieces]
    gender: str | None = None
    if word_class == "noun" and (ending := _GENDER.fullmatch(forms[-1])) is not None:
        gender = ending["gender"]
        forms[-1] = ending["form"] or ""
    spelled = forms if genitive_plural is None else [*forms, genitive_plural]
    _refuse_abbreviations(spelled)
    for form in spelled:
        if layout.compound_pipes and refused_pipe(form):
            raise RefusedEntry("ambiguous_pipe", form)
        if not is_word(form) or ("|" in form and not layout.compound_pipes):
            raise RefusedEntry("nominal_form_mismatch", whole.text)
    roles = _adjective_roles(forms) if word_class == "adjective" else _noun_roles(forms, gender, plural_only)
    if roles is None:
        ambiguous = word_class == "adjective" and len(forms) in (2, 3)
        raise RefusedEntry("ambiguous_termination" if ambiguous else "nominal_form_mismatch", whole.text)
    by_role = dict(zip(roles, forms, strict=True))
    if word_class == "noun":
        if gender is None or (
            genitive_plural is not None and (plural_only or not _comparable(genitive_plural).endswith("um"))
        ):
            raise RefusedEntry("nominal_form_mismatch", whole.text)
        by_role["gender"] = gender
        if genitive_plural is not None:
            by_role["genitive_plural"] = genitive_plural
    separated = sorted((item for piece in pieces for item in piece.separated), key=lambda i: (i.position, i.offset))
    evidence = SourceExtraction(
        raw,
        tuple(by_role),
        "supported",
        tuple((form,) for form in by_role.values()),
        tuple(item.hint for item in separated),
        (f"{_RULES}:{word_class}", *(item.rule for item in separated)),
    )
    return NominalEntry(word_class, by_role, evidence)


def class_of(evidence: SourceExtraction) -> NominalClass:
    """The word class under which an entry was read."""
    return "noun" if evidence.rules[0] == f"{_RULES}:noun" else "adjective"


def other_labels(entry: NominalEntry) -> Iterator[NominalEntry]:
    """The entry with every other pair of labels that another version may have given its two forms."""
    roles, pairs = tuple(entry.by_role), _PAIRS[entry.word_class]
    if roles[:2] not in pairs:
        return
    for pair in pairs:
        if pair != roles[:2]:
            by_role = dict(zip((*pair, *roles[2:]), entry.by_role.values(), strict=True))
            yield replace(entry, by_role=by_role, evidence=replace(entry.evidence, roles=tuple(by_role)))


def _set_aside(text: SourceText, mark: re.Pattern[str]) -> tuple[SourceText, re.Match[str] | None]:
    """Remove the first such note; a second one, or one that touches a letter, is left to be refused."""
    found = mark.search(text.text)
    if found is None or touches_letter(text.text, *found.span()):
        return text, None
    return text.without(*found.span()), found


def _refuse_abbreviations(forms: list[str]) -> None:
    """Refuse endings without their stem before any other rule about forms."""
    start = _comparable(forms[0])[:2]
    for form in (form.split()[0] for form in forms[1:] if form):
        text = _comparable(form)
        if text.startswith("-") or not text.startswith(start) or text in _BARE_ENDINGS:
            raise RefusedEntry("abbreviated_form", form)


def _noun_roles(forms: list[str], gender: str | None, plural_only: bool) -> tuple[str, ...] | None:
    if len(forms) != 2:
        return None
    first, second = (_comparable(form) for form in forms)
    if plural_only:
        return ("nominative_plural", "genitive_plural") if second.endswith("um") else None
    if (first.replace("j", "i"), second.replace("j", "i"), gender) == _IESUS:
        return "nominative_singular", "genitive_singular"
    # A dative or ablative plural, which has no role: castra, castrīs and dux, ducibus. A neuter in -i has -is
    # in the genitive: sināpi, sināpis.
    written = _with_macrons(forms[1])
    plurals = ("a", "ae", "us", "um") if gender == "n." else ("a", "ae", "us", "um", "i")
    if (
        (written.endswith("īs") and written != _with_macrons(forms[0]))
        or any(_share_stem((first, second), (ending, "is")) for ending in plurals)
        or (second.endswith("bus") and not first.endswith("bus"))
    ):
        return None
    if (
        second.endswith(("ae", "is", "us"))
        # After another first form, -i is a dative: rēx, rēgī.
        or (second.endswith("i") and first.endswith(("us", "um", "r", "os", "on", "om", "es")))
        or (first.endswith("e") and second.endswith("es"))
    ):
        return "nominative_singular", "genitive_singular"
    plural = (
        (second.endswith("a") and gender == "n.")
        # Another masculine in -a is a Greek accusative: āēr, āera.
        or (gender == "m." and _share_stem((first, second), ("us", "a")))
        or (second.endswith("es") and gender in ("m.", "f.", "c."))
    )
    return ("nominative_singular", "nominative_plural") if plural and first != second else None


def _adjective_roles(forms: list[str]) -> tuple[str, ...] | None:
    texts = [_comparable(form) for form in forms]
    if len(texts) == 3:
        first = texts[0]
        regular = _share_stem(texts, ("us", "a", "um")) or _share_stem(texts, ("i", "ae", "a"))
        # The stem of the other two forms may drop the e: miser, misera and pulcher, pulchra.
        if regular or (
            first.endswith("er")
            and any(
                texts[1:] in ([f"{stem}a", f"{stem}um"], [f"{stem}is", f"{stem}e"])
                for stem in (first, f"{first[:-2]}r")
            )
        ):
            return "masculine", "feminine", "neuter"
    if len(texts) == 2 and not _with_macrons(forms[1]).endswith("īs"):
        # j counts as i in comparatives: major, majus.
        first, second = texts = [re.sub(r"j(?=(?:or|us|oris)$)", "i", text) for text in texts]
        if first.endswith(("ior", "ius")) or first in ("minor", "minus"):
            stem = first[:-2]
            gender = "masculine_feminine" if first.endswith("or") else "neuter"
            if second == f"{stem}oris":
                return gender, "genitive_singular"
            if gender == "masculine_feminine" and second == f"{stem}us":
                return gender, "neuter"
            return None
        if any(_share_stem(texts, endings) for endings in (("is", "e"), ("es", "ia"), ("es", "a"))):
            return "masculine_feminine", "neuter"
        if _share_stem(texts, ("e", "is")):
            return "neuter", "genitive_singular"
        if (
            second.endswith("is")
            and not first.endswith(("a", "e", "i", "o", "u", "y", "er", "is"))
            and first != "plus"
            and not any(_share_stem(texts, (ending, "is")) for ending in ("es", "us", "um"))
        ):
            return "all_genders", "genitive_singular"
    return None


def _share_stem(texts: Sequence[str], endings: Sequence[str]) -> bool:
    """Whether the forms have these endings and are equal without them."""
    pairs = tuple(zip(texts, endings, strict=True))
    return all(text.endswith(ending) for text, ending in pairs) and (
        len({text.removesuffix(ending) for text, ending in pairs}) == 1
    )


def _with_macrons(form: str) -> str:
    return unicodedata.normalize("NFC", form.replace("|", "")).casefold()


def _comparable(form: str) -> str:
    return normalize_principal_part_for_comparison(form.replace("|", "")).replace("æ", "ae")


__all__ = [
    "ClassEvidence",
    "NOMINAL_ROLES",
    "NominalClass",
    "NominalEntry",
    "RefusedEntry",
    "WordClass",
    "class_of",
    "other_labels",
    "read_nominal_entry",
    "route",
]
