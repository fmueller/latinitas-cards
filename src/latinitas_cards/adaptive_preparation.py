"""v4 root preparation: immutable original evidence and `latinitas-cltk-contextual-analysis` v1.

The bound execution-v2 adapter analyzes the exact full phrase once per prepared query; each
constituent is a selected span of that same document, so a backend word counts only where it
aligns exactly to the constituent's characters. An isolated guess is never contextual evidence.
Analyzer readings are shared hypotheses of both stages, never independent support. Protected
expected answers are never copied into the model-visible request. Nothing here dispatches.
"""

from __future__ import annotations

import contextlib
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any, Literal, Self, cast

from pydantic import Field, model_validator

from .acceptance_records import Assertion, Binding, Check, Hash, Record, Text, canonical, decode_json, digest
from .adaptive_recipes import (
    CONTEXTUAL_ANALYSIS,
    RULE_ONLY,
    AdaptiveTask,
    Constituent,
    FeatureOption,
    FormRequest,
    Phrase,
    PhraseClozeRequest,
    PhraseRecognitionRequest,
    PhraseTranslationRequest,
    RegistryItem,
    Sense,
    Span,
    SurfaceOption,
    feature_options,
    surface_options,
)
from .claim_review import Evidence
from .cltk_execution import CLTKAnalysisV2, ComparisonV2, Interval, strip_macrons
from .cltk_library import ComparedReading
from .cltk_resolution import resolve
from .deck_evidence import SourceCell
from .form_additions import FormFacts
from .html_text import source_html_to_text
from .latin_library import AttestedCell, ProcessingUnavailable, attested_paradigms
from .phrase_inputs import EntryV2, Features
from .pipeline_consumers import (
    PHRASE_ORDER,
    FormObjective,
    PhraseObjective,
    Source,
    _cell,
    _entry,
    _form,
    _render_form,
    _render_phrase,
)

RULE_ONLY_REASON = "rule_only_no_model_additions"
REFERENCE_SOLVED = "reference_solved_phrase"
BLANK = "____"
type Kind = Literal["source", "analyzer-hypothesis"]
type Item = tuple[Text, Interval, tuple[ComparedReading, ...], tuple[ComparedReading, ...]]


class ContextualConstituent(Record):
    constituent: Text
    comparison: ComparisonV2


class ContextualAnalysis(Record):
    """Every constituent is a selected span of one exact analyzed document under one configuration."""

    format: Literal["latinitas-cltk-contextual-analysis"] = "latinitas-cltk-contextual-analysis"
    version: Literal[1] = 1
    text: Text
    configuration_sha256: Hash
    constituents: tuple[ContextualConstituent, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def one_document(self) -> Self:
        if len({c.constituent for c in self.constituents}) != len(self.constituents):
            raise ValueError("duplicate constituent")
        if any(
            (c.comparison.exact, c.comparison.configuration_sha256) != (self.text, self.configuration_sha256)
            for c in self.constituents
        ):
            raise ValueError("every constituent is a span of the same analyzed document")
        spans = sorted(c.comparison.selected for c in self.constituents)
        if any(left[1] > right[0] for left, right in zip(spans, spans[1:], strict=False)):
            raise ValueError("constituent spans overlap")
        return self

    def hypothesis(self, text: str, hidden: frozenset[str] = frozenset()) -> Evidence:
        """Model-visible readings, labelled shared analyzer hypotheses; raw tokens and streams stay retained only."""
        constituents = [
            {
                "id": c.constituent,
                "outcome": c.comparison.outcome,
                "observations": [
                    {
                        "variant": o.query.variant,
                        "outcome": o.outcome,
                        "readings": [
                            {
                                "lemma": r.lemma,
                                "pos": r.pos,
                                "features": r.features.model_dump(exclude_none=True),
                                "feature_values": r.feature_values,
                            }
                            for r in o.observed
                        ],
                    }
                    for o in c.comparison.observations
                ],
            }
            for c in self.constituents
            if c.constituent not in hidden
        ]
        projection = {
            "analysis": CONTEXTUAL_ANALYSIS,
            "note": "Shared automatic analyzer hypothesis of the full text; it may be wrong and is not independent "
            "evidence.",
            "text": text,
            "constituents": constituents,
        }
        return Evidence("cltk-analysis", self.reference(), CONTEXTUAL_ANALYSIS, canonical(projection).decode())

    def reference(self) -> str:
        """Outcome-relevant identity: per-dispatch timing and raw streams would change the root on every
        preparation, so resume could never reuse an exact completed stage."""
        return digest(
            (
                self.text,
                self.configuration_sha256,
                [(c.constituent, c.comparison.identity()) for c in self.constituents],
            )
        )


def contextual_analysis(analyzer: CLTKAnalysisV2, text: str, items: Iterable[Item]) -> ContextualAnalysis:
    """Compare each constituent span of the exact text; identical queries are analyzed once by the adapter."""
    return ContextualAnalysis(
        text=text,
        configuration_sha256=analyzer.configuration_sha256,
        constituents=tuple(
            ContextualConstituent(
                constituent=name, comparison=analyzer.compare(text, supplied, attested=attested, selected=span)
            )
            for name, span, supplied, attested in items
        ),
    )


@dataclass(frozen=True)
class Prepared:
    """The immutable root task and the retained analysis it was prepared from."""

    task: AdaptiveTask
    analysis: ContextualAnalysis


def _lemma(source: Source, entry: EntryV2) -> str:
    return source_html_to_text(
        source.records[entry.identity].fields.get(source.deck.fields.lexical_entry_field, "")
    ).strip()


def _cells(entry: EntryV2, lemma: str) -> tuple[AttestedCell, ...]:
    """Pinned attested cells of this exact lexeme; never a suffix-based productive class."""
    try:
        paradigms = attested_paradigms()
    except ProcessingUnavailable as error:
        # Dropping the pinned readings would silently narrow options and comparisons: withhold instead.
        raise ValueError(f"attested_morphology_resource_unavailable: {error}") from error
    return tuple(c for p in paradigms if (p.lemma, p.pos) == (lemma, entry.pos) for c in p.cells)


def _readings(
    entry: EntryV2, lemma: str, surface: str, bound: Features
) -> tuple[tuple[ComparedReading, ...], tuple[ComparedReading, ...]]:
    """Every supplied and attested reading of the exact surface, syncretism included."""

    def readings(group: Iterable[Features]) -> tuple[ComparedReading, ...]:
        return tuple(dict.fromkeys(ComparedReading(lemma=lemma, pos=entry.pos, features=f) for f in group))

    return (
        readings((bound, *(f.features for f in entry.forms if f.text == surface))),
        readings(c.features for c in _cells(entry, lemma) if c.surface == surface),
    )


def _mapping(
    source: Source, entry: EntryV2, texts: Iterable[tuple[tuple[str, ...], str]], *, lemma: bool = True
) -> Evidence:
    record = source.records[entry.identity]
    field = source.deck.fields.lexical_entry_field
    # The lemma is the whole confirmed lexical cell; searching its plain text misses marked-up fields.
    whole = (SourceCell(field=field, start=0, end=len(record.fields.get(field, ""))),) if lemma else ()
    cells = dict.fromkeys((*whole, *(_cell(record, fields, text) for fields, text in texts)))
    selected = [{"field": c.field, "start": c.start, "end": c.end, "text": c.extract(record)} for c in cells]
    return Evidence("confirmed-deck-mapping", source.scope + "/" + entry.identity, "1", canonical(selected).decode())


class Withheld(ValueError):
    """A reason to withhold after CLTK ran; the attempted analysis stays available for retention."""

    def __init__(self, reason: str, analysis: ContextualAnalysis) -> None:
        super().__init__(reason)
        self.analysis = analysis


def _withhold(analysis: ContextualAnalysis, analyzer: CLTKAnalysisV2) -> None:
    """Missing, stale or misaligned analysis withholds before any call; it is never a model fallback."""
    for c in analysis.constituents:
        if c.comparison.outcome == "unavailable":
            raise Withheld(f"cltk_analysis_unavailable: {c.constituent}: {c.comparison.reason}", analysis)
        if not c.comparison.bound_to(analyzer.configuration):
            raise Withheld(
                f"cltk_analysis_unavailable: {c.constituent}: analysis bound to other resources or models", analysis
            )


def _registry(items: Iterable[tuple[Kind, Evidence]]) -> tuple[RegistryItem, ...]:
    unique = dict.fromkeys(items)
    return tuple(RegistryItem(id=f"e{index}", kind=kind, evidence=e) for index, (kind, e) in enumerate(unique, 1))


def prepare(
    source: Source, objective: FormObjective | PhraseObjective, binding: Binding, analyzer: CLTKAnalysisV2
) -> Prepared:
    """The card's `latinitas-adaptive-task` v1 root, or ValueError with the reason to withhold before any call."""
    if not isinstance(analyzer, CLTKAnalysisV2):
        raise ValueError("v4 preparation requires the bound execution-v2 CLTK analyzer")
    if isinstance(objective, FormObjective):
        return _prepare_form(source, objective, binding, analyzer)
    return _prepare_phrase(source, objective, binding, analyzer)


def _prepare_form(source: Source, objective: FormObjective, binding: Binding, analyzer: CLTKAnalysisV2) -> Prepared:
    _render_form(source, objective, binding.language)  # Existing withhold reasons, before any analysis.
    if objective.recipe not in ("form_translation", "ppp_translation") or objective.form is None:
        raise ValueError("rule-only recipe has no model stage")
    entry, sense = _entry(source, objective.entry, objective.sense)
    form = _form(source, entry, objective.form)
    lemma = _lemma(source, entry)
    fields = source.deck.fields
    assert fields.meaning_field is not None  # _entry requires the confirmed meaning mapping.
    supplied, attested = _readings(entry, lemma, form.text, form.features)
    analysis = contextual_analysis(analyzer, form.text, (("form", (0, len(form.text)), supplied, attested),))
    _withhold(analysis, analyzer)
    mapping = _mapping(
        source,
        entry,
        (
            ((fields.meaning_field,), sense.meaning),
            ((fields.lexical_entry_field, fields.principal_parts_field), form.text),
        ),
    )
    supplied_entry = canonical({"entry": entry, "identity": asdict(source.identities[entry.identity])}).decode()
    request = FormRequest(
        format="latinitas-adaptive-request",
        version=1,
        language=binding.language,
        evidence=_registry(
            (
                ("source", mapping),
                ("source", Evidence("unverified-form-entry", source.scope + "/" + entry.identity, "1", supplied_entry)),
                ("analyzer-hypothesis", analysis.hypothesis(form.text)),
            )
        ),
        recipe=objective.recipe,
        form=FormFacts(surface=form.text, features=form.features, source_role=form.source_role),
        sense=Sense(key=sense.key, gloss=sense.meaning),
    )
    return Prepared(_root(binding, analyzer, None, request), analysis)


def _prepare_phrase(source: Source, objective: PhraseObjective, binding: Binding, analyzer: CLTKAnalysisV2) -> Prepared:
    _render_phrase(source, objective, binding.language)  # Existing withhold reasons, before any analysis.
    recipe, target = objective.recipe, objective.target
    pattern = next(p for p in source.data.patterns if p.key == objective.selection.pattern)
    bound = {b.role: b for b in objective.selection.bindings}
    roles = [r for r in PHRASE_ORDER[pattern.family] if r in bound]
    resolved = {r: _entry(source, bound[r].entry, bound[r].sense) for r in roles}
    forms = {r: _form(source, resolved[r][0], bound[r].form) for r in roles}
    text = " ".join([*pattern.function_words, *(forms[r].text for r in roles)])
    spans, position = {}, sum(len(w) + 1 for w in pattern.function_words)
    for role in roles:
        spans[role] = (position, position + len(forms[role].text))
        position = spans[role][1] + 1
    cloze = recipe == "phrase_form_cloze"
    lemmas = {r: _lemma(source, resolved[r][0]) for r in roles}
    readings = {r: _readings(resolved[r][0], lemmas[r], forms[r].text, forms[r].features) for r in roles}
    options: tuple[FeatureOption, ...] = ()
    if recipe == "phrase_recognition":
        assert target is not None
        options = feature_options(r.features for r in (*readings[target][0], *readings[target][1]))
        named = objective.distinction != "analysis"
        values = {getattr(o.features, objective.distinction) if named else canonical(o.features) for o in options}
        if len(values) < 2 or None in values:
            # A single or incomplete attested answer would hand the protected recognition answer to the model.
            raise ValueError("recognition options reveal the target")
    surfaces: tuple[SurfaceOption, ...] = ()
    if cloze:
        assert target is not None
        cue_entry = resolved[target][0]
        surfaces = surface_options(
            (*(f.text for f in cue_entry.forms), *(c.surface for c in _cells(cue_entry, lemmas[target])))
        )
        if len({_key(o.surface) for o in surfaces}) < 2:
            # The only attested surface is the protected answer.
            raise ValueError("cloze options reveal the target")
        if len({unicodedata.normalize("NFC", o.surface) for o in surfaces}) != len(surfaces):
            # Kept exactly as attested, canonically equal spellings would be two identical-looking choices.
            raise ValueError("cloze options differ only in Unicode normalization")
    analysis = contextual_analysis(analyzer, text, ((r, spans[r], *readings[r]) for r in roles))
    _withhold(analysis, analyzer)

    fields = source.deck.fields
    assert fields.meaning_field is not None  # _entry requires the confirmed meaning mapping.
    shown, cue = text, ""
    if cloze:
        assert target is not None
        start, end = spans[target]
        shown = text[:start] + BLANK + text[end:]
        cue = lemmas[target] if forms[target].text not in lemmas[target] else resolved[target][1].meaning
    mappings: list[tuple[Kind, Evidence]] = []
    entries: list[tuple[Kind, Evidence]] = []
    for role in roles:
        entry, sense = resolved[role]
        hidden_surface = cloze and role == target
        blind = recipe == "phrase_recognition" and role == target
        cells: list[tuple[tuple[str, ...], str]] = [((fields.meaning_field,), sense.meaning)]
        if not hidden_surface:
            cells.append(((fields.lexical_entry_field, fields.principal_parts_field), forms[role].text))
        mappings.append(("source", _mapping(source, entry, cells, lemma=not hidden_surface or cue == lemmas[role])))
        # No surface-to-feature table; a recognition target keeps no features or lexical gender.
        item = {
            "role": role,
            "entry": entry.identity,
            "lemma": cue if hidden_surface else lemmas[role],
            "pos": entry.pos,
            "gender": None if blind else entry.gender,
            "sense": {"key": sense.key, "gloss": sense.meaning},
            "surface": BLANK if hidden_surface else forms[role].text,
            "features": None if blind else forms[role].features.model_dump(exclude_none=True),
        }
        scope = source.scope + "/" + entry.identity
        entries.append(("source", Evidence("unverified-phrase-entry", scope, "1", canonical(item).decode())))
    copied = pattern.model_dump(mode="json")
    if recipe == "phrase_recognition" and target is not None:
        del copied["roles"][target]["requires"]
    reference = source.scope + "/" + binding.source_identity
    contexts = objective.reference.contexts if recipe == "phrase_translation" else ()
    hidden = frozenset({target} if cloze and target else ())
    registry = _registry(
        (
            *mappings,
            *entries,
            ("source", Evidence("unverified-phrase-pattern", reference, "1", canonical(copied).decode())),
            *(
                ("source", e)
                for e in objective.reference.evidence
                if contexts and e.source == "constructed-exercise-context"
            ),
            ("analyzer-hypothesis", analysis.hypothesis(shown, hidden)),
        )
    )
    common: dict[str, Any] = {
        "format": "latinitas-adaptive-request",
        "version": 1,
        "language": binding.language,
        "evidence": registry,
    }
    phrase = Phrase(text=shown, family=pattern.family, function_words=pattern.function_words)
    request: PhraseTranslationRequest | PhraseRecognitionRequest | PhraseClozeRequest
    if cloze:
        assert target is not None
        request = PhraseClozeRequest(
            **common,
            recipe="phrase_form_cloze",
            phrase=phrase,
            cue=cue,
            features=forms[target].features,
            options=surfaces,
        )
        if _revealed(forms[target].text, request):
            raise ValueError("cloze target revealed by copied evidence")
    else:
        constituents = tuple(
            Constituent(
                id=role,
                surface=forms[role].text,
                span=Span(start=spans[role][0], end=spans[role][1]),
                lemma=lemmas[role],
                sense=Sense(key=resolved[role][1].key, gloss=resolved[role][1].meaning),
                features=None if role == target else forms[role].features,
            )
            for role in roles
        )
        if recipe == "phrase_translation":
            request = PhraseTranslationRequest(
                **common, recipe=recipe, phrase=phrase, constituents=constituents, contexts=contexts
            )
        else:
            assert target is not None
            request = PhraseRecognitionRequest(
                **common,
                recipe="phrase_recognition",
                phrase=phrase,
                constituents=constituents,
                target=target,
                distinction=cast(
                    Literal["analysis", "case", "number", "gender", "person", "tense", "mood", "voice"],
                    objective.distinction,
                ),
                options=options,
            )
    return Prepared(_root(binding, analyzer, target, request), analysis)


def _root(
    binding: Binding,
    analyzer: CLTKAnalysisV2,
    target: str | None,
    request: FormRequest | PhraseTranslationRequest | PhraseRecognitionRequest | PhraseClozeRequest,
) -> AdaptiveTask:
    return AdaptiveTask(
        format="latinitas-adaptive-task",
        version=1,
        binding=binding,
        analysis_configuration_sha256=analyzer.configuration_sha256,
        target=target,
        request=request,
    )


def _revealed(surface: str, request: PhraseClozeRequest) -> bool:
    """Whether a copied field names the hidden surface: as a casefolded word, or macron-stripped fitting only it."""
    words = _words(request.model_copy(update={"options": ()}).model_dump(mode="json"))
    key = _key(surface)
    bare = strip_macrons(key)
    stripped = [strip_macrons(k) for k in {_key(o.surface) for o in request.options}]
    return key in words or (bare in {strip_macrons(w) for w in words} and stripped.count(bare) == 1)


def _key(surface: str) -> str:
    return unicodedata.normalize("NFC", surface).casefold()


def _words(value: object, *, keys: bool = False) -> set[str]:
    """Casefolded NFC whole words of string values, raw and JSON-decoded; request keys and hex digests excluded.

    Keys of decoded authored JSON are text too, so they are scanned (`keys`).
    """
    if isinstance(value, dict):
        items = (*value.values(), *(value if keys else ()))
        return set().union(*(_words(item, keys=keys) for item in items))
    if isinstance(value, list):
        return set().union(*(_words(item, keys=keys) for item in value))
    if not isinstance(value, str):
        return set()
    decoded: set[str] = set()
    if value.startswith(("{", "[")):
        # Escapes glue letters onto words in the raw text; the raw text still keeps object keys.
        with contextlib.suppress(ValueError, RecursionError):
            decoded = _words(decode_json(value), keys=True)
    # Digests and hex source scopes are code-owned identifiers, not words.
    text = re.sub(r"[0-9a-f]{32,}", " ", unicodedata.normalize("NFC", value)).casefold()
    letters = "".join(c if c.isalpha() or unicodedata.category(c).startswith("M") else " " for c in text)
    return decoded | set(letters.split())


def zero_call(
    recipe: str,
    assertions: tuple[Assertion, ...],
    checks: tuple[Check, ...],
    analysis: ContextualAnalysis | None,
    analyzer: CLTKAnalysisV2 | None,
) -> str | None:
    """The frozen zero-call reason, or None when both model stages run; still subject to the disabled policy.

    A phrase skips only when every displayed assertion meets the execution-v2 independent-authority
    predicate from pinned references or rules on every constituent comparison. Its own authored
    reference and any model output are the claims under test, never that proof. An unavailable or
    unbound analysis never skips.
    """
    if recipe in RULE_ONLY:
        return RULE_ONLY_REASON
    if not recipe.startswith("phrase_") or analysis is None or analyzer is None or not assertions:
        return None
    try:
        _withhold(analysis, analyzer)
    except ValueError:
        return None
    checker = analyzer.configuration.checker_sha256
    statuses = {resolve(c.comparison, assertions, checks, checker).status for c in analysis.constituents}
    return REFERENCE_SOLVED if statuses <= {"reference-resolved", "independently-supported"} else None
