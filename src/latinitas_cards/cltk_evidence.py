"""Bind exact production cues and targets to the finite CLTK comparison."""

from __future__ import annotations

from .acceptance_records import decode_json
from .cltk_execution import CLTKAnalysisV2, ComparisonV2
from .cltk_library import BoundComparison, CLTKLatinLibrary, ComparedReading
from .html_text import source_html_to_text
from .latin_library import ProcessingUnavailable, attested_paradigms
from .phrase_inputs import Features
from .pipeline_consumers import FormObjective, Rendered, Source, _entry, _form
from .pipeline_profile import PRODUCTION_RECIPES


def production_comparisons(
    source: Source, card: Rendered, library: CLTKLatinLibrary | CLTKAnalysisV2
) -> tuple[BoundComparison | ComparisonV2, ...]:
    objective = card.objective
    if not isinstance(objective, FormObjective):
        return ()
    entry, _ = _entry(source, objective.entry, objective.sense)
    lemma = source_html_to_text(source.records[entry.identity].fields[source.deck.fields.lexical_entry_field]).strip()
    forms = tuple(_form(source, entry, key) for key in objective.anchors)
    if objective.form:
        forms += (_form(source, entry, objective.form),)
    inputs = [(f.text, f.features) for f in forms]
    if not inputs or (objective.recipe in PRODUCTION_RECIPES and not objective.anchors):
        cue = source.records[entry.identity].fields[source.deck.fields.lexical_entry_field]
        inputs.append((cue, Features()))
    target = next((a for a in card.claims.assertions if a.id == "target"), None)
    if target is not None:
        value = decode_json(target.value)
        if isinstance(value, dict) and isinstance(value.get("surface"), str):
            inputs.append((value["surface"], Features.model_validate(value["features"])))
    try:
        paradigms = attested_paradigms()
    except ProcessingUnavailable:
        paradigms = ()
    comparisons: list[BoundComparison | ComparisonV2] = []
    for text, features in dict.fromkeys(inputs):
        supplied = tuple(
            dict.fromkeys(
                (
                    ComparedReading(lemma=lemma, pos=entry.pos, features=features),
                    *(
                        ComparedReading(lemma=lemma, pos=entry.pos, features=f.features)
                        for f in entry.forms
                        if f.text == text
                    ),
                )
            )
        )
        attested = tuple(
            dict.fromkeys(
                ComparedReading(lemma=lemma, pos=entry.pos, features=c.features)
                for paradigm in paradigms
                if paradigm.lemma == lemma and paradigm.pos == entry.pos
                for c in (*paradigm.anchors, *paradigm.cells)
                if c.surface == text
            )
        )
        comparisons.append(library.compare(text, supplied, attested=attested))
    return tuple(comparisons)
