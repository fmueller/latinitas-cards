"""Presentation-bound v2 label values and independent finite production checks."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .acceptance_records import canonical, decode_json
from .form_evidence import attested_segmentation
from .html_text import source_html_to_text
from .latin_library import ProcessingUnavailable
from .phrase_inputs import Features, FormV2
from .phrase_recipes import _CANONICAL
from .production_evidence import EvidenceView, production_cell
from .terminology import feature_name, feature_value

if TYPE_CHECKING:
    from .pipeline_consumers import FormObjective, Rendered, Source


def source_value(source: Source, objective: FormObjective, supplied: FormV2 | None = None) -> dict[str, object]:
    """The bound entry and anchors, then the source form that is the answer if no rule built it."""
    from .pipeline_consumers import _cell, _entry, _form

    entry, _ = _entry(source, objective.entry, objective.sense)
    anchors = tuple(_form(source, entry, key) for key in objective.anchors)
    if not anchors and objective.form:
        anchors = (_form(source, entry, objective.form),)
    record = source.records[entry.identity]
    if entry.pos == "verb" and len(anchors) == 2:
        cue = anchors[1].text
    elif anchors:
        cue = anchors[0].text
    else:
        cue = record.fields[source.deck.fields.lexical_entry_field]
    if supplied:
        anchors += (supplied,)
    return {
        "version": 2,
        "lemma": source_html_to_text(record.fields[source.deck.fields.lexical_entry_field]).strip(),
        "lemma_field": source.deck.fields.lexical_entry_field,
        "pos": entry.pos,
        "cue": cue,
        "anchors": [
            {
                "text": form.text,
                "role": form.source_role,
                "field": _cell(
                    record,
                    (source.deck.fields.principal_parts_field,)
                    if form.source_role != "other"
                    else (source.deck.fields.lexical_entry_field, source.deck.fields.principal_parts_field),
                    form.text,
                ).field,
                "features": form.features.model_dump(),
            }
            for form in anchors
        ],
    }


def omissions(objective: FormObjective) -> list[dict[str, str]]:
    return (
        [{"kind": "objective-explanation", "reason": "optional_not_presented", "text": objective.explanation}]
        if objective.explanation
        else []
    )


def rendered_value(prompt: str, answer: str, presentation: str, objective: FormObjective) -> dict[str, object]:
    return {
        "version": 2,
        "presentation": presentation,
        "prompt": prompt,
        "answer": answer,
        "features": objective.target.model_dump(),
        "omissions": omissions(objective),
    }


def expected_claims(
    source: Source, card: Rendered, target: dict[str, object] | None, view: EvidenceView | None = None
) -> tuple[dict[str, object], bool]:
    """Rebuild the projection from reference cells, never from generator output."""
    from .pipeline_consumers import FormObjective, _entry, _form

    objective = card.objective
    assert isinstance(objective, FormObjective)
    if target is None:
        return {}, False
    entry, _ = _entry(source, objective.entry, objective.sense)
    if len(entry.senses) != 1 or objective.context:
        return {}, False
    source_claim = source_value(source, objective)
    if view is not None:
        try:
            found = production_cell(source_claim, objective.target, view)
        except ProcessingUnavailable:
            return {}, False
        if found is not None:
            cell, _ = found
            target = {
                "surface": cell.surface,
                "features": cell.features.model_dump(),
                "source_role": "derived",
                "anchors": decode_json(canonical(tuple(_form(source, entry, key) for key in objective.anchors))),
                "rule": cell.rule,
            }
    expected: dict[str, object] = {"source": source_claim, "target": {"version": 2, **target}}
    language = card.binding.language
    terms = source.deck.morphology.terminology
    labels = "; ".join(
        f"{feature_name(key, terms, source.deck.language_tag)}: "
        f"{feature_value(key, _CANONICAL[key][feature], terms, source.deck.language_tag)}"
        for key, feature in objective.target.model_dump(exclude_none=True).items()
    )
    prompt = "Bilde die lateinische Form: " if language == "de" else "Supply the Latin form: "
    prompt += str(source_claim["cue"]) + "\n" + labels
    answer = str(target["surface"])
    if card.production_presentation == "supported-details":
        try:
            stem, _ = attested_segmentation(
                str(source_claim["lemma"]), entry.pos, answer, Features.model_validate(target["features"])
            )
        except ProcessingUnavailable:
            stem = None
        if stem is None:
            return expected, False
        expected["stem"] = stem
        components = decode_json(canonical(stem["components"]))
        assert isinstance(components, list) and isinstance(components[0], dict)
        answer += ("\nStamm/Basis: " if language == "de" else "\nStem/base: ") + str(components[0]["text"])
    for caveat in objective.caveats:
        answer += "\n" + caveat
    expected["rendered"] = rendered_value(prompt, answer, str(card.production_presentation), objective)
    inventory = {"source", "target", "rendered"}
    if card.production_presentation == "supported-details":
        inventory.add("stem")
    inventory.update(f"caveat-{index}" for index in range(len(objective.caveats)))
    mismatch = (
        {a.id for a in card.claims.assertions} != inventory
        or card.prompt != prompt
        or card.answer != answer
        or str(target["surface"]) in prompt
    )
    return expected, mismatch
