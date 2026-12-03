"""Bounded source-role comparison proofs; no policy or model-granted authority."""

from __future__ import annotations

from typing import Literal

from .acceptance import check_envelope
from .acceptance_records import Assertion, Check, canonical, decode_json, digest
from .adaptive_recipes import AdaptiveTask
from .form_additions import FormAdditionsTask
from .meaning_evidence import meaning_checks
from .phrase_inputs import Features
from .pipeline_consumers import Rendered, Source, source_claims
from .providers import Call, ModelAnswer, StageTask, prompt_versions

VERSION = "source-role-comparison/1"
# Assertion IDs mapper adaptive-assertions/1 produces per recipe; a v4 stage answers only these.
ADAPTIVE_IDS = {
    "form_translation": {"translation"},
    "ppp_translation": {"translation"},
    "phrase_translation": {"translation", "roles"},
    "phrase_recognition": {"target-features", "target-contribution"},
    "phrase_form_cloze": {"target-surface"},
}
# Code-owned alignment: the card claim (exact ID, or ID prefix per reference reading) each mapped answer
# answers. Recognition features and the cloze surface answer the target constituent of the construction;
# the recognition contribution, explanations and rendered prose are displayed claims never model-checked.
ANSWERED_BY = {
    "form_translation": {"translation": "translation"},
    "ppp_translation": {"translation": "translation"},
    "phrase_translation": {"translation-": "translation", "roles-": "roles"},
    "phrase_recognition": {"construction": "target-features"},
    "phrase_form_cloze": {"construction": "target-surface"},
}
type Relation = Literal["equivalent", "compatible_alternatives", "contradiction", "unresolved"]


def _content(assertion: Assertion) -> dict[str, object] | None:
    """Structured source-bound claims, not prose/gloss equality."""
    try:
        value = decode_json(assertion.value)
        if assertion.kind == "segmentation":
            return value if isinstance(value, dict) else None
        if assertion.id == "construction" and assertion.kind == "label" and isinstance(value, dict):
            return value if set(value) == {"pattern", "components"} else None
        if not isinstance(value, dict) or set(value) not in (
            {"surface", "features", "source_role", "anchors", "rule"},
            {"surface", "features", "source_role", "anchors", "rule", "context"},
        ):
            return None
        features = Features.model_validate(value["features"], strict=True)
        return {**value, "features": features.model_dump()}
    except (ValueError, TypeError):
        return None


def _answered_by(recipe: str, claim: str) -> str | None:
    for key, mapped in ANSWERED_BY[recipe].items():
        if claim == key or (key.endswith("-") and claim.startswith(key) and claim[len(key) :].isdigit()):
            return mapped
    return None


def _aligned(task: AdaptiveTask, claim: Assertion, answer: Assertion) -> Assertion | None:
    """The mapped answer stated as the card claim it answers, or None when it cannot state one."""
    if claim.id.startswith("translation"):
        return answer.model_copy(update={"id": claim.id})
    value = decode_json(answer.value)
    if claim.id.startswith("roles-"):
        # One contribution table per model reading; a card reading has one, so they must agree.
        assert isinstance(value, list)
        tables = {canonical(v) for v in value}
        return answer.model_copy(update={"id": claim.id, "value": tables.pop().decode()}) if len(tables) == 1 else None
    assert isinstance(value, dict) and task.target is not None
    construction = decode_json(claim.value)
    assert isinstance(construction, dict)
    form = construction["components"][task.target]["form"]
    if value["target"] != task.target:
        return None
    if "surface" in value:
        form["text"] = value["surface"]
    elif len(value["readings"]) == 1:
        # Equal readings keep the card's own serialization; any other reading replaces the target's.
        selected = Features.model_validate(value["readings"][0], strict=True)
        if selected != Features.model_validate(form["features"], strict=True):
            form["features"] = decode_json(canonical(selected))
    else:
        return None  # Several selected readings claim ambiguity the card's single reading does not.
    return Assertion(
        id=claim.id,
        kind=claim.kind,
        value=canonical(construction).decode(),
        selected_sense=None,
        alternatives=(),
        evidence=answer.evidence,
    )


def compare_source_answers(
    source: Source,
    card: Rendered,
    task: StageTask,
    proposal: ModelAnswer,
    counter: ModelAnswer,
    proposal_call: Call,
    counter_call: Call,
) -> dict[str, object]:
    """Build only after the provider reader verifies both immutable invocations.

    Only assertions the model task requested are compared. Rule-owned assertions get
    no model check: their own rule check decides them, never model agreement.
    Meaning equivalence is limited to source-qualified utterances and projections;
    no general prose evaluator or alternative segmentation convention is installed.
    """
    if proposal_call.response_sha256 is None or counter_call.response_sha256 is None:
        raise ValueError("missing actual output commitments")
    expected, constraints, unsupported = source_claims(source, card.objective, card.versions)
    views: tuple[tuple[Assertion, ...], ...] = (proposal.assertions, counter.assertions)
    if isinstance(task, AdaptiveTask):
        # Answers are complete against the mapper's IDs, then compared as the card claims they answer.
        expected_ids = ADAPTIVE_IDS[task.request.recipe]
        answered = {a.id: m for a in card.claims.assertions if (m := _answered_by(task.request.recipe, a.id))}
        compared = tuple(answered)
        views = tuple(
            tuple(
                aligned
                for claim in card.claims.assertions
                if claim.id in answered
                for mapped in view
                if mapped.id == answered[claim.id] and (aligned := _aligned(task, claim, mapped)) is not None
            )
            for view in views
        )
    else:
        # A form-additions task asks only for its additions; rules own every other assertion.
        expected_ids = (
            {r.name for r in task.requested}
            if isinstance(task, FormAdditionsTask)
            else {a.id for a in card.claims.assertions}
        )
        compared = tuple(a.id for a in card.claims.assertions if a.id in expected_ids)
    proposal_ids = [a.id for a in proposal.assertions]
    counter_ids = [a.id for a in counter.assertions]
    complete = (
        len(set(proposal_ids)) == len(proposal_ids)
        and len(set(counter_ids)) == len(counter_ids)
        and set(proposal_ids) == set(counter_ids) == expected_ids
    )
    meaning_results = []
    for assertions in (card.claims.assertions, *views):
        meanings, references = meaning_checks(source, card, assertions, expected)
        meaning_results.append(meanings)
        constraints = tuple(dict.fromkeys((*constraints, *references)))
    global_objections = tuple(dict.fromkeys((*proposal.objections, *counter.objections)))
    global_alternatives = tuple(dict.fromkeys((*proposal.alternatives, *counter.alternatives)))
    coverage_objections = global_objections
    if not complete:
        coverage_objections = (*coverage_objections, "incomplete_model_assertion_coverage")
    comparisons = []
    for assertion in (a for a in card.claims.assertions if a.id in compared):
        answers = tuple(next((a for a in view if a.id == assertion.id), None) for view in views)
        alternatives = tuple(
            dict.fromkeys(
                (*assertion.alternatives, *global_alternatives, *(v for a in answers if a for v in a.alternatives))
            )
        )
        objections = global_objections
        relation: Relation = "unresolved"
        reason = {
            "source": "source_requires_lexical_and_sense_evidence",
            "rendered": "rendered_clauses_require_independent_evidence",
            "translation": "translation_requires_sense_government_and_semantic_evidence",
            "segmentation": "segmentation_requires_convention_and_reconstruction_evidence",
            "explanation": "explanation_requires_clause_evidence",
        }.get(assertion.id, unsupported)
        if assertion.id in expected:
            kind = "segmentation" if assertion.id == "stem" else "label"
            if any(a is None for a in answers):
                # A complete answer that cannot state this claim (several readings, a foreign target) is not missing.
                reason = "unalignable_model_answer" if complete else "missing_model_assertion"
            elif objections or alternatives:
                reason = "open_objection_or_unqualified_alternative"
            elif any(
                a is not None
                and (a.kind != kind or a.selected_sense is not None or _content(a) != expected[assertion.id])
                for a in (assertion, *answers)
            ):
                relation, reason = "contradiction", "source_role_feature_or_surface_contradiction"
            else:
                relation = "equivalent"
                reason = "independently_attested_segmentation" if assertion.id == "stem" else unsupported
        if any(assertion.id in result for result in meaning_results):
            dispositions = {result.get(assertion.id, "unresolved") for result in meaning_results}
            if dispositions == {"equivalent"} and not objections and not global_alternatives:
                relation, reason = "equivalent", "independently_grounded_meaning_and_projection"
            elif relation != "contradiction":
                if "contradiction" in dispositions:
                    relation, reason = "contradiction", "bounded_meaning_contradiction"
                elif "unresolved" in dispositions:
                    relation, reason = "unresolved", "bounded_meaning_unresolved"
                elif "ambiguous" in dispositions:
                    relation, reason = "unresolved", "bounded_meaning_ambiguous"
                elif "compatible_alternatives" in dispositions:
                    relation, reason = "compatible_alternatives", "bounded_meaning_compatible_alternatives"
                else:
                    relation, reason = "unresolved", "open_objection_or_unqualified_alternative"
        if relation != "equivalent":
            objections = tuple(dict.fromkeys((*objections, reason)))
        envelope = {
            **check_envelope(
                card.binding,
                card.versions,
                "semantic_comparison",
                (assertion,),
                prerequisite_output_sha256s=(proposal_call.response_sha256, counter_call.response_sha256),
                reference_constraints=constraints,
            ),
            "proposal_output_sha256": proposal_call.response_sha256,
            "counter_output_sha256": counter_call.response_sha256,
        }
        check = Check(
            id="semantic/" + assertion.id,
            assertion_ids=(assertion.id,),
            method="semantic_comparison",
            version=VERSION,
            result="pass" if relation == "equivalent" else "fail" if relation == "contradiction" else "unresolved",
            evidence=constraints,
            alternatives=alternatives,
            objections=objections,
            input_sha256=digest(envelope),
        )
        comparisons.append({"assertion_id": assertion.id, "relation": relation, "check": check, "envelope": envelope})
    relations = {item["relation"] for item in comparisons}
    if "contradiction" in relations:
        relation = "contradiction"
    elif relations == {"equivalent"}:
        relation = "equivalent"
    else:
        relation = "unresolved"
    if relation != "contradiction" and (not complete or global_objections or global_alternatives):
        relation = "unresolved"
    blind_envelope = {
        "task": task,
        "request_sha256": counter_call.request_sha256,
        "response_sha256": counter_call.response_sha256,
        "call_id": counter_call.call_id,
    }
    blind_check = Check(
        id="blind/transport",
        assertion_ids=compared,
        method="blind_model",
        version=prompt_versions(task)["counter_check"],
        result="pass" if complete and not global_objections and not global_alternatives else "unresolved",
        evidence=tuple(i.evidence for i in task.request.evidence)
        if isinstance(task, AdaptiveTask)
        else task.source_evidence,
        alternatives=global_alternatives,
        objections=coverage_objections,
        input_sha256=digest(blind_envelope),
    )
    return {
        "format": "latinitas-source-comparison",
        "version": 1,
        "comparison_version": VERSION,
        "binding": card.binding,
        "versions": card.versions,
        "assertions": card.claims.assertions,
        "proposal_call_id": proposal_call.call_id,
        "counter_call_id": counter_call.call_id,
        "proposal_output_sha256": proposal_call.response_sha256,
        "counter_output_sha256": counter_call.response_sha256,
        "blind_envelope": blind_envelope,
        "blind_input_sha256": digest(blind_envelope),
        "blind_check": blind_check,
        "complete_assertion_coverage": complete,
        "comparisons": comparisons,
        "relation": relation,
        "authorizes_acceptance": False,
        "objections": coverage_objections,
        "alternatives": global_alternatives,
    }
