"""v4 root preparation over protocol-fake contextual CLTK; never loads models or calls a provider.

Expected readings, spans and options are derived here from the synthetic deck and standard Latin
morphology (porta: first declension, Bennett §20), not from implementation output.
"""

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
from cltk_fakes import FakeRunner, forge, pinned_versions, synthetic_resources, token
from grammar_pipeline_test import bennett_phrase_fixture, rebind, write

from latinitas_cards import adaptive_preparation
from latinitas_cards.acceptance_records import Assertion, Binding, Check, canonical
from latinitas_cards.adaptive_preparation import (
    REFERENCE_SOLVED,
    RULE_ONLY_REASON,
    ContextualAnalysis,
    Withheld,
    contextual_analysis,
    prepare,
    zero_call,
)
from latinitas_cards.adaptive_recipes import (
    RULE_ONLY,
    FormRequest,
    PhraseClozeRequest,
    PhraseRecognitionRequest,
    PhraseTranslationRequest,
)
from latinitas_cards.claim_review import Evidence
from latinitas_cards.cltk_configuration import build_configuration
from latinitas_cards.cltk_execution import CLTKAnalysisV2
from latinitas_cards.cltk_library import CLTKLatinLibrary, ComparedReading
from latinitas_cards.latin_library import ProcessingUnavailable, bennett_sections
from latinitas_cards.phrase_inputs import Features
from latinitas_cards.pipeline_consumers import FormObjective, Objectives, PhraseObjective, Source, load_source
from latinitas_cards.pipeline_profile import PipelineProfile

HELD_OUT = "HELDOUT"
CONTEXT = "The gate stands open."
FEM = {"gender": "feminine"}
NOM_PL = {"case": "nominative", "number": "plural", **FEM}
type Library = Callable[..., tuple[CLTKAnalysisV2, FakeRunner]]


@pytest.fixture
def library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Library:
    pinned_versions(monkeypatch)
    resources = synthetic_resources(tmp_path / "models")
    configuration = build_configuration(resources, "default")

    def make(analyze: Any, **proof: Any) -> tuple[CLTKAnalysisV2, FakeRunner]:
        runner = FakeRunner(analyze, **proof)
        return CLTKAnalysisV2(configuration, resources, runner=runner), runner

    return make


def words(*readings: tuple[str, str, str]) -> Callable[[str], tuple[str, tuple[Any, ...]]]:
    """One backend token per space-separated word of the analyzed text, with these (lemma, UPOS, feats)."""

    def analyze(text: str) -> tuple[str, tuple[Any, ...]]:
        result, start = [], 0
        for word, (lemma, upos, feats) in zip(text.split(" "), readings, strict=True):
            result.append(token(word, start, lemma, upos, feats))
            start += len(word) + 1
        return text, tuple(result)

    return analyze


def phrase(
    root: Path,
    family: str,
    bindings: dict[str, tuple[str, str]],
    recipe: str = "phrase_translation",
    target: str | None = None,
    *,
    forms: tuple[tuple[str, str, str, dict[str, str]], ...] = (),
    replace: tuple[tuple[str, str], ...] = (),
) -> tuple[Source, PhraseObjective, Binding]:
    profile, objectives, _ = bennett_phrase_fixture(root, family)
    for path in (root / "deck.csv", root / "inputs.json"):
        for old, new in replace:
            path.write_text(path.read_text().replace(old, new))
    data = json.loads((root / "inputs.json").read_text())
    entries = {e["identity"]: e for e in data["entries"]}
    for identity, key, text, features in forms:
        evidence = entries[identity]["forms"][0]["role_evidence"]
        entries[identity]["forms"].append(
            dict(key=key, text=text, features=features, source_role="other", role_evidence=evidence)
        )
    features = {
        role: next(f["features"] for f in entries[entry]["forms"] if f["key"] == key)
        for role, (entry, key) in bindings.items()
    }
    data["patterns"][0]["roles"] = {
        role: dict(
            pos=entries[entry]["pos"],
            senses=[entry + "/" + entries[entry]["senses"][0]["key"]],
            requires=features[role],
        )
        for role, (entry, _) in bindings.items()
    }
    rebind(profile, data)
    raw = json.loads(objectives.read_text())
    selected = raw["phrases"][0]
    selected["selection"]["bindings"] = [
        dict(role=role, entry=entry, sense=entries[entry]["senses"][0]["key"], form=key)
        for role, (entry, key) in bindings.items()
    ]
    selected.update(recipe=recipe, target=target, distinction="meaning" if target is None else "analysis")
    # Every authored reference field and private judgment is protected; only the exercise context is a premise.
    selected["reference"]["readings"] = [
        dict(
            translations=[HELD_OUT + " translation"],
            features=features,
            contributions={role: HELD_OUT + " contribution" for role in bindings},
            explanation=HELD_OUT + " explanation",
        )
    ]
    selected["reference"]["evidence"] = [
        dict(source="private-reference-judgment", reference="synthetic", version="1", text=HELD_OUT + " judgment"),
        dict(source="constructed-exercise-context", reference="synthetic", version="1", text=CONTEXT),
        # A private judgment quoting the premise is still private.
        dict(source="private-reference-judgment", reference="synthetic", version="1", text=CONTEXT),
    ]
    write(objectives, raw)
    source = load_source(profile, PipelineProfile.read_json(profile.read_bytes()))
    return source, Objectives.read_json(objectives.read_bytes()).phrases[0], Binding.model_validate(source.data.binding)


def visible(request: object) -> str:
    return canonical(request).decode()


def registry(request: Any, source: str) -> list[dict[str, Any]]:
    return [json.loads(item.evidence.text) for item in request.evidence if item.evidence.source == source]


def test_repeated_forms_keep_their_own_contextual_readings_and_hide_the_recognition_answer(
    tmp_path: Path, library: Library
) -> None:
    # "portae portae": the gates (nominative plural) of the gate (genitive singular).
    source, objective, binding = phrase(
        tmp_path,
        "noun-genitive",
        {"head": ("n", "nom-pl"), "dependent": ("n", "gen")},
        "phrase_recognition",
        "dependent",
        forms=(("n", "nom-pl", "portae", NOM_PL),),
    )
    analyzer, runner = library(
        words(
            ("porta", "NOUN", "Case=Nom|Gender=Fem|Number=Plur"), ("porta", "NOUN", "Case=Gen|Gender=Fem|Number=Sing")
        )
    )
    prepared = prepare(source, objective, binding, analyzer)
    # One analysis of the exact full phrase; the isolated surface is never analyzed as context.
    assert runner.calls == ["portae portae"]
    analysis = prepared.analysis
    assert isinstance(analysis, ContextualAnalysis)
    assert ContextualAnalysis.read_json(canonical(analysis)) == analysis
    assert [(c.constituent, c.comparison.selected) for c in analysis.constituents] == [
        ("head", (0, 6)),
        ("dependent", (7, 13)),
    ]
    observed = [c.comparison.observations[0].observed[0].features for c in analysis.constituents]
    assert observed == [
        Features.model_validate(NOM_PL),
        Features(case="genitive", number="singular", gender="feminine"),
    ]
    assert all(c.comparison.outcome == "corroboration" for c in analysis.constituents)

    task = prepared.task
    request = task.request
    assert isinstance(request, PhraseRecognitionRequest)
    assert task.target == request.target == "dependent"
    assert task.analysis_configuration_sha256 == analyzer.configuration_sha256
    assert [(c.id, c.surface, (c.span.start, c.span.end)) for c in request.constituents] == [
        ("head", "portae", (0, 6)),
        ("dependent", "portae", (7, 13)),
    ]
    assert [c.features for c in request.constituents] == [Features.model_validate(NOM_PL), None]
    # Every attested reading of the surface, deck syncretism plus the pinned first-declension table.
    assert [(o.features.case, o.features.number) for o in request.options] == [
        ("dative", "singular"),
        ("genitive", "singular"),
        ("nominative", "plural"),
        ("vocative", "plural"),
    ]
    entries = registry(request, "unverified-phrase-entry")
    assert {e["role"] for e in entries} == {"head", "dependent"}
    assert all("forms" not in e for e in entries)
    assert [e["gender"] for e in entries if e["role"] == "dependent"] == [None]
    (pattern,) = registry(request, "unverified-phrase-pattern")
    assert "requires" not in pattern["roles"]["dependent"] and pattern["roles"]["head"]["requires"]
    (hypothesis,) = [item for item in request.evidence if item.kind == "analyzer-hypothesis"]
    readings = {
        c["id"]: c["observations"][0]["readings"][0]["features"]
        for c in json.loads(hypothesis.evidence.text)["constituents"]
    }
    assert readings == {"head": NOM_PL, "dependent": {"case": "genitive", "number": "singular", **FEM}}
    text = visible(request)
    assert HELD_OUT not in text and CONTEXT not in text and "raw_stdout" not in text

    with pytest.raises(ValueError, match="bound execution-v2"):
        prepare(source, objective, binding, CLTKLatinLibrary(None))  # type: ignore[arg-type]


def test_translation_spans_count_code_points_and_both_prepared_queries_align(tmp_path: Path, library: Library) -> None:
    decomposed = "porta\u0304"
    source, objective, binding = phrase(
        tmp_path, "preposition-noun", {"object": ("n", "abl")}, replace=(("portā", decomposed),)
    )
    ablative = ("porta", "NOUN", "Case=Abl|Gender=Fem|Number=Sing")
    analyzer, runner = library(words(("cum", "ADP", ""), ablative))
    prepared = prepare(source, objective, binding, analyzer)
    assert runner.calls == ["cum " + decomposed, "cum porta"]
    analysis = prepared.analysis
    assert isinstance(analysis, ContextualAnalysis)
    (constituent,) = analysis.constituents
    comparison = constituent.comparison
    assert comparison.exact == "cum " + decomposed and comparison.selected == (4, 10)
    assert [
        (o.query.variant, o.mapped_tokens[0].original, o.mapped_tokens[0].query) for o in comparison.observations
    ] == [
        ("exact", (4, 10), (4, 10)),
        ("macron-stripped", (4, 10), (4, 9)),
    ]
    assert comparison.outcome == "corroboration"
    request = prepared.task.request
    assert isinstance(request, PhraseTranslationRequest)
    assert request.phrase.text == "cum " + decomposed and request.phrase.function_words == ("cum",)
    (object_,) = request.constituents
    assert (object_.surface, object_.span.start, object_.span.end, object_.lemma) == (decomposed, 4, 10, "porta")
    assert object_.features == Features(case="ablative", number="singular", gender="feminine")
    assert request.contexts == (CONTEXT,)
    assert [item.evidence.source for item in request.evidence].count("constructed-exercise-context") == 1
    assert "private-reference-judgment" not in visible(request)
    assert HELD_OUT not in visible(request)
    kinds = [(item.kind, item.evidence.source) for item in request.evidence]
    assert kinds[-1] == ("analyzer-hypothesis", "cltk-analysis") and kinds.count(kinds[-1]) == 1


@pytest.mark.parametrize(
    "control",
    ["merged", "normalized", "worker-error", "communication", "stale-resources", "split", "missing-features"],
)
def test_unsafe_alignment_withholds_while_hypothesis_disagreement_is_retained(
    tmp_path: Path, library: Library, control: str
) -> None:
    source, objective, binding = phrase(tmp_path, "noun-genitive", {"head": ("n", "nom"), "dependent": ("h", "gen")})
    head = ("porta", "NOUN", "Case=Nom|Gender=Fem|Number=Sing")
    dependent = ("hortus", "NOUN", "Case=Gen|Gender=Masc|Number=Sing")
    analyze: Any = words(head, dependent)
    proof: dict[str, object] = {}
    if control == "merged":
        analyze = lambda text: (text, (token(text, 0, "porta", "NOUN"),))  # noqa: E731
    elif control == "normalized":
        analyze = lambda text: words(head, dependent)(text.replace("ī", "i"))  # noqa: E731
    elif control == "worker-error":
        analyze = "backend crashed".format
    elif control == "communication":
        proof["communication_attempts"] = ({"event": "socket.connect", "detail": "redacted"},)
    elif control == "split":

        def analyze(text: str) -> tuple[str, tuple[Any, ...]]:
            # The backend splits the dependent into two tokens that exactly cover its span.
            stem = text.index("hort")
            return text, (
                token(text[:5], 0, *head),
                token("hort", stem, "hortus", "NOUN"),
                token(text[stem + 4 :], stem + 4, "-", "X"),
            )

    elif control == "missing-features":
        analyze = words(head, ("hortus", "NOUN", ""))
    analyzer, runner = library(analyze, **proof)
    if control == "stale-resources":
        model = next((tmp_path / "models" / "la").rglob("*.pt"))
        model.write_bytes(model.read_bytes() + b"changed")
    if control in ("split", "missing-features"):
        analysis = prepare(source, objective, binding, analyzer).analysis
        assert isinstance(analysis, ContextualAnalysis)
        outcome = analysis.constituents[1].comparison.outcome
        assert outcome == ("disagreement" if control == "split" else "unknown")
        return
    with pytest.raises(
        Withheld, match="^cltk_analysis_unavailable: dependent|^cltk_analysis_unavailable: head"
    ) as raised:
        prepare(source, objective, binding, analyzer)
    # The attempted analysis travels with the reason, so the run can retain what CLTK did for audit.
    assert [c.constituent for c in raised.value.analysis.constituents] == ["head", "dependent"]
    if control == "stale-resources":
        assert runner.calls == []


def test_cloze_blanks_the_target_in_every_copied_field(tmp_path: Path, library: Library) -> None:
    source, objective, binding = phrase(
        tmp_path, "preposition-noun", {"object": ("n", "abl")}, "phrase_form_cloze", "object"
    )
    analyzer, runner = library(words(("cum", "ADP", ""), ("porta", "NOUN", "Case=Abl|Gender=Fem|Number=Sing")))
    prepared = prepare(source, objective, binding, analyzer)
    assert runner.calls == ["cum portā", "cum porta"]  # The analyzed context is the real phrase.
    request = prepared.task.request
    assert isinstance(request, PhraseClozeRequest)
    assert request.phrase.text == "cum ____" and request.cue == "porta"
    assert request.features == Features(case="ablative", number="singular", gender="feminine")
    # Distinct attested surfaces of the cue lexeme (deck entry and pinned table) exactly as attested, by code point.
    assert [o.surface for o in request.options] == [
        "porta",
        "portae",
        "portam",
        "portā",
        "portārum",
        "portās",
        "portīs",
    ]
    shown = visible(request.model_copy(update={"options": ()}))
    assert "portā" not in shown
    assert HELD_OUT not in shown and CONTEXT not in shown
    (hypothesis,) = registry(request, "cltk-analysis")
    assert hypothesis["text"] == "cum ____" and hypothesis["constituents"] == []


def test_repeated_cloze_target_is_withheld(tmp_path: Path, library: Library) -> None:
    source, objective, binding = phrase(
        tmp_path,
        "noun-genitive",
        {"head": ("n", "nom-pl"), "dependent": ("n", "gen")},
        "phrase_form_cloze",
        "dependent",
        forms=(("n", "nom-pl", "portae", NOM_PL),),
    )
    analyzer, runner = library(words(("porta", "NOUN", ""), ("porta", "NOUN", "")))
    with pytest.raises(ValueError, match="cloze target must occur exactly once"):
        prepare(source, objective, binding, analyzer)
    assert runner.calls == []  # Withheld before any analysis.


def test_cloze_guard_matches_whole_words_only(tmp_path: Path, library: Library) -> None:
    # The target "porta" is only a substring of the visible gloss "portal garden": no leak, no withhold.
    gloss = "portal garden"
    source, objective, binding = phrase(
        tmp_path,
        "noun-genitive",
        {"head": ("n", "nom"), "dependent": ("h", "gen")},
        "phrase_form_cloze",
        "head",
        replace=(("hortī,garden", "hortī," + gloss), ('"meaning":"garden"', f'"meaning":"{gloss}"')),
    )
    analyzer, _ = library(words(("porta", "NOUN", ""), ("hortus", "NOUN", "")))
    request = prepare(source, objective, binding, analyzer).task.request
    assert isinstance(request, PhraseClozeRequest)
    # The lemma equals the hidden nominative, so the gloss is the cue and the lemma is not copied.
    assert request.phrase.text == "____ hortī" and request.cue == "gate" and gloss in visible(request)
    assert not re.search(r"\bporta\b", visible(request.model_copy(update={"options": ()})))


ABLATIVE_PLURAL = (("n", "abl-pl", "portīs", {"case": "ablative", "number": "plural", **FEM}),)


@pytest.mark.parametrize(
    ("key", "copied", "forms"),
    [
        # JSON-escaped line break inside copied pattern evidence, then a capitalized copy.
        ("abl", "See\\nportā here", ()),
        ("abl", "See Portā here", ()),
        # A copied JSON object naming the target as a key.
        ("abl", '{\\"portā\\":\\"ablative\\"}', ()),
        # ... and as a key holding an escaped line break.
        ("abl", '{\\"See\\\\nportā\\":1}', ()),
        # Without macrons "portis" fits only the hidden portīs among the options.
        ("abl-pl", "cum portis", ABLATIVE_PLURAL),
    ],
)
def test_cloze_guard_withholds_every_copied_variant_of_the_target(
    tmp_path: Path, library: Library, key: str, copied: str, forms: tuple[Any, ...]
) -> None:
    source, objective, binding = phrase(
        tmp_path,
        "preposition-noun",
        {"object": ("n", key)},
        "phrase_form_cloze",
        "object",
        forms=forms,
        replace=(
            ("Isolated fixture, not evaluated authority", copied),
            ("portārum — portā", "portārum — portā — portīs"),
        ),
    )
    analyzer, _ = library(words(("cum", "ADP", ""), ("porta", "NOUN", "")))
    with pytest.raises(ValueError, match="cloze target revealed by copied evidence"):
        prepare(source, objective, binding, analyzer)


@pytest.mark.parametrize("nominative", ["hortī", "horti\u0304"])
def test_cloze_with_a_single_option_is_withheld(tmp_path: Path, library: Library, nominative: str) -> None:
    # Both deck forms of this hortus entry read hortī (composed or decomposed) and it has no pinned table:
    # the only distinct option is the answer.
    source, objective, binding = phrase(
        tmp_path,
        "noun-genitive",
        {"head": ("n", "nom"), "dependent": ("h", "gen")},
        "phrase_form_cloze",
        "dependent",
        replace=(('"text":"hortus"', f'"text":"{nominative}"'), ("hortus — hortī", nominative + " — hortī")),
    )
    analyzer, runner = library(words(("porta", "NOUN", ""), ("hortus", "NOUN", "")))
    with pytest.raises(ValueError, match="cloze options reveal the target"):
        prepare(source, objective, binding, analyzer)
    assert runner.calls == []


def test_cloze_options_differing_only_in_normalization_are_withheld(tmp_path: Path, library: Library) -> None:
    # The deck spells the ablative decomposed, the pinned table composed: kept exactly, they look identical.
    source, objective, binding = phrase(
        tmp_path,
        "preposition-noun",
        {"object": ("n", "abl")},
        "phrase_form_cloze",
        "object",
        replace=(("portā", "porta\u0304"),),
    )
    analyzer, runner = library(words(("cum", "ADP", ""), ("porta", "NOUN", "")))
    with pytest.raises(ValueError, match="cloze options differ only in Unicode normalization"):
        prepare(source, objective, binding, analyzer)
    assert runner.calls == []


def test_unreadable_pinned_table_withholds_instead_of_narrowing_options(
    tmp_path: Path, library: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, objective, binding = phrase(
        tmp_path, "preposition-noun", {"object": ("n", "abl")}, "phrase_form_cloze", "object"
    )

    def unavailable() -> None:
        raise ProcessingUnavailable("attested morphology reference digest mismatch")

    monkeypatch.setattr(adaptive_preparation, "attested_paradigms", unavailable)
    analyzer, runner = library(words(("cum", "ADP", ""), ("porta", "NOUN", "")))
    with pytest.raises(ValueError, match="^attested_morphology_resource_unavailable"):
        prepare(source, objective, binding, analyzer)
    assert runner.calls == []


def test_recognition_whose_options_reveal_the_target_is_withheld(tmp_path: Path, library: Library) -> None:
    # hortus has no pinned table, so its only attested reading of hortī would be the bound answer.
    source, objective, binding = phrase(
        tmp_path, "noun-genitive", {"head": ("n", "nom"), "dependent": ("h", "gen")}, "phrase_recognition", "dependent"
    )
    analyzer, runner = library(words(("porta", "NOUN", ""), ("hortus", "NOUN", "")))
    with pytest.raises(ValueError, match="recognition options reveal the target"):
        prepare(source, objective, binding, analyzer)
    assert runner.calls == []


def test_recognition_option_without_the_requested_feature_is_withheld(tmp_path: Path, library: Library) -> None:
    # A deck reading of portae without a case leaves the requested case distinction incomplete.
    source, objective, binding = phrase(
        tmp_path,
        "noun-genitive",
        {"head": ("h", "nom"), "dependent": ("n", "gen")},
        "phrase_recognition",
        "dependent",
        forms=(("n", "caseless", "portae", {"number": "plural", **FEM}),),
    )
    analyzer, runner = library(words(("hortus", "NOUN", ""), ("porta", "NOUN", "")))
    with pytest.raises(ValueError, match="recognition options reveal the target"):
        prepare(source, objective.model_copy(update={"distinction": "case"}), binding, analyzer)
    assert runner.calls == []


def test_form_translation_analyzes_the_exact_form_and_drops_rule_translations(tmp_path: Path, library: Library) -> None:
    # Markup inside the lexical field: the lemma maps as its whole confirmed cell.
    source, _, binding = phrase(
        tmp_path, "preposition-noun", {"object": ("n", "abl")}, replace=(("v,amō,", "v,<i>amō</i> v.,"),)
    )
    third = Features(person="3", number="singular", tense="present", mood="indicative", voice="active")
    objective = FormObjective(
        object_key="form:third",
        entry="v",
        sense="love",
        form="third",
        anchors=(),
        recipe="form_translation",
        target=third,
        distinction="analysis",
        context="",
        translations=(HELD_OUT + " rule translation",),
        explanation="",
        caveats=(),
        evidence=(Evidence("synthetic-reference", "engineering-only", "1", "Isolated fixture"),),
    )
    analyzer, runner = library(words(("amo", "VERB", "Mood=Ind|Number=Sing|Person=3|Tense=Pres|Voice=Act")))
    prepared = prepare(source, objective, binding, analyzer)
    assert runner.calls == ["amat"]
    request = prepared.task.request
    assert isinstance(request, FormRequest)
    assert (request.form.surface, request.form.features, request.sense.key, request.sense.gloss) == (
        "amat",
        third,
        "love",
        "love",
    )
    assert HELD_OUT not in visible(request)
    assert [item.kind for item in request.evidence].count("analyzer-hypothesis") == 1
    (mapping,) = registry(request, "confirmed-deck-mapping")
    assert [cell["text"] for cell in cast(list[dict[str, str]], mapping)] == ["amō v.", "love", "amat"]


AMAS = ComparedReading(
    lemma="amō",
    pos="verb",
    features=Features(person="2", number="singular", tense="present", mood="indicative", voice="active"),
)
VERB = "Mood=Ind|Number=Sing|Person=2|Tense=Pres|VerbForm=Fin|Voice=Act"
(BENNETT,) = bennett_sections(101)
AUTHORED = Evidence("constructed-exercise-context", "phrase-file", "1", "The phrase file's own reference")


def displayed() -> tuple[Assertion, ...]:
    """Assertions whose only applicable pinned reference is the attested amō table cell they display."""
    present = {"person": "2", "number": "singular", "tense": "present", "mood": "indicative", "voice": "active"}
    values = {
        "source": {
            "version": 2,
            "lemma": "amō",
            "pos": "verb",
            "cue": "amāre",
            "anchors": [{"text": "amō"}, {"text": "amāre"}],
        },
        "target": {
            "version": 2,
            "surface": "amās",
            "features": present,
            "source_role": "derived",
            "anchors": [],
            "rule": "regular-first-present-active/1",
        },
        "rendered": {"version": 2, "answer": "amās"},
    }
    return tuple(
        Assertion(id=name, kind="label", value=json.dumps(value), selected_sense=None, alternatives=(), evidence=())
        for name, value in values.items()
    )


def checks(*evidence: Evidence, method: str = "rule") -> tuple[Check, ...]:
    return tuple(
        Check(
            id=a.id,
            assertion_ids=(a.id,),
            method=method,  # type: ignore[arg-type]
            version="1",
            result="pass",
            evidence=evidence,
            alternatives=(),
            objections=(),
            input_sha256="0" * 64,
        )
        for a in displayed()
    )


def test_zero_call_predicates_need_complete_independent_authority(library: Library) -> None:
    analyzer, _ = library(words(("amo", "VERB", VERB)))
    analysis = contextual_analysis(analyzer, "amās", (("target", (0, 4), (AMAS,), ()),))
    complete = checks(BENNETT)
    for recipe in RULE_ONLY:
        assert zero_call(recipe, (), (), None, None) == RULE_ONLY_REASON
    for recipe in ("phrase_translation", "phrase_recognition", "phrase_form_cloze"):
        assert zero_call(recipe, displayed(), complete, analysis, analyzer) == REFERENCE_SOLVED
        # The phrase's own authored reference and model-method checks are not independent proof.
        assert zero_call(recipe, displayed(), checks(AUTHORED), analysis, analyzer) is None
        assert zero_call(recipe, displayed(), checks(BENNETT, method="blind_model"), analysis, analyzer) is None
        assert zero_call(recipe, displayed(), complete[:2], analysis, analyzer) is None
    for recipe in ("form_translation", "ppp_translation"):
        assert zero_call(recipe, displayed(), complete, analysis, analyzer) is None
    # Every constituent must be available and bound: one uncovered span, or foreign resources, keep both stages.
    partial, _ = library(lambda text: (text, (token(text[:4], 0, "amo", "VERB", VERB),)))
    mixed = contextual_analysis(partial, "amās amās", (("a", (0, 4), (AMAS,), ()), ("b", (5, 9), (AMAS,), ())))
    assert [c.comparison.outcome for c in mixed.constituents] == ["corroboration", "unavailable"]
    assert zero_call("phrase_translation", displayed(), complete, mixed, partial) is None
    (only,) = analysis.constituents
    foreign = analysis.model_copy(
        update={"constituents": (only.model_copy(update={"comparison": forge(only.comparison, "resources")}),)}
    )
    assert zero_call("phrase_translation", displayed(), complete, foreign, analyzer) is None


def test_contextual_analysis_is_one_document_of_distinct_non_overlapping_spans(library: Library) -> None:
    analyzer, _ = library(words(("amo", "VERB", VERB), ("amo", "VERB", VERB)))
    item = ("a", (0, 4), (AMAS,), ())
    with pytest.raises(ValueError, match="duplicate constituent"):
        contextual_analysis(analyzer, "amās amās", (item, item))
    with pytest.raises(ValueError, match="constituent spans overlap"):
        contextual_analysis(analyzer, "amās amās", (item, ("b", (2, 9), (AMAS,), ())))
    first = contextual_analysis(analyzer, "amās amās", (item,)).constituents[0]
    other = contextual_analysis(analyzer, "amās amās", (("b", (5, 9), (AMAS,), ()),)).constituents[0]
    with pytest.raises(ValueError, match="same analyzed document"):
        ContextualAnalysis(text="amās", configuration_sha256=analyzer.configuration_sha256, constituents=(first, other))


def test_identical_preparations_bind_the_same_root(tmp_path: Path, library: Library) -> None:
    # Per-dispatch timing and raw streams must not change the root; otherwise resume could not reuse
    # an exact completed stage and would re-send it as new work.
    source, objective, binding = phrase(tmp_path, "preposition-noun", {"object": ("n", "abl")})
    ablative = ("porta", "NOUN", "Case=Abl|Gender=Fem|Number=Sing")
    roots = {prepare(source, objective, binding, library(words(("cum", "ADP", ""), ablative))[0]).task for _ in "ab"}
    assert len({task.root_task_sha256 for task in roots}) == 1
