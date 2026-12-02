"""Typed v4 recipe requests/answers on every route over synthetic replies; no linguistic qualification.

Expectations are authored from standard Latin grammar and the frozen contract's examples,
not taken from implementation output.
"""

import json
from typing import Any, Literal

import pytest
from pydantic import ValidationError
from pydantic_ai.profiles.openai import OpenAIJsonSchemaTransformer

from latinitas_cards import adaptive_recipes
from latinitas_cards.acceptance_records import Assertion, Binding, Versions, canonical, digest
from latinitas_cards.adaptive_recipes import (
    ANSWER_TYPES,
    Abstained,
    AdaptiveGraph,
    AdaptiveTask,
    Answer,
    FeatureOption,
    PhraseClozeRequest,
    PhraseRecognitionRequest,
    SurfaceOption,
    adaptive_versions,
    feature_options,
    strict_carriable,
    surface_options,
)
from latinitas_cards.claim_review import Evidence
from latinitas_cards.form_additions import ContractViolation
from latinitas_cards.phrase_inputs import Features
from latinitas_cards.providers import ChainStop, Endpoint, chain_content, hosted_route, stage_answer, stage_body

MAPPING = Evidence("confirmed-deck-mapping", "deck/v", "1", '[{"field":"Lemma","text":"amō"}]')
ENTRY = Evidence("unverified-form-entry", "deck/v", "1", '{"entry":"amō"}')
CLTK = Evidence("cltk-contextual-analysis", "deck/v", "1", "lemma=amo; Person=1; Tense=Perf")


def binding(language: Literal["de", "en"]) -> Binding:
    return Binding(
        source_scope="synthetic",
        source_identity="v",
        source_sha256=digest("source"),
        extraction_sha256=digest("extraction"),
        mapping_sha256=digest("mapping"),
        task_sha256=digest("task"),
        language=language,
        config_sha256=digest("config"),
    )


def registry(*items: Evidence) -> list[dict[str, object]]:
    kinds = {CLTK: "analyzer-hypothesis"}
    return [
        {"id": f"e{index}", "kind": kinds.get(item, "source"), "evidence": json.loads(canonical(item))}
        for index, item in enumerate(items, 1)
    ]


def root(request: dict[str, Any], language: Literal["de", "en"] = "en", target: str | None = None) -> AdaptiveTask:
    return AdaptiveTask.model_validate_json(
        canonical(
            {
                "format": "latinitas-adaptive-task",
                "version": 1,
                "binding": binding(language),
                "analysis_configuration_sha256": digest("analysis"),
                "target": target,
                "request": {"format": "latinitas-adaptive-request", "version": 1, "language": language, **request},
            }
        )
    )


def form(language: Literal["de", "en"] = "en", recipe: str = "form_translation", **changes: object) -> AdaptiveTask:
    perfect = {"person": "1", "number": "singular", "tense": "perfect", "mood": "indicative", "voice": "active"}
    request: dict[str, Any] = {
        "recipe": recipe,
        "form": {"surface": "amāvī", "features": perfect, "source_role": "perfect_1s"},
        "sense": {"key": "amo-love", "gloss": "love" if language == "en" else "lieben"},
        "evidence": registry(MAPPING, ENTRY, CLTK),
        **changes,
    }
    return root(request, language)


def phrase(text: str, constituents: list[dict[str, Any]], family: str, words: list[str]) -> dict[str, Any]:
    return {"phrase": {"text": text, "family": family, "function_words": words}, "constituents": constituents}


def constituent(
    cid: str, surface: str, start: int, lemma: str, key: str, gloss: str, **features: str
) -> dict[str, Any]:
    return {
        "id": cid,
        "surface": surface,
        "span": {"start": start, "end": start + len(surface)},
        "lemma": lemma,
        "sense": {"key": key, "gloss": gloss},
        "features": features or None,
    }


def temple(language: Literal["de", "en"] = "en") -> AdaptiveTask:
    gloss = "temple" if language == "en" else "Tempel"
    words = constituent("object", "templō", 3, "templum", "templum-temple", gloss, case="ablative", number="singular")
    request = {
        "recipe": "phrase_translation",
        **phrase("in templō", [words], "preposition-noun", ["in"]),
        "contexts": [],
        "evidence": registry(MAPPING, CLTK),
    }
    return root(request, language)


ROSAE = [
    Features(case="genitive", number="singular", gender="feminine"),
    Features(case="nominative", number="plural", gender="feminine"),
    Features(case="dative", number="singular", gender="feminine"),
    Features(case="vocative", number="plural", gender="feminine"),
    Features(case="genitive", number="singular", gender="feminine"),  # Repeated attested reading.
]


def rose(**target: Any) -> AdaptiveTask:
    head = constituent("head", "color", 0, "color", "color-colour", "colour", case="nominative", number="singular")
    dependent = constituent("dependent", "rosae", 6, "rosa", "rosa-rose", "rose", **target)
    request = {
        "recipe": "phrase_recognition",
        **phrase("color rosae", [head, dependent], "noun-genitive", []),
        "target": "dependent",
        "distinction": "case",
        "options": [json.loads(canonical(o)) for o in feature_options(ROSAE)],
        "evidence": registry(MAPPING, CLTK),
    }
    return root(request, target="dependent")


AMICUS = ["amīcus", "amīcī", "amīcō", "amīcum", "amīce", "amīcōrum", "amīcīs", "amīcōs", "amīcō"]


def friend(language: Literal["de", "en"] = "de") -> AdaptiveTask:
    request = {
        "recipe": "phrase_form_cloze",
        "phrase": {"text": "cum ____", "family": "preposition-noun", "function_words": ["cum"]},
        "cue": "amīcus",
        "features": {"case": "ablative", "number": "singular"},
        "options": [json.loads(canonical(o)) for o in surface_options(AMICUS)],
        "evidence": registry(MAPPING, ENTRY),
    }
    return root(request, language, target="object")


def translation(*readings: str, ids: tuple[str, ...] = ("e1",), **changes: object) -> dict[str, Any]:
    return {
        "readings": [{"text": text, "evidence_ids": list(ids)} for text in readings],
        "alternatives": [],
        "objections": [],
        "abstain": None,
        **changes,
    }


def choice(*selected: str, **changes: object) -> dict[str, Any]:
    return {"selected": list(selected), "evidence_ids": ["e2"], "objections": [], "abstain": None, **changes}


HOSTED = Endpoint(
    url="https://api.example.invalid/v1/chat/completions",
    provider="openai",
    model="gpt-4o-mini-2024-07-18",
    locality="hosted",
    credential_ref=None,
)
LOCAL = HOSTED.model_copy(update={"url": "http://127.0.0.1:1/v1/chat/completions", "locality": "local"})
MINIMAX = HOSTED.model_copy(update={"url": "https://api.minimax.io/v1/chat/completions", "model": "MiniMax-M3.1-Flash"})
# The frozen route matrix: hosted Agent native/prompted, then the strict custom readers.
ROUTES = {
    "hosted-native": HOSTED.model_copy(update={"provider": "openai-json-schema"}),
    "hosted-prompted": HOSTED,
    "hosted-minimax": MINIMAX,
    "local-json-schema": LOCAL.model_copy(update={"provider": "openai-json-schema"}),
    "local-openai": LOCAL,
    "ollama": LOCAL.model_copy(update={"provider": "ollama", "url": "http://127.0.0.1:1/api/chat"}),
    "latinitas-json": LOCAL.model_copy(update={"provider": "latinitas-json/1", "url": "http://127.0.0.1:1/infer"}),
}


def reply(endpoint: Endpoint, content: str) -> bytes:
    if endpoint.provider == "latinitas-json/1":
        return content.encode()
    if endpoint.provider == "ollama":
        return canonical({"done": True, "done_reason": "stop", "message": {"content": content}})
    message = {"role": "assistant", "content": content}
    choice_ = {"index": 0, "finish_reason": "stop", "message": message}
    return canonical(
        {"id": "synthetic", "object": "chat.completion", "created": 1, "model": "synthetic", "choices": [choice_]}
    )


def mapped(task: AdaptiveTask, answer: dict[str, Any], endpoint: Endpoint = ROUTES["local-openai"]) -> Any:
    return stage_answer(endpoint, reply(endpoint, json.dumps(answer, ensure_ascii=False)), task)


@pytest.mark.parametrize(
    "language,readings",
    [("en", ("I loved", "I have loved")), ("de", ("ich liebte", "ich habe geliebt"))],
)
def test_form_translation_maps_into_code_owned_assertions(
    language: Literal["de", "en"], readings: tuple[str, str]
) -> None:
    task = form(language)
    result = mapped(task, translation(*readings, ids=("e1", "e3")))
    # The task hash, id, kind and selected sense come from code; cited ids resolve to the exact records.
    assert result.task_sha256 == digest("task")
    assert result.assertions == (
        Assertion(
            id="translation",
            kind="translation",
            value=" / ".join(readings),
            selected_sense="amo-love",
            alternatives=readings[1:],
            evidence=(MAPPING, CLTK),
        ),
    )


def test_ppp_translation_keeps_its_participle_role() -> None:
    participle = {"surface": "laudātus", "features": {"tense": "perfect", "voice": "passive"}, "source_role": "ppp"}
    task = form("de", "ppp_translation", form=participle, sense={"key": "laudo-praise", "gloss": "loben"})
    assert mapped(task, translation("gelobt")).assertions[0].value == "gelobt"
    with pytest.raises(ValidationError):
        form("de", "ppp_translation")  # A perfect_1s form is not a PPP task.


MISPLACED = {"text": "I loved", "evidence_ids": [], "reason": "known name in the wrong object"}


@pytest.mark.parametrize(
    "answer,outcome",
    [
        # Malformed shapes stay correctable: one string joining readings, an empty answer, JSON inside a string.
        (translation("I loved / I have loved"), "malformed"),
        (translation(json.dumps(["I loved", "I have loved"])), "text"),
        (translation(), "malformed"),
        ({**translation("I loved"), "readings": json.dumps([{"text": "I loved", "evidence_ids": []}])}, "malformed"),
        # Fields outside the recipe schema, wherever their names occur elsewhere, stop before any correction.
        (translation("I loved", sense="amo-like"), "preflight"),
        (translation("I loved", task_sha256=digest("task")), "preflight"),
        ({**translation("I loved"), "readings": [{"text": "I loved", "evidence_ids": [], "source": "x"}]}, "preflight"),
        (translation("I loved", surface="amō"), "preflight"),
        (translation("I loved", text="I loved"), "preflight"),
        (translation("I loved", evidence_ids=["e1"]), "preflight"),
        ({**translation("I loved"), "readings": [MISPLACED]}, "preflight"),
        (translation("I loved", abstain={"reason": "unclear", "text": "x"}), "preflight"),
        # An unknown evidence id is well-formed until code resolves it against the registry.
        (translation("I loved", ids=("e9",)), "mapping"),
    ],
)
def test_malformed_and_terminal_translation_answers(answer: dict[str, Any], outcome: str) -> None:
    task = form()
    for name in ("local-openai", "ollama", "latinitas-json"):
        if outcome == "text":
            # A JSON-looking reading is only text: never decoded into structure.
            assert mapped(task, answer, ROUTES[name]).assertions[0].value == answer["readings"][0]["text"]
            continue
        with pytest.raises(ValueError) as raised:
            mapped(task, answer, ROUTES[name])
        assert isinstance(raised.value, ContractViolation) == (outcome != "malformed")
    hosted = ROUTES["hosted-native"]
    raw = reply(hosted, json.dumps(answer, ensure_ascii=False))
    if outcome == "preflight":
        # The hosted preflight stops before Pydantic AI may treat the answer as correctable.
        with pytest.raises(ChainStop) as stopped:
            chain_content(raw, task)
        assert stopped.value.reason in ("contract_violation", "identity_override")
    else:
        assert chain_content(raw, task) == json.dumps(answer, ensure_ascii=False)


@pytest.mark.parametrize("language,text,role", [("en", "in the temple", "place"), ("de", "im Tempel", "Ort")])
def test_phrase_translation_binds_role_senses_and_contributions(
    language: Literal["de", "en"], text: str, role: str
) -> None:
    task = temple(language)
    answer = translation(text)
    answer["readings"][0]["role_contributions"] = [{"constituent_id": "object", "text": role}]
    result = mapped(task, answer)
    assertions = {a.id: a for a in result.assertions}
    assert set(assertions) == {"translation", "roles"}
    assert assertions["translation"].value == text
    assert assertions["translation"].selected_sense == canonical({"object": "templum-temple"}).decode()
    assert json.loads(assertions["roles"].value) == [{"object": role}]
    for contributions, error in (
        ([{"constituent_id": "head", "text": role}], ContractViolation),
        ([], ValueError),
        ([{"constituent_id": "object", "text": role}] * 2, ValueError),
    ):
        answer["readings"][0]["role_contributions"] = contributions
        with pytest.raises(error):
            mapped(task, answer)


def test_phrase_recognition_selects_code_prepared_options_without_target_features() -> None:
    task = rose()
    # Deduplicated and ordered by content in Features field order (case first), never by the bound reading.
    assert isinstance(task.request, PhraseRecognitionRequest)
    options = task.request.options
    assert all(isinstance(o, FeatureOption) for o in options)
    assert [o.features.case for o in options] == ["dative", "genitive", "nominative", "vocative"]
    assert [o.id for o in options] == ["o1", "o2", "o3", "o4"]
    sent = json.loads(canonical(task.request))
    assert next(c for c in sent["constituents"] if c["id"] == "dependent")["features"] is None
    answer = {**choice("o2"), "contribution": "genitive attribute of color"}
    assertions = {a.id: a for a in mapped(task, answer).assertions}
    assert json.loads(assertions["target-features"].value) == {
        "target": "dependent",
        "readings": [{"case": "genitive", "number": "singular", "gender": "feminine"}],
    }
    assert assertions["target-contribution"].value == "genitive attribute of color"
    with pytest.raises(ContractViolation):
        mapped(task, {**answer, "selected": ["o5"]})
    for invalid in ([], ["o2", "o2"]):
        with pytest.raises(ValueError):
            mapped(task, {**answer, "selected": invalid})
    # A request that copies the bound target features is a projection leak, not a valid task.
    with pytest.raises(ValidationError):
        rose(case="genitive", number="singular", gender="feminine")
    request = json.loads(canonical(task.request))
    dative, genitive = (o["features"] for o in request["options"][:2])
    head, dependent = request["constituents"]
    changes: tuple[dict[str, Any], ...] = (
        # Hand-ordered options that put the bound reading first, and a target that names no constituent.
        {"options": [{"id": "o1", "features": genitive}, {"id": "o2", "features": dative}]},
        {"target": "object", "constituents": [head, {**dependent, "features": head["features"]}]},
        # Two constituents with one id would collapse their roles in the mapping.
        {"constituents": [{**head, "id": "dependent"}, dependent]},
    )
    for changed in changes:
        with pytest.raises(ValidationError):
            root({**request, **changed}, target=changed.get("target", "dependent"))


def test_phrase_cloze_keeps_exact_quantities_and_one_choice() -> None:
    task = friend()
    assert isinstance(task.request, PhraseClozeRequest)
    assert all(isinstance(o, SurfaceOption) for o in task.request.options)
    surfaces = [o.surface for o in task.request.options]
    # Ordered by code point with exact macrons and no normalization.
    assert surfaces == ["amīce", "amīcum", "amīcus", "amīcī", "amīcīs", "amīcō", "amīcōrum", "amīcōs"]
    sent = canonical(task.request).decode()
    assert "____" in sent and "features" not in json.loads(sent)["options"][0]
    assertions = mapped(task, choice("o6")).assertions
    assert [(a.id, a.kind, json.loads(a.value)) for a in assertions] == [
        ("target-surface", "label", {"target": "object", "surface": "amīcō"})
    ]
    # Wrong Latin stays a typed answer for the comparison gates, never rewritten here.
    assert json.loads(mapped(task, choice("o1")).assertions[0].value)["surface"] == "amīce"
    with pytest.raises(ValueError):
        mapped(task, choice("o6", "o2"))
    with pytest.raises(ContractViolation):
        mapped(task, choice("o99"))
    request = json.loads(canonical(task.request))
    with pytest.raises(ValidationError):
        # Hand-ordered options with the hidden surface first are a preparation defect.
        root(
            {**request, "options": [{"id": "o1", "surface": "amīcō"}, {"id": "o2", "surface": "amīce"}]},
            target="object",
        )


@pytest.mark.parametrize("task", [form(), temple(), rose(), friend()], ids=lambda t: t.request.recipe)
def test_abstention_is_terminal_not_malformed(task: AdaptiveTask) -> None:
    empty: dict[str, Any] = (
        {"readings": [], "alternatives": [], "objections": []}
        if "translation" in task.request.recipe
        else {"selected": [], "evidence_ids": [], "objections": []}
    )
    if task.request.recipe == "phrase_recognition":
        empty["contribution"] = "unknown"
    for endpoint in (ROUTES["local-openai"], ROUTES["hosted-prompted"]):
        with pytest.raises(Abstained) as raised:
            mapped(task, {**empty, "abstain": {"reason": "evidence does not determine the form"}}, endpoint)
        assert raised.value.reason == "evidence does not determine the form"


@pytest.mark.parametrize("recipe", sorted(ANSWER_TYPES))
def test_answer_schemas_survive_the_strict_openai_projection(recipe: str) -> None:
    schema = ANSWER_TYPES[recipe].model_json_schema()
    projected = OpenAIJsonSchemaTransformer(schema, strict=True).walk()

    def objects(node: Any) -> list[tuple[str, frozenset[str]]]:
        found = []
        if isinstance(node, dict):
            if node.get("type") == "object":
                found.append((node.get("title", "?"), frozenset(node.get("properties", {}))))
            for value in node.values():
                found.extend(objects(value))
        elif isinstance(node, list):
            for value in node:
                found.extend(objects(value))
        return found

    original = objects(schema)
    # No free-key map: every object keeps its properties, so strict output cannot empty one silently.
    assert all(properties for _, properties in original)
    assert strict_carriable(projected)
    assert "abstain" in schema["required"]


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_every_route_carries_the_projected_request_and_nested_schema(route: str) -> None:
    endpoint = ROUTES[route]
    task = rose()
    body = json.loads(stage_body(endpoint, task, "proposal", 2048))
    if endpoint.provider == "latinitas-json/1":
        sent, instruction = body["task"], body["instruction"] + body["prompt_version"]
    else:
        system, user = body["messages"]
        sent, instruction = json.loads(user["content"]), system["content"]
    assert sent == json.loads(canonical(task.request))
    for hidden in ("task_sha256", "binding", "assertions", "objective", "analysis_configuration_sha256"):
        assert hidden not in json.dumps(sent)
    assert "adaptive-proposal/1" in instruction and "proposal/3" not in instruction.replace("adaptive-proposal/1", "")
    counter = json.loads(stage_body(endpoint, task, "counter_check", 2048))
    assert "adaptive-blind/1" in canonical(counter).decode()
    if endpoint.provider == "openai-json-schema":
        schema = body["response_format"]["json_schema"]["schema"]
        assert body["response_format"]["json_schema"]["strict"] is True
        assert set(schema["properties"]) == {"selected", "contribution", "evidence_ids", "objections", "abstain"}
    elif endpoint.provider == "ollama":
        assert body["format"] == ANSWER_TYPES["phrase_recognition"].model_json_schema()
    elif endpoint == MINIMAX:
        assert "response_format" not in body
    elif endpoint.provider == "openai":
        assert body["response_format"] == {"type": "json_object"}


@pytest.mark.parametrize("route", ["hosted-native", "hosted-prompted"])
def test_the_agent_validates_nested_output(route: str) -> None:
    from latinitas_cards import hosted_agent

    endpoint, task = ROUTES[route], rose()
    route_profile = hosted_route(endpoint)
    assert route_profile is not None
    answer = json.dumps({**choice("o2"), "contribution": "genitive attribute"})
    agent = hosted_agent._agent(endpoint, route_profile, task, 0, lambda body: reply(endpoint, answer))
    output = agent.run_sync(canonical(task.request).decode()).output
    assert output == ANSWER_TYPES["phrase_recognition"].read_json(answer)


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_request_byte_cap_applies_on_every_route(route: str) -> None:
    contexts = [f"Exercise context {index}: " + "x" * 480 for index in range(40)]
    task = temple()
    oversized = root({**json.loads(canonical(task.request)), "contexts": contexts})
    with pytest.raises(ChainStop) as stopped:
        stage_body(ROUTES[route], oversized, "proposal", 2048)
    assert stopped.value.reason == "request_byte_limit"


def test_a_projection_that_drops_fields_is_rejected_before_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    class FreeKeys(Answer):
        readings: dict[str, str]

    monkeypatch.setitem(ANSWER_TYPES, "form_translation", FreeKeys)
    with pytest.raises(ChainStop) as stopped:
        stage_body(ROUTES["local-json-schema"], form(), "proposal", 2048)
    assert stopped.value.reason == "unsupported_output_schema"


def test_mapped_ids_never_replace_rule_owned_card_claims() -> None:
    rule_owned = {"source", "target", "rendered", "construction", "explanation", "stem", "caveat-0"}
    answers = {
        "form_translation": (form(), translation("I loved")),
        "phrase_translation": (
            temple(),
            {
                **translation("in the temple"),
                "readings": [
                    {
                        "text": "in the temple",
                        "role_contributions": [{"constituent_id": "object", "text": "place"}],
                        "evidence_ids": [],
                    }
                ],
            },
        ),
        "phrase_recognition": (rose(), {**choice("o2"), "contribution": "attribute"}),
        "phrase_form_cloze": (friend(), choice("o6")),
    }
    for task, answer in answers.values():
        assert not {a.id for a in mapped(task, answer).assertions} & rule_owned
    # A model cannot delete a required caveat: the answer has no such field.
    with pytest.raises(ContractViolation):
        mapped(form(), translation("I loved", caveats=[]))


def test_graph_and_versions_successors() -> None:
    stage = {
        "endpoint_sha256": digest("endpoint"),
        "route_sha256": digest("route"),
        "request_schema_sha256": adaptive_recipes.schema_sha256(adaptive_recipes.REQUEST_TYPES["phrase_recognition"]),
        "answer_schema_sha256": adaptive_recipes.schema_sha256(ANSWER_TYPES["phrase_recognition"]),
        "max_corrections": 2,
        "max_presend_retries": 2,
        "max_stage_seconds": 600,
        "feedback": "allowlisted-validation-feedback/1",
        "history": "append-admitted-answer-and-feedback/1",
    }
    stages = [
        {**stage, "name": "propose", "role": "proposal", "prompt": "adaptive-proposal/1"},
        {**stage, "name": "counter_check", "role": "counter_check", "prompt": "adaptive-blind/1"},
    ]
    graph: dict[str, Any] = {
        "format": "latinitas-adaptive-graph",
        "version": 1,
        "recipe": "phrase_recognition",
        "recipe_contract": "adaptive-recipes/1",
        "interpretation": "unused",
        "analysis_configuration_sha256": digest("analysis"),
        "mapper": "adaptive-assertions/1",
        "max_request_bytes": 16384,
        "max_card_sends": 6,
        "max_card_attempts": 18,
        "stages": stages,
    }
    hosted = AdaptiveGraph.read_json(canonical(graph))
    local = [{**s, "max_corrections": 0} for s in stages]
    AdaptiveGraph.read_json(canonical({**graph, "stages": local, "max_card_sends": 2, "max_card_attempts": 6}))
    for invalid in (
        {**graph, "interpretation": "used"},
        {**graph, "max_card_sends": 9, "max_card_attempts": 27},
        {**graph, "stages": stages[:1], "max_card_sends": 3, "max_card_attempts": 9},
        {**graph, "stages": stages[::-1]},
        {**graph, "stages": [{**stages[0], "role": "counter_check"}, stages[1]]},
        {**graph, "stages": [{**stages[0], "prompt": "proposal/3"}, stages[1]]},
        {**graph, "recipe": "form_recognition"},  # Rule-only recipes have no model stage.
        # Each stage discloses its own recipe's schema identities.
        {**graph, "stages": [{**stages[0], "answer_schema_sha256": stage["request_schema_sha256"]}, stages[1]]},
        {**graph, "recipe": "phrase_form_cloze"},
        {**graph, "recipe": "form_translation", "stages": [], "max_card_sends": 0, "max_card_attempts": 0},
    ):
        with pytest.raises(ValueError):
            AdaptiveGraph.read_json(canonical(invalid))
    for zero_call in ("form_recognition", "phrase_recognition"):  # Rule-only or reference-solved.
        AdaptiveGraph.read_json(
            canonical({**graph, "recipe": zero_call, "stages": [], "max_card_sends": 0, "max_card_attempts": 0})
        )
    base = Versions(
        producer="grammar-recipes/1:x",
        analyzer="bounded-inflection/1",
        proposal_prompt="proposal/3",
        counter_prompt="blind/3",
        checker="grammar-card/1:x",
        comparison="source-role-comparison/1:x",
        policy="v050-disabled",
        policy_sha256=digest("policy"),
        proposal_model="synthetic",
        counter_model="synthetic",
    )
    versions = adaptive_versions(base, hosted, "cltk-latin/2:" + digest("config"))
    assert versions.producer.startswith("adaptive-chain/1:") and versions.analyzer.startswith("cltk-latin/2:")
    assert (versions.proposal_prompt, versions.counter_prompt) == ("adaptive-proposal/1", "adaptive-blind/1")
    assert versions.comparison == "latinitas-adaptive-comparison/1"
    assert (versions.checker, versions.policy, versions.proposal_model) == (base.checker, base.policy, "synthetic")
    other = hosted.model_copy(update={"analysis_configuration_sha256": digest("other")})
    assert adaptive_versions(base, other, versions.analyzer).producer != versions.producer
    with pytest.raises(ValueError):
        adaptive_versions(base, hosted, "cltk-latin/1:" + digest("config"))
    # The run's config digest commits every disclosed graph in recipe/graph-hash order.
    assert adaptive_recipes.graph_commitments((other, hosted)) == adaptive_recipes.graph_commitments((hosted, other))


def test_profile_v4_keeps_v3_keys_and_needs_execution_v2_before_any_call(tmp_path: Any) -> None:
    from grammar_pipeline_test import runner, write
    from production_presentation_test import production_fixture

    from latinitas_cards.cli import app
    from latinitas_cards.pipeline_profile import PipelineProfile

    profile, objectives = production_fixture(tmp_path)
    v3 = json.loads(profile.read_bytes())
    write(profile, {**v3, "version": 4})
    loaded = PipelineProfile.read_json(profile.read_bytes())
    # Exactly v3's keys: the omitted presentation defaults and is always serialized.
    assert json.loads(canonical(loaded)) == {**v3, "version": 4, "production_presentation": "answer-only"}
    for invalid in (
        {**v3, "version": 4, "processing": {k: v for k, v in v3["processing"].items() if k != "mode"}},
        {**v3, "version": 4, "production_presentation": "all-details"},
        {**v3, "version": 4, "unexpected": True},
    ):
        with pytest.raises(ValueError):
            PipelineProfile.read_json(canonical(invalid))
    for command in ("adapt", "run"):
        arguments = ["pipeline", command, "--profile", str(profile), "--objectives", str(objectives)]
        if command == "adapt":
            arguments[2:2] = ["--kind", "phrase-inputs"]
        result = runner.invoke(app, [*arguments, "--output", str(tmp_path / command), "--json"])
        # v4 cards bind an execution-v2 analysis configuration: never legacy Versions or prompts without one.
        expected = "prepared execution-v2 run" if command == "adapt" else "execution v2 requires --library-resources"
        assert result.exit_code != 0 and expected in result.output
        assert not (tmp_path / command).exists()


def test_extra_keys_inside_invalid_json_stop_before_any_correction() -> None:
    hosted, task = ROUTES["hosted-native"], form()
    truncated = '{"readings": [{"text": "I loved", "evidence_ids": ["e1"]}], "alternatives": ['
    # Repairable syntax with only schema keys stays correctable; an extra key is terminal even unparsed.
    assert chain_content(reply(hosted, truncated), task) == truncated
    with pytest.raises(ChainStop) as stopped:
        chain_content(reply(hosted, truncated.replace('"alternatives"', '"sense": "x", "alternatives"')), task)
    assert stopped.value.reason == "contract_violation"


def test_independently_authored_cases_in_both_languages() -> None:
    # monuistī: perfect 2nd singular of moneō "warn", both tense renderings in each language.
    perfect = {"person": "2", "number": "singular", "tense": "perfect", "mood": "indicative", "voice": "active"}
    cases: tuple[tuple[Literal["de", "en"], str, tuple[str, str]], ...] = (
        ("en", "warn", ("you warned", "you have warned")),
        ("de", "mahnen", ("du mahntest", "du hast gemahnt")),
    )
    for language, gloss, readings in cases:
        task = form(
            language,
            form={"surface": "monuistī", "features": perfect, "source_role": "perfect_2s"},
            sense={"key": "moneo-warn", "gloss": gloss},
        )
        (assertion,) = mapped(task, translation(*readings)).assertions
        assert (assertion.value, assertion.selected_sense) == (" / ".join(readings), "moneo-warn")
    # dōna deae in German: options typed in by hand in case order dative < genitive < nominative < vocative.
    gift = constituent("head", "dōna", 0, "dōnum", "donum-gift", "Geschenk", case="nominative", number="plural")
    goddess = constituent("dependent", "deae", 5, "dea", "dea-goddess", "Göttin")
    options = [
        {"id": f"o{i}", "features": {"case": case, "number": number, "gender": "feminine"}}
        for i, (case, number) in enumerate(
            (("dative", "singular"), ("genitive", "singular"), ("nominative", "plural"), ("vocative", "plural")), 1
        )
    ]
    request = {
        "recipe": "phrase_recognition",
        **phrase("dōna deae", [gift, goddess], "noun-genitive", []),
        "target": "dependent",
        "distinction": "case",
        "options": options,
        "evidence": registry(MAPPING, CLTK),
    }
    answer = {**choice("o2"), "contribution": "Genitivattribut zu dōna"}
    readings = mapped(root(request, "de", target="dependent"), answer).assertions[0]
    assert json.loads(readings.value)["readings"] == [{"case": "genitive", "number": "singular", "gender": "feminine"}]
    # sine ____ with cue puella in English: surfaces typed in by code point, macrons kept (ā U+0101 < ī U+012B).
    surfaces = ["puella", "puellae", "puellam", "puellā", "puellārum", "puellās", "puellīs"]
    cloze = {
        "recipe": "phrase_form_cloze",
        "phrase": {"text": "sine ____", "family": "preposition-noun", "function_words": ["sine"]},
        "cue": "puella",
        "features": {"case": "ablative", "number": "singular"},
        "options": [{"id": f"o{i}", "surface": s} for i, s in enumerate(surfaces, 1)],
        "evidence": registry(MAPPING, ENTRY),
    }
    (filled,) = mapped(root(cloze, "en", target="object"), choice("o4")).assertions
    assert json.loads(filled.value) == {"target": "object", "surface": "puellā"}
