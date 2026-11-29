"""Research classification uses stock disabled policy and real saved proof readers."""

import json
from pathlib import Path
from typing import Any

import pytest
from grammar_pipeline_test import call, configure_pipeline_http, rebind, synthetic_pipeline_http, write
from meaning_evidence_test import captured_answer, meaning_fixture


@pytest.mark.parametrize(
    "family,language,output_cap", [("form", "de", 2048), ("verb-noun", "en", 2048), ("verb-noun", "en", 8192)]
)
def test_research_complete_card_and_denial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, language: str, family: str, output_cap: int
) -> None:
    import grammar_pipeline_test as fixtures

    from latinitas_cards.acceptance import load_acceptance
    from latinitas_cards.pipeline_consumers import current_cards, load_run
    from latinitas_cards.research_classification import classify, read, save

    invocations: list[dict[str, Any]] = []

    def answer(body: dict[str, Any]) -> bytes:
        result = captured_answer(body, paraphrase=bool(invocations))
        invocations.append(body)
        if family == "verb-noun":
            wrapper = json.loads(result)
            choice = wrapper["choices"][0]
            text = choice["message"]["content"]
            # Fixture service counts pairs of UTF-8 bytes, not hosted model tokens.
            tokens = (len(text.encode()) + 1) // 2
            assert 2048 < tokens <= 8192
            if tokens > body["max_tokens"]:
                choice["finish_reason"] = "length"
                choice["message"]["content"] = text[:100]
                result = json.dumps(wrapper).encode()
        return result

    monkeypatch.setattr(fixtures, "provider_answer", answer)
    profile, objectives = meaning_fixture(tmp_path, language, family)
    if family == "form":
        data = json.loads((tmp_path / "inputs.json").read_text())
        data["entries"][0]["forms"] = data["entries"][0]["forms"][:1]
        rebind(profile, data)
    with synthetic_pipeline_http() as (url, sent, _):
        configure_pipeline_http(profile, url)
        settings = json.loads(profile.read_text())
        settings["selection"]["entries"] = ["v"] if family == "form" else []
        if output_cap != 2048:
            settings["processing"]["max_output_tokens"] = output_cap
        write(profile, settings)
        output = tmp_path / "workflow"
        report = call("run", "--profile", str(profile), "--objectives", str(objectives), "--output", str(output))
        root = output / "run"
        assert all(wire["max_tokens"] == output_cap for wire in sent)
        records = classify(root)
        assert len(records) == 1
        record = records[0]
        if family == "verb-noun" and output_cap == 2048:
            assert len(sent) == 1
            assert record.classification == "would_withhold"
            assert report["provider_calls"][0]["state"] == "failed"
            assert report["file_export"]["exported"] == 0
            return
        assert not record.failures
        assert len(record.obligations) == len(record.assertions)
        if family == "form":
            # Only the typed addition is model-checked; T-260 routes rule-owned assertions.
            assert record.classification == "would_withhold", record
            by_id = {o.assertion_id: o for o in record.obligations}
            assert by_id.pop("translation").result == "pass"
            assert all(o.result == "withhold" and "missing_blind_model" in o.reasons for o in by_id.values())
        else:
            assert record.classification == "would_accept", record
            assert all(o.result == "pass" and o.checks for o in record.obligations)
            assert all(c.result == "pass" for c in record.checks)
        assert len(sent) == 2
        assert sent[0]["messages"][1]["content"] == sent[1]["messages"][1]["content"]
        destination = tmp_path / "research.json"
        save(destination, record)
        assert read(root, destination) == record
        with pytest.raises(ValueError):
            load_acceptance(destination)
        run = load_run(root)
        card = current_cards(profile, run.profile, run.objectives, root)[0][0]
        production = card.claims.decisions[0]
        assert production.reader.preview(production.path)["reason"] == "policy_not_enabled"
        with pytest.raises(ValueError, match="policy_not_enabled"):
            production.reader.export(production.path)
        with pytest.raises(ValueError):
            production.reader.export(destination)
        assert report["file_export"]["exported"] == 0
    assert call("resume", "--run", str(root))["file_export"]["exported"] == 0
    assert read(root, destination) == record
    response = next(root.rglob("*.response.json"))
    before = response.read_bytes()
    response.write_bytes(before + b" ")
    damaged = classify(root)[0]
    assert damaged.classification == "unscorable"
    assert len(damaged.obligations) == len(record.assertions)
    assert damaged.failures
    with pytest.raises(ValueError):
        read(root, destination)
    if family == "form" and language == "de":
        unscorable = tmp_path / "unscorable.json"
        save(unscorable, damaged)
        with pytest.raises(ValueError, match="unscorable"):
            read(root, unscorable)
    response.write_bytes(before)
    assert read(root, destination) == record
    if family == "form" and language == "de":
        from latinitas_cards.acceptance_records import canonical

        saved = destination.read_bytes()
        for field, value in (
            ("implementation_sha256", "0" * 64),
            ("support_registry_sha256", "1" * 64),
            ("obligations", []),
            ("classification", "would_accept"),
        ):
            raw = json.loads(saved)
            raw[field] = value
            destination.write_bytes(canonical(raw))
            with pytest.raises(ValueError):
                read(root, destination)
        destination.write_bytes(saved)
        request = next(root.rglob("*.request.json"))
        index = root / "stage-index.json"
        for path in (request, index):
            original = path.read_bytes()
            path.write_bytes(original + b" " if path == request else b"{}")
            with pytest.raises(ValueError):
                read(root, destination)
            path.write_bytes(original)
            assert read(root, destination) == record
        original = index.read_bytes()
        raw_index = json.loads(original)
        counter_key = next(k for k in raw_index if k.startswith("counter_check/"))
        index_value: object
        for index_value in ([], {**raw_index, counter_key: None}, {**raw_index, counter_key: ""}):
            index.write_bytes(canonical(index_value))
            damaged_records = classify(root)
            assert len(damaged_records) == 1
            assert damaged_records[0].classification == "unscorable"
            assert damaged_records[0].assertions == record.assertions
            assert [o.assertion_id for o in damaged_records[0].obligations] == [a.id for a in record.assertions]
            index.write_bytes(original)
            assert read(root, destination) == record


@pytest.mark.parametrize("case", ["contradiction", "compatible_alternatives", "ambiguous", "incomplete", "unsupported"])
def test_research_retains_every_failed_slot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    import grammar_pipeline_test as fixtures

    from latinitas_cards.acceptance_records import canonical
    from latinitas_cards.pipeline_consumers import current_cards, load_run
    from latinitas_cards.pipeline_orchestration import read_source_comparison
    from latinitas_cards.research_classification import classify

    def answer(body: dict[str, Any]) -> bytes:
        wrapper = json.loads(captured_answer(body))
        response = json.loads(wrapper["choices"][0]["message"]["content"])
        if case == "incomplete":
            response["additions"]["translation"] = None
        else:
            response["additions"]["translation"]["readings"] = {
                "contradiction": ["we love"],
                "compatible_alternatives": ["I feel love"],
                "ambiguous": ["I love", "we love"],
                "unsupported": ["An uninterpreted utterance."],
            }[case]
        wrapper["choices"][0]["message"]["content"] = canonical(response).decode()
        return canonical(wrapper)

    monkeypatch.setattr(fixtures, "provider_answer", answer)
    profile, objectives = meaning_fixture(tmp_path, "en")
    data = json.loads((tmp_path / "inputs.json").read_text())
    data["entries"][0]["forms"] = data["entries"][0]["forms"][:1]
    rebind(profile, data)
    with synthetic_pipeline_http() as (url, sent, _):
        configure_pipeline_http(profile, url)
        settings = json.loads(profile.read_text())
        settings["selection"]["entries"] = ["v"]
        settings["processing"]["max_output_tokens"] = 8192
        write(profile, settings)
        output = tmp_path / "workflow"
        report = call("run", "--profile", str(profile), "--objectives", str(objectives), "--output", str(output))
        root = output / "run"
        run = load_run(root)
        card = current_cards(profile, run.profile, run.objectives, root)[0][0]
        proof = read_source_comparison(root, card)
        if case == "incomplete":
            # Omitting a requested addition is a processing failure before any blind call.
            assert proof is None and len(sent) == 1
            assert [(c["state"], c["reason"]) for c in report["provider_calls"]] == [("failed", "contract_violation")]
            assert classify(root)[0].classification == "would_withhold"
            return
        assert proof is not None and proof["relation"] != "equivalent", proof
        comparisons = {c["assertion_id"]: c for c in json.loads(canonical(proof))["comparisons"]}
        assert comparisons["source"]["relation"] == comparisons["target"]["relation"] == "unresolved"
        assert "not_requested_from_model" in comparisons["target"]["check"]["objections"]
        translation = comparisons["translation"]
        expected = "unresolved" if case in ("ambiguous", "unsupported") else case
        assert translation["relation"] == expected
        reason = "bounded_meaning_" + ("unresolved" if case == "unsupported" else case)
        assert reason in translation["check"]["objections"]
        record = classify(root)[0]
        assert record.classification == "would_withhold"
        assert [o.assertion_id for o in record.obligations] == [a.id for a in record.assertions]
        target = next(o for o in record.obligations if o.assertion_id == "translation")
        assert target.result == "withhold"
        semantic = next(c for c in target.checks if c.method == "semantic_comparison")
        assert semantic.result == ("fail" if case == "contradiction" else "unresolved")
        expected_reason = "bounded_meaning_unresolved" if case == "unsupported" else "bounded_meaning_" + case
        assert expected_reason in target.reasons
        assert report["file_export"]["exported"] == 0 and len(sent) == 2
    assert read_source_comparison(root, card) == proof


def test_research_readable_application_negative_is_not_processing_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import grammar_pipeline_test as fixtures

    from latinitas_cards.research_classification import classify

    monkeypatch.setattr(fixtures, "provider_answer", captured_answer)
    profile, objectives = meaning_fixture(tmp_path, "en")
    data = json.loads((tmp_path / "inputs.json").read_text())
    data["entries"][0]["forms"] = data["entries"][0]["forms"][:1]
    rebind(profile, data)
    raw = json.loads(objectives.read_text())
    raw["forms"][0]["context"] = "an additional context without qualified applicability"
    write(objectives, raw)
    with synthetic_pipeline_http() as (url, sent, _):
        configure_pipeline_http(profile, url)
        settings = json.loads(profile.read_text())
        settings["selection"]["entries"] = ["v"]
        write(profile, settings)
        output = tmp_path / "workflow"
        report = call("run", "--profile", str(profile), "--objectives", str(objectives), "--output", str(output))
        record = classify(output / "run")[0]
        assert len(sent) == 2 and report["file_export"]["exported"] == 0
        assert record.classification == "would_withhold"
        assert not record.failures
        assert any(c.result == "not_applicable" for c in record.checks if c.method == "rule")
        assert any(o.result == "withhold" for o in record.obligations)
        assert all(o.result != "unscorable" for o in record.obligations)
