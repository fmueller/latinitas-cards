"""The approved §14 vectors, run against the rule module and the shared records."""

import ast
import json
import sys
from pathlib import Path
from typing import Any

import pytest

import latinitas_cards.delegated_rules as rules
from latinitas_cards.acceptance_records import Acceptance, canonical, digest
from latinitas_cards.delegation_records import (
    CheckingPolicy,
    DelegatedAcceptance,
    Mandate,
    NamedText,
    Projection,
    Revocation,
)

VECTORS: dict[str, Any] = json.loads(
    (Path(__file__).parents[2] / "docs/examples/v0.5.1-contracts/delegated-review.json").read_bytes()
)
NOW = "2026-12-25T00:00:00Z"


def edited(value: Any, change: list[Any] | None) -> Any:
    value = json.loads(json.dumps(value))
    if change:
        *parents, last = change[0]
        target = value
        for key in parents:
            target = target[key]
        target[last] = change[1]
    return value


def sealed(value: dict[str, Any], key: str) -> dict[str, Any]:
    return {**value, key: digest({k: v for k, v in value.items() if k != key})}


def texts(items: Any) -> tuple[NamedText, ...]:
    return tuple(NamedText.read_json(canonical(i)) for i in items)


def assess(case: dict[str, Any]) -> rules.Verdict:
    """Build today's facts for one vector the way a caller would, then ask the rule module."""
    raw = VECTORS["decisions"][case["decision"]]
    kind = raw["projection"]["input_kind"]
    facts = case.get("facts_set") or VECTORS["facts"][kind]
    mandates = [VECTORS[name] for name in case.get("mandates", ["mandate"])]
    decision = edited(raw, case.get("decision_set"))
    if "mandate_set" in case:
        mandates = [sealed({**mandates[0], **case["mandate_set"]}, "mandate_id")]
        decision["mandate_id"] = mandates[0]["mandate_id"]
    if case.get("reseal", True):
        decision = sealed(decision, "decision_id")
    if "mandate_damage" in case:
        mandates[0] = {**mandates[0], **case["mandate_damage"]}
    if "other_mandate_damage" in case:
        mandates[1] = sealed({**mandates[1], **case["other_mandate_damage"]}, "mandate_id")
    revocations = [{**VECTORS["revocation"], **case.get("revocation_set", {})}] if case.get("revoked") else []

    damaged = case.get("damage", False) or facts["human_file_damaged"]
    records = []
    try:
        records.append(DelegatedAcceptance.read_json(canonical(decision)))
    except ValueError:
        damaged = True
    records += [DelegatedAcceptance.read_json(canonical(VECTORS["decisions"][n])) for n in case.get("also_stored", ())]
    readable, revoked, store_damaged = {}, [], False
    for value in mandates:
        try:
            readable[value["mandate_id"]] = Mandate.read_json(canonical(value))
        except ValueError:
            store_damaged = True
    for value in revocations:
        try:
            revoked.append(Revocation.read_json(canonical(value)))
        except ValueError:
            store_damaged = True

    base = edited(raw["projection"], case.get("projection_set"))

    def project(excerpts: tuple[NamedText, ...]) -> Projection:
        source = (
            {
                "source_sha256": digest(
                    {"namespace": facts["namespace"], "provenance": facts["provenance"], "material": excerpts}
                )
            }
            if kind == "authored"
            else {}
        )
        return Projection.read_json(canonical({**base, **source}))

    def state(value: Any) -> rules.AnalysisState | None:
        return rules.AnalysisState(**value) if value else None

    analysis = facts["analysis"]
    reference = [
        {**r, "text": case["reference_text"]} if "reference_text" in case else r for r in VECTORS["references"]
    ]
    card = rules.Card(
        source=rules.SourceFacts(
            run_id=facts["run_id"],
            source_type=facts["source_type"],
            file_sha256=facts["file_sha256"],
            adjacent_scope=facts["adjacent_scope"],
            uses_adjacent_identity_file=facts["uses_adjacent_identity_file"],
            stream_id=facts["stream_id"],
            namespace=facts["namespace"],
            paths=(facts["path"],) if facts["path"] else (),
            item_tags=tuple(facts.get("item_tags", ())),
        ),
        project=project,
        policy=CheckingPolicy.read_json(canonical(edited(VECTORS["policies"][kind], case.get("policy_set")))),
        references=texts(reference),
        fields=texts([VECTORS["source_material"][kind]]) if kind == "pipeline" else (),
        analysis=rules.AnalysisFacts(
            state(analysis["stored"]), state(analysis["current"]), analysis["intact_complete_and_permitted"]
        )
        if analysis
        else None,
    )
    humans = tuple(Acceptance.read_json(canonical(VECTORS["human_records"][n])) for n in case.get("human", ()))
    stored = rules.Stored(tuple(records), humans, damaged)
    authority = rules.Authority(readable, tuple(revoked), store_damaged, NOW)
    return rules.assess(card, stored, authority)


@pytest.mark.parametrize("case", VECTORS["accepted_cases"], ids=lambda c: c["name"])
def test_eligible_vector_is_accepted(case: dict[str, Any]) -> None:
    verdict = assess(case)
    assert verdict.reason == "accepted" and verdict.decision is not None
    assert verdict.decision.decision_id == VECTORS["decisions"][case["decision"]]["decision_id"]


@pytest.mark.parametrize("case", VECTORS["invalid"], ids=lambda c: c["name"])
def test_refused_vector_gives_its_first_code(case: dict[str, Any]) -> None:
    verdict = assess(case)
    assert (verdict.reason, verdict.decision) == (case["breaks"], None)


def test_refusal_and_objections_are_named_whichever_code_is_given() -> None:
    verdict = assess(
        {
            "decision": "pipeline",
            "mandates": [],
            "human": ["refused"],
            "also_stored": ["objection_open", "reviewer_was_author_of_old_wording"],
            "facts_set": {**VECTORS["facts"]["pipeline"], "human_file_damaged": True},
        }
    )
    assert verdict.reason == "digest_mismatch"
    assert verdict.human_refusal is not None and verdict.human_refusal.state == "withheld"
    assert [o.text for o in verdict.objections] == ["The quoted row does not support this assertion."]
    # An objection to another wording no longer blocks, but it is not lost.
    old = assess(
        {
            "decision": "pipeline",
            "also_stored": ["objection_open"],
            "projection_set": [["prompt"], "īnsula: Genitiv Singular? "],
        }
    )
    assert old.reason == "projection_changed" and old.objections == () and len(old.earlier_objections) == 1


def test_exported_decision_keeps_supplying_the_id_only_while_it_qualifies() -> None:
    first = DelegatedAcceptance.read_json(canonical(VECTORS["decisions"]["pipeline"]))
    second = DelegatedAcceptance.create(
        **{**first.model_dump(mode="json", exclude={"decision_id"}), "created_at": "2026-12-23T12:45:00.5Z"}
    )
    facts = VECTORS["facts"]["pipeline"]
    card = rules.Card(
        rules.SourceFacts(facts["run_id"], "csv", facts["file_sha256"], facts["adjacent_scope"]),
        lambda _: first.projection,
        CheckingPolicy.read_json(canonical(VECTORS["policies"]["pipeline"])),
        texts(VECTORS["references"]),
        texts([VECTORS["source_material"]["pipeline"]]),
    )
    mandate = Mandate.read_json(canonical(VECTORS["mandate"]))
    authority = rules.Authority({mandate.mandate_id: mandate}, (), False, NOW)
    stored = rules.Stored((second, first))

    def chosen(exported: str | None, records: rules.Stored = stored) -> str:
        decision = rules.assess(card, records, authority, exported=exported).decision
        assert decision is not None
        return decision.decision_id

    assert chosen(None) == first.decision_id
    assert chosen(second.decision_id) == second.decision_id
    withheld = DelegatedAcceptance.create(
        **{**second.model_dump(mode="json", exclude={"decision_id"}), "state": "withheld"}
    )
    assert chosen(withheld.decision_id, rules.Stored((first, withheld))) == first.decision_id


@pytest.mark.parametrize("request_name", VECTORS["review_requests"])
def test_packets_are_regenerated_exactly(request_name: str) -> None:
    expected = VECTORS["review_requests"][request_name]
    raw = expected["packet"]
    records = (DelegatedAcceptance.read_json(canonical(VECTORS["decisions"]["objection_open"])),)
    projection = Projection.read_json(canonical(raw["projection"]))
    objections = rules.open_objections(records, projection.prompt, projection.answer)
    packet = rules.review_packet(
        raw["stage"],
        raw["run_id"],
        projection,
        texts(raw["source_material"]),
        CheckingPolicy.read_json(canonical(raw["policy"])),
        texts(raw["references"]),
        [o for o, _ in objections.values()],
    )
    assert packet.model_dump(mode="json") == raw and digest(packet) == expected["input_sha256"]
    assert [digest(o) for o in packet.objections] == [o["objection_sha256"] for o in expected["objections"]]


@pytest.mark.parametrize("case", VECTORS["invalid_material"], ids=lambda c: c["name"])
def test_ambiguous_or_missing_material_is_refused(case: dict[str, Any]) -> None:
    raw = VECTORS["review_requests"]["authored_blind"]["packet"]
    with pytest.raises(ValueError, match=case["breaks"]):
        rules.review_packet(
            "blind",
            raw["run_id"],
            Projection.read_json(canonical(raw["projection"])),
            texts(case["excerpts"]),
            CheckingPolicy.read_json(canonical(raw["policy"])),
            texts(raw["references"]),
        )


def test_analysis_ignores_only_the_package_digest() -> None:
    cases = VECTORS["analysis_cases"]
    stored = rules.AnalysisState(**cases["stored"])
    for case in cases["cases"]:
        facts = rules.AnalysisFacts(stored, rules.AnalysisState(**case["current"]), True)
        assert rules.analysis_current(facts) is case["expect"], case["name"]
    for case in cases["outcomes_not_permitted"]:
        assert not rules.analysis_current(rules.AnalysisFacts(stored, rules.AnalysisState(**case["current"]), False))


def test_rule_module_imports_only_the_standard_library_and_record_types() -> None:
    """Its digest is the policy's `rules_sha256`, so a rule in another module would change without notice."""
    source = Path(rules.__file__).read_text(encoding="utf-8")
    local, others, loaders = imports(source)
    assert local == {".acceptance_records", ".delegation_records"}
    assert others <= set(sys.stdlib_module_names) and not loaders
    # A computed import would hide its module from the two checks above.
    for hidden in (
        '__import__("latinitas_cards.profile")',
        "load = __import__",
        'import builtins\nbuiltins.__import__("latinitas_cards.profile")',
        'import importlib\nimportlib.import_module(".profile", __package__)',
        'import importlib as i\ni.import_module(".profile", __package__)',
        'from importlib import import_module as load\nload(".profile", __package__)',
        "import importlib.util",
        "from builtins import __import__ as load",
        'exec("import latinitas_cards.profile")',
    ):
        assert imports(source + "\n" + hidden)[2], hidden


def imports(source: str) -> tuple[set[str], set[str], set[str]]:
    """The relative modules, the other modules, and every use of a computed import."""
    imported, loaders = set(), set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name) and node.id in ("__import__", "exec", "eval"):
            loaders.add(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in ("__import__", "import_module"):
            loaders.add(node.attr)
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            imported.add("." * node.level + (module if node.level else module.split(".")[0]))
    loaders |= imported & {"builtins", "importlib", "runpy", "pkgutil"}
    local = {name for name in imported if name.startswith(".")}
    return local, imported - local, loaders
