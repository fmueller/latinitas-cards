"""v4 graph stages over isolated synthetic receivers: receiver counts and durable records, not model acceptance.

Bounds come from the frozen route matrix (docs/v0.5.0-adaptive-model-chains.md section 6), not from the code.
"""

import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event
from typing import Any, cast

import pytest
from adaptive_recipes_test import ROUTES, form, reply, root, temple, translation
from hosted_agent_test import Receiver
from providers_test import RecordedWaits

from latinitas_cards.acceptance_records import Check, canonical, digest
from latinitas_cards.adaptive_preparation import ContextualAnalysis, Withheld
from latinitas_cards.adaptive_recipes import AdaptiveGraph, AdaptiveTask
from latinitas_cards.providers import (
    Endpoint,
    HostedPermission,
    Limits,
    ProviderRun,
    Result,
    Scope,
    Span,
    StageCall,
    TransportFailure,
    correction_chain,
    stage_graph,
)

SCOPE = (Scope(source_identity="v", fields=("Lemma",), spans=(Span(start=0, end=3),), language="en"),)
KEY = digest("card")
HOSTED, LOCAL = ROUTES["hosted-native"], ROUTES["local-openai"]


def provider(root_: Path, proposal: Endpoint = HOSTED, counter: Endpoint | None = None, **limits: Any) -> ProviderRun:
    return ProviderRun(
        root_,
        run_id="synthetic-run",
        config_sha256=digest("config"),
        proposal=proposal,
        counter_check=counter or proposal,
        limits=Limits(**limits),
    )


def graph(r: ProviderRun, task: AdaptiveTask) -> AdaptiveGraph:
    built = stage_graph(
        task.request.recipe,
        task.analysis_configuration_sha256,
        r.endpoints["proposal"],
        r.endpoints["counter_check"],
        r.limits,
    )
    assert built is not None
    return built


def grant(r: ProviderRun, task: AdaptiveTask, *, legacy: bool = False, **overrides: object) -> HostedPermission:
    disclosed = json.loads(r.stage_disclosure(task, graph(r, task), SCOPE))
    now = datetime.now(UTC)
    data: dict[str, object] = {
        "format": "latinitas-hosted-permission",
        "version": 3 if legacy else 5,
        "run_id": r.run_id,
        "endpoint_sha256s": sorted({digest(ep) for ep in r.endpoints.values()}),
        "config_sha256": digest("config"),
        "input_sha256s": [*disclosed["input_sha256s"], *disclosed["request_sha256s"]],
        "data_scope": json.loads(canonical(SCOPE)),
        "max_calls": 200,
        "max_tokens": 200000,
        "timeout_seconds": 60,
        "expires_at": (now + timedelta(hours=1)).isoformat().replace("+00:00", "Z"),
        "confirmed_by": "synthetic tester",
        "confirmed_at": now.isoformat().replace("+00:00", "Z"),
        **(
            {"correction_chain": json.loads(canonical(correction_chain(r.limits)))}
            if legacy
            else {"graphs": [disclosed["graph"]], "requests": disclosed["requests"]}
        ),
    }
    data.update(overrides)
    return HostedPermission.read_json(canonical({**data, "permission_id": digest(data)}))


def invoke(
    r: ProviderRun,
    receiver: Any,
    *,
    task: AdaptiveTask | None = None,
    role: str = "proposal",
    permission: HostedPermission | None = None,
    cancel: Event | None = None,
) -> Result:
    task = task or form()
    return r.stage(
        role,  # type: ignore[arg-type]
        task,
        graph(r, task),
        card_key=KEY,
        scope=SCOPE,
        transport=receiver,
        token_bound=len,
        permission=permission if permission is not None else grant(r, task),
        cancel=cancel,
    )


def stage_calls(r: ProviderRun) -> list[StageCall]:
    calls = r.calls()
    assert all(isinstance(c, StageCall) for c in calls)
    return [c for c in calls if isinstance(c, StageCall)]


def answer(endpoint: Endpoint, *readings: str, ids: tuple[str, ...] = ("e1",), **changes: object) -> bytes:
    return reply(endpoint, json.dumps(translation(*readings, ids=ids, **changes), ensure_ascii=False))


def malformed(endpoint: Endpoint) -> bytes:
    return reply(endpoint, '{"readings": []}')  # Missing fields: a correctable shape error, never terminal.


@pytest.mark.parametrize(
    "proposal,counter,retries,bounds",
    [
        (HOSTED, HOSTED, 2, (6, 18)),
        (LOCAL, LOCAL, 2, (2, 6)),
        (HOSTED, LOCAL, 2, (4, 12)),
        (HOSTED, HOSTED, 1, (6, 12)),
    ],
)
def test_card_ceiling_follows_the_frozen_route_rows(
    tmp_path: Path, proposal: Endpoint, counter: Endpoint, retries: int, bounds: tuple[int, int]
) -> None:
    built = graph(provider(tmp_path, proposal, counter, retries=retries), form())
    assert (built.max_card_sends, built.max_card_attempts) == bounds
    assert [(s.name, s.role, s.prompt) for s in built.stages] == [
        ("propose", "proposal", "adaptive-proposal/1"),
        ("counter_check", "counter_check", "adaptive-blind/1"),
    ]
    assert built.interpretation == "unused"
    rule_only = stage_graph("form_recognition", digest("analysis"), proposal, counter, Limits())
    assert rule_only is not None and rule_only.stages == () and rule_only.max_card_sends == 0
    assert stage_graph("form_translation", digest("analysis"), proposal, None, Limits()) is None


@pytest.mark.parametrize("valid", [True, False])
def test_hosted_stage_allows_two_corrections_and_records_every_dispatch(tmp_path: Path, valid: bool) -> None:
    r = provider(tmp_path)
    final = answer(HOSTED, "I loved", "I have loved") if valid else malformed(HOSTED)
    receiver = Receiver([malformed(HOSTED), malformed(HOSTED), final])
    task = form()
    result = invoke(r, receiver, task=task)
    assert len(receiver.requests) == 3
    assert (result.state, result.reason) == (
        ("succeeded", "transport_only_not_acceptance") if valid else ("failed", "correction_limit")
    )
    calls = stage_calls(r)
    built = graph(r, task)
    assert [(c.step, c.dispatch, c.stage, c.role) for c in calls] == [(s, 0, "propose", "proposal") for s in range(3)]
    assert [c.parent_call_id for c in calls] == [None, calls[0].call_id, calls[1].call_id]
    assert {(c.graph_sha256, c.root_task_sha256, c.stage_request_sha256, c.card_key) for c in calls} == {
        (digest(built), task.root_task_sha256, task.stage_request_sha256, KEY)
    }
    assert len({c.root_request_sha256 for c in calls}) == 1
    # Neither a resume nor a renewed permission reopens the stage or sends a fourth output.
    again = invoke(r, Receiver([final]), task=task)
    assert (again.state, again.reason) == (
        ("succeeded", "reused_transport_only_not_acceptance") if valid else ("failed", "chain_not_restartable")
    )
    assert len(stage_calls(r)) == 3


def test_local_stage_has_one_output_and_only_presend_retries(tmp_path: Path) -> None:
    r = provider(tmp_path, LOCAL, retries=2)
    waits = RecordedWaits()
    receiver = Receiver([TransportFailure("transient"), TransportFailure("transient"), malformed(LOCAL)])
    result = invoke(r, receiver, cancel=waits)
    assert (result.state, result.reason) == ("failed", "malformed_output")
    assert len(receiver.requests) == 3 and len(set(receiver.requests)) == 1
    assert [(c.step, c.dispatch, c.state) for c in stage_calls(r)] == [
        (0, 0, "failed"),
        (0, 1, "failed"),
        (0, 2, "failed"),
    ]
    assert len(waits.waits) == 2 and all(w is not None and w <= 2.5 for w in waits.waits)
    assert invoke(r, Receiver([]), cancel=waits).reason == "chain_not_restartable"


def test_counter_check_sees_only_the_root(tmp_path: Path) -> None:
    r = provider(tmp_path, LOCAL)
    task = form()
    proposal = Receiver([answer(LOCAL, "you loved (proposal only)", ids=("e3",))])
    assert invoke(r, proposal, task=task).state == "succeeded"
    counter = Receiver([answer(LOCAL, "I loved")])
    assert invoke(r, counter, task=task, role="counter_check").state == "succeeded"
    (body,) = counter.requests
    assert b"proposal only" not in body and b"adaptive-proposal" not in body
    messages = json.loads(body)["messages"]
    assert "adaptive-blind/1" in messages[0]["content"] and "blind/3" not in messages[0]["content"]
    # The complete original root projection, every registry item included, unchanged from the proposal's.
    assert messages[1]["content"] == canonical(task.request).decode()
    assert json.loads(proposal.requests[0])["messages"][1] == messages[1]
    assert [c.stage for c in stage_calls(r)] == ["propose", "counter_check"]


def test_old_foreign_or_expired_permissions_never_send(tmp_path: Path) -> None:
    r = provider(tmp_path)
    task = form()
    past = datetime.now(UTC) - timedelta(hours=2)
    denied = {
        "legacy": grant(r, task, legacy=True),
        "foreign": grant(r, form("de")),
        "expired": grant(
            r,
            task,
            confirmed_at=past.isoformat().replace("+00:00", "Z"),
            expires_at=(past + timedelta(hours=1)).isoformat().replace("+00:00", "Z"),
        ),
    }
    for permission in denied.values():
        receiver = Receiver([answer(HOSTED, "I loved")])
        result = invoke(r, receiver, task=task, permission=permission)
        assert (result.state, result.reason, receiver.requests) == ("deferred", "permission_or_scope", [])
    assert r.calls() == ()


def test_only_an_estimated_graph_permission_sends_under_estimated_accounting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from providers_test import allocate, estimated_settings

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    settings = estimated_settings(HOSTED)
    campaign = allocate(settings)
    r = ProviderRun(
        tmp_path / "run",
        run_id="synthetic-run",
        config_sha256=digest("config"),
        proposal=HOSTED,
        counter_check=HOSTED,
        accounting=settings,
        limits=Limits(),
    )
    ordinary = provider(tmp_path / "ordinary")
    task = form()
    estimated: dict[str, Any] = {
        "accounting": settings.model_dump(mode="json"),
        "effective_limits_sha256": digest(r.limits),
        "max_microdollars": 25000000,
        "max_execution_seconds": 86400,
        "possible_existing_credits_use": True,
    }

    def send(run: ProviderRun, permission: HostedPermission, token_bound: Any = None) -> tuple[Result, list[bytes]]:
        # Estimated accounting settles against the provider-reported usage.
        body = {
            **json.loads(answer(HOSTED, "I loved")),
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        receiver = Receiver([canonical(body)])
        result = run.stage(
            "proposal",
            task,
            graph(run, task),
            card_key=KEY,
            scope=SCOPE,
            transport=receiver,
            token_bound=token_bound,
            permission=permission,
        )
        return result, receiver.requests

    denied = {
        "v5 under estimated accounting": (r, grant(r, task), None),
        "v4 chain grant": (r, grant(r, task, legacy=True, version=4, **estimated), None),
        "v6 for other limits": (
            r,
            grant(r, task, version=6, **{**estimated, "effective_limits_sha256": digest("x")}),
            None,
        ),
        "v6 without accounting": (ordinary, grant(ordinary, task, version=6, **estimated), len),
    }
    for name, (run, permission, bound) in denied.items():
        result, sent = send(run, permission, bound)
        assert (result.state, result.reason, sent) == ("deferred", "permission_or_scope", []), name
    assert r.calls() == ordinary.calls() == () and campaign.load().charges == ()
    # Version 6 is admitted at the estimated rate: one send, reserved and charged before the ledger's call v3.
    result, sent = send(r, grant(r, task, version=6, **estimated))
    assert (result.state, result.reason, len(sent)) == ("succeeded", "transport_only_not_acceptance", 1)
    (call,) = stage_calls(r)
    (charge,) = campaign.load().charges
    assert (call.version, charge.state, charge.reservation.request_sha256) == (3, "succeeded", call.request_sha256)


def test_lower_run_budget_dominates_the_card_ceiling(tmp_path: Path) -> None:
    r = provider(tmp_path, max_calls=1)
    receiver = Receiver([malformed(HOSTED), answer(HOSTED, "I loved")])
    result = invoke(r, receiver)
    assert (result.state, result.reason) == ("failed", "budget_exhausted")
    (call,) = stage_calls(r)
    assert len(receiver.requests) == 1 and call.reason == "correction_not_sent:budget_exhausted"


def test_byte_cap_and_cancellation_reject_before_any_reservation(tmp_path: Path) -> None:
    r = provider(tmp_path, LOCAL)
    contexts = [f"Exercise context {index}: " + "x" * 480 for index in range(40)]
    oversized = root({**json.loads(canonical(temple().request)), "contexts": contexts})
    receiver = Receiver([])
    capped = r.stage(
        "proposal", oversized, graph(r, oversized), card_key=KEY, scope=SCOPE, transport=receiver, token_bound=len
    )
    assert (capped.state, capped.reason) == ("failed", "request_byte_limit")
    cancel = Event()
    cancel.set()
    cancelled = invoke(r, receiver, cancel=cancel)
    assert (cancelled.state, cancelled.reason) == ("cancelled", "cancelled_before_dispatch")
    assert receiver.requests == [] and r.calls() == ()


@pytest.mark.parametrize("failure", [TransportFailure("unknown", "provider-1"), RuntimeError("interrupted")])
def test_unknown_or_interrupted_stops_the_route_and_never_restarts(tmp_path: Path, failure: Exception) -> None:
    r = provider(tmp_path)
    task = form()
    first = invoke(r, Receiver([failure]), task=task)
    assert first.state == "unknown"
    (call,) = stage_calls(r)
    receiver = Receiver([answer(HOSTED, "I loved")])
    assert invoke(r, receiver, task=task, role="counter_check").reason == "in_flight_unknown"
    r.abandon(call.call_id)
    # Abandonment keeps the reservation and charge; the stage stays closed and no retry_unknown exists.
    assert invoke(r, receiver, task=task).reason == "chain_not_restartable"
    assert receiver.requests == [] and len(r.calls()) == 1


@pytest.mark.parametrize("endpoint", [HOSTED, LOCAL])
def test_abstention_is_an_unresolved_terminal_outcome(tmp_path: Path, endpoint: Endpoint) -> None:
    r = provider(tmp_path, endpoint)
    abstained = answer(endpoint, abstain={"reason": "the evidence does not fix the tense"})
    receiver = Receiver([abstained, answer(endpoint, "I loved")])
    result = invoke(r, receiver)
    assert (result.state, result.reason, len(receiver.requests)) == ("failed", "abstained", 1)
    (call,) = stage_calls(r)
    assert (call.state, call.reason) == ("failed", "abstained")
    assert invoke(r, receiver).reason == "chain_not_restartable" and len(receiver.requests) == 1


def test_reconciliation_records_abstention_without_dispatch(tmp_path: Path) -> None:
    r = provider(tmp_path)
    task = form()
    assert invoke(r, Receiver([TransportFailure("unknown", "provider-1")]), task=task).state == "unknown"
    (call,) = stage_calls(r)
    result = r.reconcile(
        call.call_id,
        endpoint=HOSTED,
        task=task,
        request_sha256=call.request_sha256,
        provider_request_id="provider-1",
        response=answer(HOSTED, abstain={"reason": "the evidence does not fix the tense"}),
    )
    assert (result.state, result.reason) == ("failed", "abstained")
    (after,) = stage_calls(r)
    assert (after.state, after.reason) == ("failed", "abstained")


def test_exact_completed_stage_is_reused_without_charge(tmp_path: Path) -> None:
    r = provider(tmp_path, LOCAL)
    task = form()
    receiver = Receiver([answer(LOCAL, "I loved", "I have loved")])
    assert invoke(r, receiver, task=task).state == "succeeded"
    completed = r.stage_completed("proposal", task, graph(r, task), SCOPE, KEY)
    assert completed is not None and completed.answer is not None
    assert completed.answer.assertions[0].value == "I loved / I have loved"
    assert invoke(r, receiver, task=task).reason == "reused_transport_only_not_acceptance"
    assert len(receiver.requests) == 1 and len(r.calls()) == 1
    # A different card key never reuses or spends another card's stage.
    assert r.stage_completed("proposal", task, graph(r, task), SCOPE, digest("other")) is None


def test_completed_stage_is_never_resent_under_changed_settings_or_scope(tmp_path: Path) -> None:
    task = form()
    first = provider(tmp_path)
    receiver = Receiver([answer(HOSTED, "I loved"), answer(HOSTED, "I have loved"), answer(HOSTED, "I loved it")])
    assert invoke(first, receiver, task=task).state == "succeeded"
    # max_output_tokens is not a stage_id input: the completed stage is reused, even under a new grant.
    wider = provider(tmp_path, max_output_tokens=1024)
    reused = invoke(wider, receiver, task=task, permission=grant(wider, task))
    assert (reused.state, reused.reason) == ("succeeded", "reused_transport_only_not_acceptance")
    # Another scope changes the stage_id; the completed answer still closes the slot without a send.
    narrower = (SCOPE[0].model_copy(update={"spans": (Span(start=0, end=2),)}),)
    shopped = first.stage(
        "proposal",
        task,
        graph(first, task),
        card_key=KEY,
        scope=narrower,
        transport=receiver,
        token_bound=len,
        permission=grant(first, task),
    )
    assert (shopped.state, shopped.reason) == ("deferred", "completed_stage_binding_changed")
    assert len(receiver.requests) == 1 and len(first.calls()) == 1


def test_permission_for_another_graph_never_sends(tmp_path: Path) -> None:
    task = form()
    granted = provider(tmp_path / "granted", retries=0)
    run = provider(tmp_path / "run", retries=2)
    # Same run id, endpoints, task and initial body: only the disclosed graph differs.
    disclosed = [json.loads(r.stage_disclosure(task, graph(r, task), SCOPE)) for r in (granted, run)]
    assert len({tuple(d["request_sha256s"]) for d in disclosed}) == 1
    assert digest(graph(granted, task)) != digest(graph(run, task))
    receiver = Receiver([answer(HOSTED, "I loved")])
    result = invoke(run, receiver, task=task, permission=grant(granted, task))
    assert (result.state, result.reason, receiver.requests) == ("deferred", "permission_or_scope", [])
    assert run.calls() == ()


def test_hosted_custom_route_proof_needs_its_stored_permission(tmp_path: Path) -> None:
    from latinitas_cards.adaptive_runtime import CardStages, comparison_proof

    # A hosted strict-reader route sends under a permission like the Agent routes, so its proof needs one too.
    hosted = ROUTES["latinitas-json"].model_copy(
        update={"url": "https://api.example.invalid/infer", "locality": "hosted"}
    )
    r = provider(tmp_path, hosted)
    task = form()
    permission = grant(r, task)
    receiver = Receiver([answer(hosted, "I loved"), answer(hosted, "I loved")])
    for role in ("proposal", "counter_check"):
        assert invoke(r, receiver, task=task, role=role, permission=permission).state == "succeeded"
    stages = CardStages(task, graph(r, task), SCOPE, KEY)
    with pytest.raises(ValueError, match="unverifiable adaptive comparison proof"):
        comparison_proof(tmp_path, r, stages, "unresolved")
    (tmp_path / "permissions").mkdir()
    (tmp_path / "permissions" / (permission.permission_id + ".json")).write_bytes(canonical(permission))
    assert comparison_proof(tmp_path, r, stages, "unresolved")["graph_sha256"] == digest(graph(r, task))


def public_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile: Path,
    objectives: Path,
    include: tuple[str, ...],
    content: Any,
    exclude: tuple[str, ...] = (),
    entries: list[str] | None = None,
    units: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], Path]:
    """Run then resume a v4 profile against a local receiver; `content(body)` is the model text."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    from cltk_fakes import install_v2
    from grammar_pipeline_test import call, configure_pipeline_http, write

    from latinitas_cards import pipeline_orchestration as workflow
    from latinitas_cards.cltk_library import Token, WorkerResult
    from latinitas_cards.pipeline_profile import RecipeOverrides, resolve_recipes

    requests: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            payload = reply(LOCAL, content(body))
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            pass

    def load(_: object, text: str) -> WorkerResult:
        tokens = tuple(
            Token(text=m[0], start=m.start(), end=m.end(), lemma="puella", upos="NOUN", feats="Case=Abl|Number=Sing")
            if m[0] != "cum"
            else Token(text=m[0], start=m.start(), end=m.end(), lemma="cum", upos="ADP", feats="")
            for m in re.finditer(r"\S+", text)
        )
        return WorkerResult(normalized=text, tokens=tokens, models=(), error=None, network_attempts=0)

    resources = install_v2(monkeypatch, tmp_path, load)
    monkeypatch.setattr(workflow, "input_token_bound", lambda endpoint: len)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        configure_pipeline_http(profile, f"http://127.0.0.1:{server.server_port}")
        raw = json.loads(profile.read_text())
        overrides = RecipeOverrides(include=include, exclude=exclude)
        raw.update(
            version=4, preset=None, recipe_overrides=overrides.model_dump(), recipes=resolve_recipes(None, overrides)
        )
        raw["processing"].update(mode="ordinary", max_source_units=units)
        if entries is not None:
            raw["selection"]["entries"] = entries
        write(profile, raw)
        output = tmp_path / "workflow"
        report = call(
            "run", "--profile", str(profile), "--objectives", str(objectives), "--output", str(output), *resources
        )
        replay = call("resume", "--run", str(output / "run"))
    finally:
        server.shutdown()
        server.server_close()
    return requests, report, replay, output / "run"


def test_public_v4_run_sends_two_blind_stages_and_skips_rule_only_cards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from grammar_pipeline_test import call, fixture

    from latinitas_cards.pipeline_consumers import current_cards, load_run

    profile, objectives, _ = fixture(tmp_path)

    # Distinct stage answers: the blind stage's request must not carry the proposal's.
    def content(body: dict[str, Any]) -> str:
        reading = "girl (blind)" if "adaptive-blind/1" in body["messages"][0]["content"] else "girl (proposal)"
        return json.dumps(translation(reading, ids=("e1",)))

    # One assisted and one rule-only card of the same form keep the journey small.
    requests, report, replay, root = public_run(
        tmp_path, monkeypatch, profile, objectives, ("form_translation", "form_recognition"), content
    )
    run = load_run(root)
    cards, _ = current_cards(profile, run.profile, run.objectives, root)
    assisted = [c for c in cards if c.recipe == "form_translation"]
    assert [c.recipe for c in cards] == ["form_translation", "form_recognition"]
    # Every card carries v4 successor identities; only assisted cards name the adaptive prompts.
    assert all(c.versions.producer.startswith("adaptive-chain/1:") for c in cards)
    assert {(c.versions.proposal_prompt, c.versions.counter_prompt) for c in assisted} == {
        ("adaptive-proposal/1", "adaptive-blind/1")
    }
    assert {c.versions.proposal_prompt for c in cards if c.recipe != "form_translation"} == {None}
    # Two stages per assisted card, the blind one with the same root projection; zero for rule-only cards.
    assert len(requests) == 2 * len(assisted)
    prompts = [r["messages"][0]["content"] for r in requests]
    assert sum("adaptive-blind/1" in p for p in prompts) == len(assisted)
    assert not any("proposal/3" in p or "blind/3" in p or "form-additions" in p for p in prompts)
    users = [m["content"] for r in requests for m in r["messages"] if m["role"] == "user"]
    assert len(set(users)) == 1
    blind = [r for r in requests if "adaptive-blind/1" in r["messages"][0]["content"]]
    assert blind and not any("girl (proposal)" in json.dumps(r) for r in blind)
    calls = report["provider_calls"]
    assert len(calls) == len(requests) and {c["version"] for c in calls} == {3}
    skipped = [r for r in report["stages"]["propose"] if r.get("reason") == "rule_only_no_model_additions"]
    assert len(skipped) == len(cards) - len(assisted)
    counter = [r for r in report["stages"]["counter_check"] if r.get("state") == "succeeded"]
    assert len(counter) == len(assisted) and all(r["authority"] == "transport_only_not_acceptance" for r in counter)
    # Resume reuses exact completed stages: no new send or call.
    assert len(requests) == 2 * len(assisted) and replay["provider_calls"] == calls
    assert all(r["reuse"] == "reused" for r in replay["stages"]["counter_check"] if r.get("state") == "succeeded")
    # The report shows each card's chain; unreviewed translation wording is compared, never graded.
    for result, reuse in ((report, "processed"), (replay, "reused")):
        assert result["outcome_report"]["schema_version"] == 7
        chains = {o["card_key"]: o["adaptive_chain"] for o in result["outcome_report"]["details"]["outcomes"]}
        rule = chains["form_recognition:standalone"]
        assert (rule["status"], rule["skip"], rule["stages"]) == ("zero_call", "rule_only_no_model_additions", [])
        chain = chains["form_translation:standalone"]
        assert chain["status"] == "unresolved" and chain["authority"] == "not_acceptance"
        assert {c["graph_sha256"] for c in calls} == {chain["graph_sha256"]}
        assert {c["root_task_sha256"] for c in calls} == {chain["root_task_sha256"]}
        assert [(s["prompt"], s["state"], s["sends"], s["corrections"], s["reuse"]) for s in chain["stages"]] == [
            ("adaptive-proposal/1", "succeeded", 1, 0, reuse),
            ("adaptive-blind/1", "succeeded", 1, 0, reuse),
        ]
        assert chain["stages"][1]["purpose"].startswith("Blind counter-check") and chain["interpretation"] == "unused"
        assert {e["kind"] for e in chain["evidence"]} == {"source", "analyzer-hypothesis"}
        # The shared hypothesis's reference resolves offline to the retained analysis with its isolation proofs.
        (hypothesis,) = [e for e in chain["evidence"] if e["kind"] == "analyzer-hypothesis"]
        path = root / "adaptive-tasks" / "analyses" / (hypothesis["reference"] + ".json")
        retained = ContextualAnalysis.read_json(path.read_bytes())
        assert retained.reference() == hypothesis["reference"]
        observations = [o for c in retained.constituents for o in c.comparison.observations]
        assert observations and all(o.worker and o.worker.isolation.established for o in observations)
    # A record cut short (a crash mid-write) is never silently kept: the card is withheld, unsent.
    path.write_bytes(path.read_bytes()[:64])
    again = call("resume", "--run", str(root))
    chain = next(
        o["adaptive_chain"]
        for o in again["outcome_report"]["details"]["outcomes"]
        if o["card_key"] == "form_translation:standalone"
    )
    assert (chain["status"], chain["skip"]) == ("not_evaluated", "prepared_root_changed")
    assert len(path.read_bytes()) == 64 and again["provider_calls"] == calls


def test_public_v4_withheld_card_keeps_its_analysis_but_never_an_unreadable_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from grammar_pipeline_test import call, fixture

    from latinitas_cards import adaptive_runtime
    from latinitas_cards.adaptive_preparation import prepare

    profile, objectives, _ = fixture(tmp_path)
    attempted: dict[str, ContextualAnalysis] = {}

    def unavailable(*args: Any) -> None:
        analysis = prepare(*args).analysis
        attempted[analysis.reference()] = analysis
        raise Withheld("cltk_analysis_unavailable: synthetic", analysis)

    monkeypatch.setattr(adaptive_runtime, "prepare", unavailable)
    requests, report, replay, root = public_run(
        tmp_path, monkeypatch, profile, objectives, ("form_translation",), lambda body: "{}"
    )

    def chain(result: dict[str, Any]) -> dict[str, Any]:
        outcomes = result["outcome_report"]["details"]["outcomes"]
        return next(o["adaptive_chain"] for o in outcomes if o["card_key"] == "form_translation:standalone")

    assert requests == [] and [chain(r)["status"] for r in (report, replay)] == ["missing_resources"] * 2
    # CLTK ran, so its observations stay on disk for audit although nothing was sent.
    analyses = root / "adaptive-tasks" / "analyses"
    records = {reference: analyses / (reference + ".json") for reference in attempted}
    assert len(records) == 2
    for reference, record in records.items():
        assert ContextualAnalysis.read_json(record.read_bytes()).reference() == reference
    # Another card's readable analysis in a record's place is reported instead of silently kept.
    mine, other = records.values()
    mine.write_bytes(other.read_bytes())
    again = call("resume", "--run", str(root))
    statuses = [
        (o["adaptive_chain"]["status"], o["adaptive_chain"]["skip"])
        for o in again["outcome_report"]["details"]["outcomes"]
        if o["adaptive_chain"]
    ]
    # Only the card whose record was replaced changes; the other keeps its own withhold.
    assert sorted(statuses) == [
        ("missing_resources", "cltk_analysis_unavailable"),
        ("not_evaluated", "prepared_root_changed"),
    ]
    assert mine.read_bytes() == other.read_bytes() and again["provider_calls"] == []


def test_public_v4_unreviewed_phrase_agreement_stays_unresolved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Identical stage answers align onto the card, but without a reviewed meaning projection nothing is equivalent.
    from grammar_pipeline_test import phrase_fixture, runner

    from latinitas_cards.cli import app
    from latinitas_cards.pipeline_consumers import current_cards, load_run
    from latinitas_cards.pipeline_orchestration import read_source_comparison

    profile, objectives, _ = phrase_fixture(tmp_path, "en", "preposition-noun")
    phrase = {
        "readings": [
            {
                "text": "with the girl",
                "role_contributions": [{"constituent_id": "object", "text": "the girl"}],
                "evidence_ids": ["e1"],
            }
        ],
        "alternatives": [],
        "objections": [],
        "abstain": None,
    }
    requests, report, replay, root = public_run(
        tmp_path,
        monkeypatch,
        profile,
        objectives,
        ("phrase_translation",),
        lambda body: json.dumps(phrase),
        exclude=("form_translation", "ppp_translation", "form_recognition"),
    )
    assert len(requests) == 2 and report["provider_calls"] == replay["provider_calls"]
    # Both stages ran and stay charged; the comparison is unresolved, never a crash or an empty check.
    for result in (report, replay):
        counter = [r for r in result["stages"]["counter_check"] if r.get("state") == "succeeded"]
        assert [r["semantic_comparison"] for r in counter] == ["unresolved"]
    run = load_run(root)
    (card,) = current_cards(profile, run.profile, run.objectives, root)[0]
    proof = read_source_comparison(root, card)
    assert proof is not None
    comparisons = cast(list[dict[str, Any]], proof["comparisons"])
    assert {c["assertion_id"]: c["relation"] for c in comparisons} == {
        "translation-0": "unresolved",
        "roles-0": "unresolved",
    }
    # v4 refuses to re-dispatch unknown calls instead of silently ignoring the request.
    refused = runner.invoke(app, ["pipeline", "resume", "--run", str(root), "--retry-unknown", "--json"])
    assert refused.exit_code != 0 and "--retry-unknown is not available for profile v4" in refused.output
    assert len(requests) == 2


def test_public_v4_oversized_request_is_refused_without_crashing_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from grammar_pipeline_test import phrase_fixture

    profile, objectives, _ = phrase_fixture(tmp_path, "en", "preposition-noun")
    raw = json.loads(objectives.read_text())
    # A premise long enough to push the initial wire body past the frozen 16,384-byte cap.
    padding = dict(source="constructed-exercise-context", reference="synthetic", version="1", text="Pad. " * 4000)
    raw["phrases"][0]["reference"]["evidence"].append(padding)
    objectives.write_bytes(canonical(raw))
    requests, report, replay, _ = public_run(
        tmp_path,
        monkeypatch,
        profile,
        objectives,
        ("phrase_translation", "form_translation"),
        lambda body: "{}",
        exclude=("ppp_translation", "form_recognition"),
        entries=["n", "v"],
        units=9,  # Through the first form card of v, which sorts after the phrase.
    )
    # Refused for this card only, before any reservation: the five form cards of n sorted before it and the
    # form card of v after it each still send one malformed local output, and run and resume complete.
    assert len(requests) == len(report["provider_calls"]) == 6 and replay["provider_calls"] == report["provider_calls"]
    for result in (report, replay):
        outcomes = result["outcome_report"]["details"]["outcomes"]
        assert [(o["card_key"], o["adaptive_chain"]["status"]) for o in outcomes if o["adaptive_chain"]] == [
            *[("form_translation:standalone", "format_failure")] * 5,
            ("phrase_translation:phrase", "request_byte_limit"),
            ("form_translation:standalone", "format_failure"),
        ]


# Independent grammar for the reviewed Bennett phrases (not the card, reference or renderer):
# "porta hortī" is "the gate of the garden", its head porta nominative (not vocative) singular;
# "cum ____" with porta in the ablative is cum portā.
PHRASE_ANSWERS = {
    "phrase_translation": ("noun-genitive", "en", "dependent"),
    "phrase_recognition": ("noun-genitive", "de", "head"),
    "phrase_form_cloze": ("preposition-noun", "en", "object"),
}


def phrase_reply(body: dict[str, Any], outcome: str) -> str:
    """A controlled interpreter of the captured request; stages answer with distinct wording or evidence."""
    blind = "adaptive-blind/1" in body["messages"][0]["content"]
    request = json.loads(next(m["content"] for m in body["messages"] if m["role"] == "user"))
    ids = [item["id"] for item in request["evidence"]]
    common: dict[str, Any] = {"objections": [], "abstain": None}
    if blind and outcome == "abstain":
        return json.dumps({**common, **empty(request["recipe"]), "abstain": {"reason": "the context is not enough"}})
    if request["recipe"] == "phrase_translation":
        roles = {"head": "head: gate", "dependent": "genitive relation: garden"}
        if blind and outcome == "disagree":
            roles["dependent"] = "possessor: garden"
        texts = ("the garden's gate",) if blind else ("the gate of the garden",)
        if blind and outcome == "disagree":
            texts = ("the gate's garden",)
        readings = [
            {
                "text": text,
                "role_contributions": [
                    {
                        "constituent_id": c["id"],
                        "text": roles[c["id"]],
                    }
                    for c in request["constituents"]
                ],
                "evidence_ids": ids[-1:] if blind else ids[:1],
            }
            for text in texts
        ]
        assert set(roles) == {c["id"] for c in request["constituents"]}
        return json.dumps({**common, "readings": readings, "alternatives": []})
    options = request["options"]
    if request["recipe"] == "phrase_recognition":
        wanted = "vocative" if blind and outcome == "disagree" else "nominative"
        cases = ("nominative", "vocative") if blind and outcome == "ambiguous" else (wanted,)
        chosen = [o["id"] for o in options if o["features"]["case"] in cases and o["features"]["number"] == "singular"]
        contribution = "Bezugswort des Genitivs" if blind else "Kern der Nominalgruppe"
        return json.dumps({**common, "selected": chosen, "contribution": contribution, "evidence_ids": ids[:1]})
    wanted = "portam" if blind and outcome == "disagree" else "portā"
    chosen = [o["id"] for o in options if o["surface"] == wanted]
    return json.dumps({**common, "selected": chosen, "evidence_ids": ids[-1:] if blind else ids[:1]})


def empty(recipe: str) -> dict[str, Any]:
    if recipe == "phrase_translation":
        return {"readings": [], "alternatives": []}
    return {"selected": [], "evidence_ids": [], **({"contribution": None} if recipe == "phrase_recognition" else {})}


@pytest.mark.parametrize(
    "recipe,outcome",
    [
        ("phrase_translation", "agree"),
        ("phrase_recognition", "agree"),
        ("phrase_form_cloze", "agree"),
        ("phrase_translation", "disagree"),
        ("phrase_recognition", "disagree"),
        ("phrase_recognition", "ambiguous"),
        ("phrase_form_cloze", "disagree"),
        ("phrase_form_cloze", "abstain"),
    ],
)
def test_public_v4_phrase_answers_map_onto_the_card_assertions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recipe: str, outcome: str
) -> None:
    from meaning_evidence_test import meaning_fixture

    from latinitas_cards.pipeline_consumers import Analysis, current_cards, load_run
    from latinitas_cards.pipeline_orchestration import read_source_comparison

    family, language, target = PHRASE_ANSWERS[recipe]
    profile, objectives = meaning_fixture(tmp_path, language, family)
    if recipe != "phrase_translation":
        raw = json.loads(objectives.read_text())
        raw["phrases"][0].update(recipe=recipe, target=target, distinction="case")
        objectives.write_bytes(canonical(raw))
    requests, report, replay, root = public_run(
        tmp_path,
        monkeypatch,
        profile,
        objectives,
        (recipe,),
        lambda body: phrase_reply(body, outcome),
        exclude=tuple(r for r in ("form_translation", "ppp_translation", "phrase_translation") if r != recipe),
        entries=[],
    )
    assert len(requests) == 2 and replay["provider_calls"] == report["provider_calls"]
    (chain,) = [o["adaptive_chain"] for o in report["outcome_report"]["details"]["outcomes"] if o["card_key"]]
    expected = {"agree": "agreement", "abstain": "unresolved", "ambiguous": "unresolved"}.get(outcome)
    if expected is None:
        expected = "unresolved" if recipe == "phrase_translation" else "latin_contradiction"
    assert chain["status"] == expected and chain["authority"] == "not_acceptance"
    run = load_run(root)
    (card,) = [c for c in current_cards(profile, run.profile, run.objectives, root)[0] if c.recipe == recipe]
    proof = read_source_comparison(root, card)
    if outcome == "abstain":
        # A valid abstention is unresolved linguistic output: no comparison, never malformed or a pass.
        (counter,) = report["stages"]["counter_check"]
        assert (counter["state"], counter["reason"], proof) == ("failed", "abstained", None)
        return
    assert proof is not None
    blind = cast(Check, proof["blind_check"])
    relations = {c["assertion_id"]: c["relation"] for c in cast(list[dict[str, Any]], proof["comparisons"])}
    # Code-owned alignment: translation/roles answer every reading's claims; recognition and cloze
    # answer the target constituent of the rule-proven construction. Prose and rendering stay unchecked.
    aligned = {"phrase_translation": {"translation-0", "roles-0"}}.get(recipe, {"construction"})
    assert set(relations) == aligned
    assert blind.assertion_ids == tuple(a.id for a in card.claims.assertions if a.id in aligned)
    if outcome == "agree":
        assert set(relations.values()) == {"equivalent"} and proof["relation"] == "equivalent"
        assert blind.result == "pass"
    elif recipe == "phrase_translation":
        # Unlisted wording is never graded as a contradiction: it stays unresolved, never equivalent;
        # the blind stage's own (wrong) role table is compared, not the card's.
        assert relations == {"translation-0": "unresolved", "roles-0": "unresolved"}
        assert proof["relation"] == "unresolved"
    elif outcome == "ambiguous":
        # Several selected readings claim an ambiguity the card's single reading lacks: unresolved, not missing.
        (check,) = [cast(Check, c["check"]) for c in cast(list[dict[str, Any]], proof["comparisons"])]
        assert relations == {"construction": "unresolved"} and "unalignable_model_answer" in check.objections
    else:
        assert set(relations.values()) == {"contradiction"} and proof["relation"] == "contradiction"
    # Agreement is not acceptance: unchecked displayed claims keep their own rule checks and the policy stays off.
    analysis = Analysis.read_json(card.analysis_path.read_bytes())
    assert {a.id for a in card.claims.assertions} - aligned <= {i for c in analysis.checks for i in c.assertion_ids}
    assert report["file_export"]["exported"] == 0


@pytest.mark.parametrize("outcome", ["malformed", "withheld"])
def test_public_v4_report_shows_chains_and_offline_reads_never_send(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    import socket

    from grammar_pipeline_test import fixture, runner
    from markdown_it import MarkdownIt

    from latinitas_cards import adaptive_runtime
    from latinitas_cards.adaptive_report import STATUS_TEXT
    from latinitas_cards.cli import app
    from latinitas_cards.providers import HTTPTransport

    profile, objectives, _ = fixture(tmp_path)
    if outcome == "withheld":

        def unsupported(*args: object) -> None:
            raise ValueError("cue <img src=https://evil.example/x.png> reveals the target")

        monkeypatch.setattr(adaptive_runtime, "prepare", unsupported)
    requests, report, replay, root = public_run(
        tmp_path, monkeypatch, profile, objectives, ("form_translation", "form_recognition"), lambda body: "{}"
    )
    sent = len(requests)

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("offline read attempted a network/provider call")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(HTTPTransport, "__call__", forbidden)
    # A later single-stage write rebuilds both files from saved records, not this invocation's stage rows.
    select = runner.invoke(app, ["pipeline", "stage", "select", "--run", str(root), "--json"])
    assert select.exit_code == 0, select.output
    # Run, resume and the rebuilt view keep the run's own failure, never a restart or missing-row reason.
    for result in (report, replay, json.loads(select.stdout)):
        outcomes = result["outcome_report"]["details"]["outcomes"]
        chain = next(o["adaptive_chain"] for o in outcomes if o["card_key"] == "form_translation:standalone")
        propose, counter = chain["stages"]
        if outcome == "malformed":
            # The local route allows no correction: one malformed output, the blind stage never runs.
            assert (chain["status"], sent) == ("format_failure", 1)
            assert (propose["state"], propose["reason"], propose["sends"]) == ("failed", "malformed_output", 1)
            assert (counter["sends"], counter["call_ids"]) == (0, [])
        else:
            # Withheld before any call; the preparation message never reaches the report.
            assert (chain["status"], chain["skip"], sent) == ("unsupported_latin", "withheld_before_call", 0)
            assert chain["root_task_sha256"] is None and propose["sends"] == counter["sends"] == 0
        assert chain["explanation"] == STATUS_TEXT[chain["status"]][0]
    review = (root.parent / "review.md").read_text()
    html = re.sub(r"<code>.*?</code>", "", MarkdownIt("commonmark").render(review), flags=re.DOTALL)
    assert "Adaptive chain" in review and "evil.example" not in review and "<img" not in html
    shown = runner.invoke(app, ["pipeline", "report", "--run", str(root)])
    status = "format_failure" if outcome == "malformed" else "unsupported_latin"
    assert shown.exit_code == 0 and f"1 zero_call, 1 {status}" in shown.stdout
    assert "(schema validity and agreement are not acceptance)" in shown.stdout
    if outcome == "withheld":
        return
    # A changed graph neither reuses nor re-sends a stage: the card is not evaluated in this run.
    raw = json.loads(profile.read_text())
    raw["providers"]["counter_check"]["model"] = "gpt-4o-2024-08-06"
    (tmp_path / "changed.json").write_bytes(canonical(raw))
    changed = runner.invoke(
        app, ["pipeline", "resume", "--run", str(root), "--profile", str(tmp_path / "changed.json"), "--json"]
    )
    assert changed.exit_code == 0, changed.output
    data = json.loads(changed.stdout)
    assert data["provider_calls"] == report["provider_calls"] and len(requests) == sent
    outcomes = data["outcome_report"]["details"]["outcomes"]
    chain = next(o["adaptive_chain"] for o in outcomes if o["card_key"] == "form_translation:standalone")
    assert chain["status"] == "not_evaluated" and chain["stages"][0]["reason"] == "chain_not_restartable"
