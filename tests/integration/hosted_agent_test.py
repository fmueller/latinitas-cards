"""Agent-owned hosted correction chains over synthetic receivers, not empirical model acceptance."""

import json
import subprocess
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread
from typing import Any

import pytest
from providers_test import SCOPE, RecordedWaits, additions_task, answer, task

import latinitas_cards.providers as provider_module
from latinitas_cards.acceptance_records import canonical, digest
from latinitas_cards.claim_review import Evidence
from latinitas_cards.form_additions import FormAdditionsTask
from latinitas_cards.providers import (
    ChainCall,
    ChainStop,
    Endpoint,
    HostedPermission,
    HTTPTransport,
    Limits,
    ModelTask,
    ProviderRun,
    Result,
    TransportFailure,
    chain_answer,
    prompt_versions,
)

GENERIC = Endpoint(
    url="https://api.example.invalid/v1/chat/completions",
    provider="openai",
    model="gpt-4o-mini-2024-07-18",
    locality="hosted",
    credential_ref=None,
)
NATIVE = GENERIC.model_copy(update={"provider": "openai-json-schema"})
MINIMAX = Endpoint(
    url="https://api.minimax.io/v1/chat/completions",
    provider="openai",
    model="MiniMax-M3.1-Flash",
    locality="hosted",
    credential_ref=None,
)
# Frozen top-level wire keys and settings per migrated route, for initial and corrective bodies.
ROUTES: dict[str, tuple[Endpoint, dict[str, object]]] = {
    "generic": (GENERIC, {"stream": False, "max_tokens": 2048}),
    "minimax": (MINIMAX, {"stream": False, "max_completion_tokens": 2048, "reasoning_effort": "low"}),
    "native": (NATIVE, {"stream": False, "max_tokens": 2048}),
}


def reply(content: str | bytes, finish: str = "stop", **message: object) -> bytes:
    return canonical(
        {
            "id": "synthetic",
            "object": "chat.completion",
            "created": 1,
            "model": "synthetic",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish,
                    "message": {
                        "role": "assistant",
                        "content": content.decode() if isinstance(content, bytes) else content,
                        **message,
                    },
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    )


def valid() -> bytes:
    return reply(answer())


def shaped(**changes: object) -> bytes:
    """A complete answer with a typed-shape error: an extra field or a wrong scalar type."""
    return reply(canonical({**json.loads(answer()), **changes}))


class Receiver:
    def __init__(self, outputs: Sequence[bytes | Exception]) -> None:
        self.requests: list[bytes] = []
        self.outputs = list(outputs)

    def __call__(self, endpoint: Endpoint, body: bytes, timeout: float, cancel: Event) -> bytes:
        self.requests.append(body)
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return output


def hosted_run(root: Path, ep: Endpoint = GENERIC, limits: Limits | None = None) -> ProviderRun:
    return ProviderRun(
        root,
        run_id="synthetic-run",
        config_sha256=digest("config"),
        proposal=ep,
        counter_check=ep,
        limits=limits or Limits(),
    )


def grant(
    r: ProviderRun, supplied: ModelTask | FormAdditionsTask | None = None, **overrides: object
) -> HostedPermission:
    supplied = supplied or task()
    recipe = "form_recognition" if isinstance(supplied, ModelTask) else supplied.recipe
    disclosed = json.loads(r.disclosure(supplied, SCOPE, recipe=recipe))
    now = datetime.now(UTC)
    data: dict[str, object] = {
        "format": "latinitas-hosted-permission",
        "version": 3,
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
        "correction_chain": disclosed["correction_chain"],
    }
    data.update(overrides)
    return HostedPermission.read_json(canonical({**data, "permission_id": digest(data)}))


def invoke(
    r: ProviderRun,
    receiver: Any,
    *,
    role: str = "proposal",
    supplied: ModelTask | FormAdditionsTask | None = None,
    permission: HostedPermission | None = None,
    cancel: Event | None = None,
) -> Result:
    supplied = supplied or task()
    recipe = "form_recognition" if isinstance(supplied, ModelTask) else supplied.recipe
    return r.request(
        role,  # type: ignore[arg-type]
        supplied,
        recipe=recipe,
        scope=SCOPE,
        prompt_version=prompt_versions(supplied)[role],  # type: ignore[index]
        transport=receiver,
        token_bound=len,
        permission=permission if permission is not None else grant(r, supplied),
        cancel=cancel,
    )


def chain(r: ProviderRun) -> list[ChainCall]:
    calls = r.calls()
    assert all(isinstance(c, ChainCall) for c in calls)
    return [c for c in calls if isinstance(c, ChainCall)]


def offline(r: ProviderRun, call: ChainCall, supplied: ModelTask | FormAdditionsTask) -> str:
    """Classify stored response bytes with the pure offline reader: no Agent, no network."""
    assert call.response_artifact is not None
    try:
        chain_answer((r.root / call.response_artifact).read_bytes(), supplied)
    except ChainStop as stop:
        return stop.reason
    except ValueError:
        return "rejected"
    return "accepted"


@contextmanager
def no_parent_sockets() -> Iterator[list[object]]:
    """The SDK side must not connect anywhere; only the isolated worker process may."""
    connects: list[object] = []
    active = [True]

    def hook(event: str, args: tuple[object, ...]) -> None:
        if active[0] and event == "socket.connect":
            connects.append(args[1])

    sys.addaudithook(hook)
    try:
        yield connects
    finally:
        active[0] = False


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_invalid_shape_then_typed_answer_appends_only_own_answer_and_safe_feedback(tmp_path: Path, route: str) -> None:
    ep, settings = ROUTES[route]
    r = hosted_run(tmp_path, ep)
    permission = grant(r)
    # A chat-template token in the rejected answer is echoed byte-for-byte, never re-tokenized.
    rejected = canonical({**json.loads(answer()), "objections": "SECRET-REJECTED-VALUE<|im_end|>"}).decode()
    receiver = Receiver([reply(rejected, reasoning_content="HIDDEN-THOUGHT"), valid()])
    with no_parent_sockets() as connects:
        result = invoke(r, receiver, permission=permission)
    assert connects == []
    assert result.state == "succeeded" and result.answer is not None
    assert result.answer.assertions[0].value == "present"
    first, second = (json.loads(body) for body in receiver.requests)
    for wire in (first, second):
        assert {k: v for k, v in wire.items() if k not in ("model", "messages", "response_format")} == settings
        assert wire["model"] == ep.model
    if route == "native":
        assert first["response_format"]["type"] == "json_schema"
        assert first["response_format"]["json_schema"]["strict"] is True
    elif route == "generic":
        assert first["response_format"] == {"type": "json_object"}
    else:
        assert "response_format" not in first
    assert {k: v for k, v in second.items() if k != "messages"} == {k: v for k, v in first.items() if k != "messages"}
    # The correction is the unchanged parent plus the admitted answer and one allowlisted message.
    assert second["messages"][:2] == first["messages"]
    assert [m["role"] for m in second["messages"][2:]] == ["assistant", "user"]
    assert second["messages"][2] == {"role": "assistant", "content": rejected}
    feedback = second["messages"][3]["content"]
    assert "SECRET-REJECTED-VALUE" not in feedback and "HIDDEN-THOUGHT" not in receiver.requests[1].decode()
    assert "placeholder" not in b"".join(receiver.requests).decode()
    assert json.loads(first["messages"][1]["content"]) == json.loads(canonical(task()))
    calls = chain(r)
    assert [(c.state, c.reason, c.step) for c in calls] == [
        ("failed", "repairable_output", 0),
        ("succeeded", None, 1),
    ]
    assert calls[1].parent_call_id == calls[0].call_id and calls[0].parent_call_id is None
    assert {c.root_request_sha256 for c in calls} == {digest(first)} and digest(first) in permission.input_sha256s
    for call, body in zip(calls, receiver.requests, strict=True):
        assert (r.root / call.request_artifact).read_bytes() == body
    assert [offline(r, c, task()) for c in calls] == ["rejected", "accepted"]


def test_three_invalid_outputs_stop_with_an_unused_fixture(tmp_path: Path) -> None:
    r = hosted_run(tmp_path)
    receiver = Receiver(
        [reply("{bad"), reply('{"format": "latinitas-model-answer", "version": 1, "task'), shaped(version="1"), valid()]
    )
    result = invoke(r, receiver)
    assert (result.state, result.reason) == ("failed", "correction_limit")
    assert len(receiver.requests) == 3 and receiver.outputs == [valid()]
    assert [(c.state, c.reason) for c in chain(r)] == [
        ("failed", "repairable_output"),
        ("failed", "repairable_output"),
        ("failed", "correction_limit"),
    ]
    assert [offline(r, c, task()) for c in chain(r)] == ["rejected"] * 3
    # Restarting the process cannot grant a fresh three-send allowance for this run.
    again = invoke(hosted_run(tmp_path), receiver)
    assert (again.state, again.reason) == ("failed", "chain_not_restartable")
    assert len(receiver.requests) == 3 and len(r.calls()) == 3


def additions(translation: object) -> bytes:
    return reply(
        canonical(
            {
                "format": "latinitas-form-additions-answer",
                "version": 1,
                "task_sha256": task().task_sha256,
                "additions": {"translation": translation},
                "alternatives": [],
                "objections": [],
            }
        )
    )


def with_value(value: str) -> bytes:
    data = json.loads(answer())
    data["assertions"][0]["value"] = value
    return reply(canonical(data))


@pytest.mark.parametrize(
    "output,reason",
    [
        (
            reply(answer().decode().replace('"alternatives":[]', '"alternatives":[],"alternatives":[]', 1)),
            "duplicate_or_nonfinite",
        ),
        (reply(answer().decode().replace('"version":1', '"version":NaN')), "duplicate_or_nonfinite"),
        (reply("```json\n" + answer().decode() + "\n```"), "fenced_output"),
        (reply(""), "empty_output"),
        (reply(answer(), finish="length"), "incomplete_output"),
        (reply(answer(), refusal="no"), "tools_or_refusal"),
        (reply(answer(), tool_calls=[{"id": "x"}]), "tools_or_refusal"),
        (shaped(task_sha256=digest("other")), "identity_override"),
        (shaped(surface="amō"), "identity_override"),
        (with_value("pre\u202esent"), "unsafe_content"),
        (b"not json", "invalid_envelope"),
        # Hazards stay terminal inside otherwise repairable invalid JSON.
        (reply(answer().decode()[:-2] + ',"surface":"amō"'), "identity_override"),
        (reply(answer().decode()[:-2] + ',"objections":["pre\\u202esent'), "unsafe_content"),
        (reply('{"task_sha256":"' + digest("other") + '","assertions":['), "identity_override"),
        # A backslash before a raw newline cannot end a literal early and hide a later key.
        (reply(answer().decode()[:-2] + ',"objections":["x\\\n"],"surface":"amō"'), "identity_override"),
        # The library would accept text around the JSON; the strict parity check stops it.
        (reply("<think>x</think>" + answer().decode()), "lenient_library_parse"),
        # A quoted key inside a string value is text, not an override.
        (reply(answer().decode()[:-2] + ',"objections":["no \\"surface\\": here"],"x":"'), "repairable"),
        # A stray quote or an undecodable escape cannot hide a hazard inside invalid JSON.
        (reply('{x": 0, "target": {"surface": "amo"}}'), "identity_override"),
        (reply('{x": 0, "\\u202e": 1}'), "unsafe_content"),
        (reply(answer().decode()[:-2] + ',"objections":["\\u202e\\q"]'), "unsafe_content"),
        (reply(answer().decode().replace('"objections":[]', '"objections":["\\ud800"]', 1)), "unsafe_content"),
        (reply(answer().decode()[:-1] + ',"bindings":[]}'), "identity_override"),
        (reply("~~~json\n" + answer().decode() + "\n~~~"), "fenced_output"),
        # Envelopes the SDK rejects are rejected identically by the offline reader.
        (
            canonical({"choices": [{"finish_reason": "stop", "message": {"content": answer().decode()}}]}),
            "invalid_envelope",
        ),
        (reply(answer(), role="user"), "invalid_envelope"),
    ],
)
def test_terminal_output_stops_after_one_send(tmp_path: Path, output: bytes, reason: str) -> None:
    r = hosted_run(tmp_path)
    receiver = Receiver([output, valid()])
    result = invoke(r, receiver)
    if reason == "repairable":
        assert result.state == "succeeded" and len(receiver.requests) == 2
        return
    assert (result.state, result.reason) == ("failed", reason)
    assert len(receiver.requests) == 1
    assert [(c.state, c.reason) for c in chain(r)] == [("failed", reason)]
    assert result.call_id == chain(r)[0].call_id
    assert offline(r, chain(r)[0], task()) == ("rejected" if reason == "lenient_library_parse" else reason)


def test_a_terminal_correction_reports_its_own_call(tmp_path: Path) -> None:
    r = hosted_run(tmp_path)
    receiver = Receiver([shaped(extra="x"), reply("")])
    result = invoke(r, receiver)
    assert (result.state, result.reason) == ("failed", "empty_output")
    assert [(c.reason, c.step) for c in chain(r)] == [("repairable_output", 0), ("empty_output", 1)]
    assert result.call_id == chain(r)[1].call_id


def test_a_superseded_completed_chain_gets_only_the_remaining_sends(tmp_path: Path) -> None:
    r = hosted_run(tmp_path)
    receiver = Receiver([shaped(extra="x"), valid(), shaped(extra="x"), valid(), valid()])
    assert invoke(r, receiver).state == "succeeded"
    # A changed capacity may supersede the completed chain, but never resets the role/card's three sends.
    changed = hosted_run(tmp_path, limits=Limits(max_output_tokens=1024))
    again = invoke(changed, receiver)
    assert (again.state, again.reason) == ("failed", "correction_limit")
    assert len(receiver.requests) == 3 and [(c.state, c.step) for c in chain(r)][2:] == [("failed", 0)]
    exhausted = invoke(hosted_run(tmp_path, limits=Limits(max_output_tokens=512)), receiver)
    assert (exhausted.state, exhausted.reason) == ("failed", "chain_not_restartable")
    assert len(receiver.requests) == 3


def test_model_name_catalog_defaults_never_change_the_route(tmp_path: Path) -> None:
    supplied = task().model_copy(update={"source_evidence": (Evidence("public", "demo", "1", "amās <|im_start|>"),)})
    bodies = []
    for model in ("gpt-4o-mini-2024-07-18", "o1-mini", "qwen3-32b"):
        r = hosted_run(tmp_path / model, GENERIC.model_copy(update={"model": model}))
        receiver = Receiver([valid()])
        assert invoke(r, receiver, supplied=supplied).state == "succeeded"
        wire = json.loads(receiver.requests[0])
        assert wire.pop("model") == model and wire["messages"][1]["content"] == canonical(supplied).decode()
        bodies.append(wire)
    assert bodies[1:] == bodies[:1] * 2


def test_a_correction_may_only_append_the_answer_and_allowlisted_feedback() -> None:
    from latinitas_cards.hosted_agent import FEEDBACK_PREFIX, FEEDBACK_SUFFIX, check_correction

    def feedback(*errors: dict[str, object]) -> dict[str, str]:
        return {"role": "user", "content": FEEDBACK_PREFIX + json.dumps(list(errors)) + FEEDBACK_SUFFIX}

    missing: dict[str, object] = {"type": "missing", "loc": ["version"], "msg": "Field required.", "input": None}
    parent: dict[str, Any] = {
        "model": "m",
        "stream": False,
        "max_tokens": 2048,
        "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "t"}],
    }
    good: dict[str, Any] = {
        **parent,
        "messages": [*parent["messages"], {"role": "assistant", "content": "{bad"}, feedback(missing)],
    }
    check_correction(canonical(parent), canonical(good), "{bad", task())
    changes: list[dict[str, object]] = [
        {"stream": 0},
        {"max_tokens": 2048.0},
        {"temperature": 0},
        {"messages": [{"role": "system", "content": "S"}, *good["messages"][1:]]},
        {"messages": [*good["messages"], feedback(missing)]},
        {"messages": [*good["messages"][:2], {"role": "assistant", "content": "{bad}"}, feedback(missing)]},
        {"messages": [*good["messages"][:3], feedback({**missing, "input": "x"})]},
        {"messages": [*good["messages"][:3], feedback({**missing, "loc": ["invented"]})]},
        {"messages": [*good["messages"][:3], feedback(*[missing] * 9)]},
    ]
    for change in changes:
        with pytest.raises(ChainStop, match="correction_history_mismatch"):
            check_correction(canonical(parent), json.dumps({**good, **change}).encode(), "{bad", task())


def test_changed_limits_cannot_restart_a_failed_chain_in_the_run(tmp_path: Path) -> None:
    r = hosted_run(tmp_path)
    receiver = Receiver([reply("{bad")] * 3 + [valid()] * 3)
    assert invoke(r, receiver).reason == "correction_limit"
    for limits in (Limits(timeout_seconds=30), Limits(max_output_tokens=1024), Limits(retries=2)):
        changed = hosted_run(tmp_path, limits=limits)
        again = invoke(changed, receiver)
        assert (again.state, again.reason) == ("failed", "chain_not_restartable")
    assert len(receiver.requests) == 3 and len(r.calls()) == 3


def test_the_application_bounds_sends_when_the_library_would_allow_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Negative control: a widened library retry and request limit still get exactly three sends."""
    from pydantic_ai.usage import UsageLimits as limits

    import latinitas_cards.hosted_agent as hosted_agent

    agent = hosted_agent._agent
    monkeypatch.setattr(hosted_agent, "_agent", lambda ep, route, t, n, send: agent(ep, route, t, 5, send))
    monkeypatch.setattr(hosted_agent, "UsageLimits", lambda request_limit: limits(request_limit=10))
    r = hosted_run(tmp_path)
    receiver = Receiver([reply("{bad")] * 5 + [valid()])
    result = invoke(r, receiver)
    assert (result.state, result.reason) == ("failed", "correction_limit")
    assert len(receiver.requests) == 3 and [c.step for c in chain(r)] == [0, 1, 2]
    assert len(list(r.root.glob("*.request.json"))) == 3


def test_nine_attempts_at_most_with_three_sends(tmp_path: Path) -> None:
    r = hosted_run(tmp_path, limits=Limits(retries=2))
    transient = [TransportFailure("transient"), TransportFailure("transient")]
    receiver = Receiver([*transient, reply("{bad"), *transient, reply("{bad"), *transient, reply("{bad"), valid()])
    result = invoke(r, receiver, cancel=RecordedWaits())
    assert (result.state, result.reason) == ("failed", "correction_limit")
    assert len(receiver.requests) == 9 and receiver.outputs == [valid()]
    assert [(c.step, c.dispatch) for c in chain(r)] == [(s, d) for s in range(3) for d in range(3)]


def test_domain_contract_violation_escapes_the_agent_without_a_retry(tmp_path: Path) -> None:
    r = hosted_run(tmp_path)
    receiver = Receiver([additions(None), additions({"readings": ["du liebst"], "evidence": []})])
    result = invoke(r, receiver, supplied=additions_task())
    assert (result.state, result.reason) == ("failed", "contract_violation")
    assert len(receiver.requests) == 1


def test_wrong_latin_is_typed_and_never_re_prompted(tmp_path: Path) -> None:
    r = hosted_run(tmp_path)
    receiver = Receiver([with_value("perfect"), valid()])
    result = invoke(r, receiver)
    assert result.state == "succeeded" and result.answer is not None
    assert result.answer.assertions[0].value == "perfect" and len(receiver.requests) == 1


def test_blind_role_history_is_separate(tmp_path: Path) -> None:
    r = hosted_run(tmp_path)
    proposal = Receiver([shaped(objections="PROPOSAL-ONLY"), valid()])
    assert invoke(r, proposal).state == "succeeded"
    counter = Receiver([valid()])
    assert invoke(r, counter, role="counter_check").state == "succeeded"
    wire = json.loads(counter.requests[0])
    assert len(wire["messages"]) == 2 and "PROPOSAL-ONLY" not in counter.requests[0].decode()
    assert [c.role for c in chain(r)] == ["proposal", "proposal", "counter_check"]


def test_completed_chain_is_reused_with_its_failure_history(tmp_path: Path) -> None:
    r = hosted_run(tmp_path)
    receiver = Receiver([shaped(extra="x"), valid()])
    assert invoke(r, receiver).state == "succeeded"
    reopened = hosted_run(tmp_path)
    reused = reopened.completed("proposal", task(), SCOPE)
    assert reused is not None and reused.reason == "reused_transport_only_not_acceptance"
    assert invoke(reopened, receiver).reason == "reused_transport_only_not_acceptance"
    assert len(receiver.requests) == 2 and [c.state for c in reopened.calls()] == ["failed", "succeeded"]


def test_old_or_changed_authority_denies_before_send(tmp_path: Path) -> None:
    r = hosted_run(tmp_path)
    receiver = Receiver([valid()])
    current = grant(r)
    data = json.loads(canonical(current))
    old = {k: v for k, v in data.items() if k not in ("permission_id", "correction_chain")} | {"version": 1}
    widened = {k: v for k, v in data.items() if k != "permission_id"}
    widened["correction_chain"] = {**widened["correction_chain"], "max_presend_retries": 2}
    for changed in (old, widened):
        permission = HostedPermission.read_json(canonical({**changed, "permission_id": digest(changed)}))
        result = invoke(r, receiver, permission=permission)
        assert (result.state, result.reason) == ("deferred", "permission_or_scope")
    assert receiver.requests == [] and r.calls() == ()


def test_budget_and_expiry_deny_the_correction_before_send(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    r = hosted_run(tmp_path / "budget")
    receiver = Receiver([shaped(extra="x"), valid()])
    result = invoke(r, receiver, permission=grant(r, max_calls=1))
    assert (result.state, result.reason, len(receiver.requests)) == ("deferred", "budget_exhausted", 1)
    assert [c.reason for c in chain(r)] == ["correction_not_sent:budget_exhausted"]

    later = [False]

    class Clock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> "Clock":
            moment = super().now(tz)
            return moment + timedelta(hours=2) if later[0] else moment

    def expiring(endpoint: Endpoint, body: bytes, timeout: float, cancel: Event) -> bytes:
        later[0] = True
        return shaped(extra="x")

    r = hosted_run(tmp_path / "expiry")
    permission = grant(r)
    monkeypatch.setattr(provider_module, "datetime", Clock)
    result = invoke(r, expiring, permission=permission)
    assert (result.state, result.reason) == ("deferred", "permission_or_scope")
    assert [c.reason for c in chain(r)] == ["correction_not_sent:permission_or_scope"]


def test_history_beyond_the_byte_cap_ends_the_chain_unsent(tmp_path: Path) -> None:
    r = hosted_run(tmp_path)
    receiver = Receiver([shaped(extra="x" * 15000), valid()])
    result = invoke(r, receiver)
    assert (result.state, result.reason) == ("failed", "request_byte_limit")
    assert len(receiver.requests) == 1 and len(receiver.requests[0]) < 16384
    assert [c.reason for c in chain(r)] == ["correction_not_sent:request_byte_limit"]


@pytest.mark.parametrize("failures", [2, 3])
def test_presend_retries_are_bounded_per_step(tmp_path: Path, failures: int) -> None:
    r = hosted_run(tmp_path, limits=Limits(retries=2))
    receiver = Receiver([*(TransportFailure("transient") for _ in range(failures)), valid()])
    waits = RecordedWaits()
    result = invoke(r, receiver, cancel=waits)
    assert result.state == ("succeeded" if failures == 2 else "failed")
    assert len(receiver.requests) == 3 and len(waits.waits) == 2
    assert [c.dispatch for c in chain(r)] == [0, 1, 2]


@pytest.mark.parametrize("outcome", ["unknown", "cancelled_after_reply"])
def test_unknown_or_cancelled_send_stops_without_a_descendant(tmp_path: Path, outcome: str) -> None:
    r = hosted_run(tmp_path)
    cancel = Event()

    def receiver(endpoint: Endpoint, body: bytes, timeout: float, event: Event) -> bytes:
        if outcome == "unknown":
            raise TransportFailure("unknown")
        cancel.set()
        return shaped(extra="x")

    result = invoke(r, receiver, cancel=cancel)
    assert result.state == "unknown"
    assert [c.state for c in chain(r)] == ["unknown"] and result.call_id == chain(r)[0].call_id
    again = invoke(hosted_run(tmp_path), Receiver([valid()]))
    assert (again.state, again.reason) == ("unknown", "chain_not_restartable")


@pytest.fixture
def tls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    key, cert = tmp_path / "key.pem", tmp_path / "cert.pem"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj", "/CN=localhost"]
        + ["-addext", "subjectAltName=DNS:localhost", "-keyout", str(key), "-out", str(cert)],
        check=True,
        capture_output=True,
    )
    monkeypatch.setenv("SSL_CERT_FILE", str(cert))  # Trusted by the spawned worker only.
    return tmp_path


@contextmanager
def tls_receiver(root: Path, outputs: list[bytes], delay: float = 0) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    import ssl
    import time

    seen: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            seen.append({"authorization": self.headers.get("Authorization"), "body": body, "path": self.path})
            time.sleep(delay)
            payload = outputs.pop(0)
            try:
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except OSError:
                pass

        def log_message(self, format: str, *args: object) -> None:
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(root / "cert.pem", root / "key.pem")
    httpd.socket = context.wrap_socket(httpd.socket, server_side=True)
    thread = Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"https://localhost:{httpd.server_port}/v1/chat/completions", seen
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_isolated_worker_alone_attaches_the_credential(tls: Path) -> None:
    with tls_receiver(tls, [shaped(extra="x"), valid()]) as (url, seen):
        ep = GENERIC.model_copy(update={"url": url, "credential_ref": "SYNTHETIC_KEY"})
        r = hosted_run(tls / "run", ep)
        with no_parent_sockets() as connects:
            result = invoke(r, HTTPTransport("sk-synthetic-worker-credential"))
    assert result.state == "succeeded" and connects == []
    assert [s["authorization"] for s in seen] == ["Bearer sk-synthetic-worker-credential"] * 2
    assert [s["path"] for s in seen] == ["/v1/chat/completions"] * 2
    assert [s["body"] for s in seen] == [(r.root / c.request_artifact).read_bytes() for c in chain(r)]
    assert b"placeholder" not in b"".join(s["body"] for s in seen)


def test_process_deadline_leaves_an_unknown_send_and_no_correction(tls: Path) -> None:
    with tls_receiver(tls, [shaped(extra="x"), valid()], delay=3) as (url, seen):
        ep = GENERIC.model_copy(update={"url": url})
        r = hosted_run(tls / "run", ep, Limits(timeout_seconds=1, retries=0))
        result = invoke(r, HTTPTransport())
    assert (result.state, result.reason) == ("unknown", "unknown")
    assert len(seen) == 1 and [c.state for c in chain(r)] == ["unknown"]


def test_local_routes_keep_their_legacy_wire(tmp_path: Path) -> None:
    local = GENERIC.model_copy(update={"url": "http://127.0.0.1:9/v1/chat/completions", "locality": "local"})
    r = hosted_run(tmp_path, local)
    receiver = Receiver([reply(answer())])
    result = r.request(
        "proposal",
        task(),
        recipe="form_recognition",
        scope=SCOPE,
        prompt_version="proposal/3",
        transport=receiver,
        token_bound=len,
    )
    assert result.state == "succeeded" and type(r.calls()[0]) is not ChainCall
    assert receiver.requests[0] == provider_module._request(local, task(), "proposal/3", 2048)


@pytest.mark.parametrize(
    "retrieved,outcome",
    [("valid", "succeeded"), ("shape", "raises"), ("fenced", "failed"), ("assistantless", "failed")],
)
def test_reconciliation_reads_stored_bytes_without_a_correction(tmp_path: Path, retrieved: str, outcome: str) -> None:
    r = hosted_run(tmp_path)
    receiver = Receiver([TransportFailure("unknown", "provider-1"), valid()])
    assert invoke(r, receiver).state == "unknown"
    call = chain(r)[0]
    response = {
        "valid": valid(),
        "shape": shaped(extra="x"),
        "fenced": reply("```" + answer().decode() + "```"),
        "assistantless": reply(answer(), role="user"),
    }
    arguments: dict[str, Any] = dict(
        endpoint=GENERIC,
        task=task(),
        request_sha256=call.request_sha256,
        provider_request_id="provider-1",
        response=response[retrieved],
    )
    with pytest.raises(ValueError, match="task mismatch"):
        r.reconcile(call.call_id, **{**arguments, "task": additions_task()})
    if outcome == "raises":
        with pytest.raises(ValueError):
            r.reconcile(call.call_id, **arguments)
        assert chain(r)[0].state == "unknown"
    else:
        assert r.reconcile(call.call_id, **arguments).state == outcome
        reasons = {"valid": "operator_reconciled", "fenced": "fenced_output", "assistantless": "invalid_envelope"}
        assert chain(r)[0].reason == reasons[retrieved]
    assert len(receiver.requests) == 1 and len(r.calls()) == 1
    reused = r.completed("proposal", task(), SCOPE)
    assert (reused is not None) == (outcome == "succeeded")


GOLDENS = Path(__file__).parent / "goldens" / "hosted_route_bodies.json"


def test_route_initial_and_corrective_bodies_match_frozen_goldens(tmp_path: Path) -> None:
    """Exact prepared bytes per migrated route; a library upgrade or profile drift changes them."""
    bodies: dict[str, list[str]] = {}
    for route, (ep, _) in sorted(ROUTES.items()):
        r = hosted_run(tmp_path / route, ep)
        receiver = Receiver([shaped(extra="x"), valid()])
        assert invoke(r, receiver).state == "succeeded"
        bodies[route] = [body.decode() for body in receiver.requests]
    assert bodies == json.loads(GOLDENS.read_text())


@pytest.mark.parametrize("campaign_calls", [2, 1])
def test_estimated_accounting_reserves_each_correction_before_send(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, campaign_calls: int
) -> None:
    from providers_test import allocate, estimated_settings

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    settings = estimated_settings(GENERIC)
    campaign = allocate(settings, calls=campaign_calls)
    r = ProviderRun(
        tmp_path / "run",
        run_id="synthetic-run",
        config_sha256=digest("config"),
        proposal=GENERIC,
        counter_check=GENERIC,
        accounting=settings,
        limits=Limits(retries=0),
    )
    disclosed = json.loads(r.disclosure(task(), SCOPE, recipe="form_recognition"))
    permission = grant(
        r,
        version=4,
        accounting=settings.model_dump(mode="json"),
        effective_limits_sha256=digest(r.limits),
        max_microdollars=25000000,
        max_execution_seconds=86400,
        possible_existing_credits_use=True,
        input_sha256s=[*disclosed["input_sha256s"], *disclosed["request_sha256s"]],
    )
    receiver = Receiver([shaped(extra="x"), valid()])
    result = r.request(
        "proposal",
        task(),
        recipe="form_recognition",
        scope=SCOPE,
        prompt_version="proposal/3",
        transport=receiver,
        permission=permission,
    )
    charges = campaign.load().charges
    if campaign_calls == 2:
        assert result.state == "succeeded" and len(receiver.requests) == 2
        assert [c.state for c in charges] == ["failed", "succeeded"]
        assert [c.reservation.request_sha256 for c in charges] == [c.request_sha256 for c in chain(r)]
    else:
        assert (result.state, result.reason) == ("deferred", "campaign_budget_exhausted")
        assert len(receiver.requests) == 1 and [c.state for c in charges] == ["failed"]
        assert [c.reason for c in chain(r)] == ["correction_not_sent:campaign_budget_exhausted"]


def test_cancellation_during_backoff_and_chain_deadline_send_nothing_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class CancelOnWait(Event):
        def wait(self, timeout: float | None = None) -> bool:
            self.set()
            return True

    r = hosted_run(tmp_path / "backoff", limits=Limits(retries=2))
    receiver = Receiver([TransportFailure("transient"), valid()])
    result = invoke(r, receiver, cancel=CancelOnWait())
    assert (result.state, result.reason) == ("cancelled", "cancelled_during_backoff")
    assert len(receiver.requests) == 1

    # The disclosed chain bound is 3 × (3 × 60 + 4) = 552 s; pre-send failures still consume it.
    clock = [0.0]
    monkeypatch.setattr("latinitas_cards.providers.time.monotonic", lambda: clock[0])
    steps: list[tuple[float, bytes | Exception]] = [
        (200, TransportFailure("transient")),
        (200, TransportFailure("transient")),
        (59, shaped(extra="x")),
        (59, shaped(extra="x")),
        (0, valid()),
    ]
    sent: list[bytes] = []

    def slow(endpoint: Endpoint, body: bytes, timeout: float, cancel: Event) -> bytes:
        sent.append(body)
        advance, output = steps.pop(0)
        clock[0] += advance
        if isinstance(output, Exception):
            raise output
        return output

    r = hosted_run(tmp_path / "deadline", limits=Limits(retries=2))
    result = invoke(r, slow, cancel=RecordedWaits())
    assert (result.state, result.reason) == ("deferred", "chain_deadline")
    assert len(sent) == 4 and steps == [(0, valid())]
    assert chain(r)[-1].reason == "correction_not_sent:chain_deadline"
