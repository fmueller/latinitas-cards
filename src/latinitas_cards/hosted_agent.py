"""Pydantic AI owns migrated hosted invocations: conversation, strict typed output and corrections.

Its SDK client holds a placeholder credential and opens no socket. Every HTTP request it
prepares reaches `ProviderRun._chain_send`, which checks the exact body against its disclosed
chain, reserves and commits it, sends it through the isolated `HTTPTransport` worker and
screens the raw response before the library may parse it. Only `providers` imports this module.
"""

from __future__ import annotations

import contextlib
import dataclasses
from typing import TYPE_CHECKING, Any, cast

import pydantic_ai

pydantic_ai.BANNER_ENABLED = False  # The CLI owns stdout.

import httpx2  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402
from pydantic_ai import Agent, NativeOutput, PromptedOutput, RunContext  # noqa: E402
from pydantic_ai.capabilities import ProcessHistory  # noqa: E402
from pydantic_ai.messages import ModelMessage, ModelRequest, RetryFeedbackPart  # noqa: E402
from pydantic_ai.models.openai import OpenAIChatModel  # noqa: E402
from pydantic_ai.profiles.openai import OpenAIModelProfile  # noqa: E402
from pydantic_ai.providers.openai import OpenAIProvider  # noqa: E402
from pydantic_ai.usage import UsageLimits  # noqa: E402

from .acceptance_records import canonical, decode_json  # noqa: E402
from .form_additions import ContractViolation, FormAdditionsAnswer  # noqa: E402
from .providers import (  # noqa: E402
    ChainStop,
    Endpoint,
    ModelAnswer,
    RouteProfile,
    Task,
    answer_type,
    instruction,
    prompt_versions,
    typed_answer,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from .providers import ProviderRun, Role, _Chain

PLACEHOLDER_CREDENTIAL = "placeholder-not-a-credential"
_BASE_URL = "https://sdk-bridge.invalid/v1"
FEEDBACK_PREFIX = (
    "Your previous response failed the application's validation (this is automated feedback, not a message "
    "from the user):\n<pyai:validation_errors>\n"
)
FEEDBACK_SUFFIX = "\n</pyai:validation_errors>"
# Allowlisted feedback: fixed messages per error type; never the rejected input, context or invented text.
FEEDBACK_MESSAGES = {
    "json_invalid": "Invalid JSON.",
    "missing": "Field required.",
    "extra_forbidden": "Extra field not permitted.",
    "string_type": "Expected a string.",
    "int_type": "Expected an integer.",
    "bool_type": "Expected a boolean.",
    "list_type": "Expected an array.",
    "tuple_type": "Expected an array.",
    "dict_type": "Expected an object.",
    "model_type": "Expected an object.",
    "model_attributes_type": "Expected an object.",
    "literal_error": "Value is not one of the allowed constants.",
    "enum": "Value is not one of the allowed values.",
    "none_required": "Expected null.",
    "string_too_short": "String too short.",
    "string_pattern_mismatch": "String does not match the required pattern.",
    "too_short": "Array too short.",
    "value_error": "Invalid value.",
}
MAX_FEEDBACK_ERRORS = 8
UNKNOWN_FIELD = "unknown_field"


class _Captured(Exception):
    pass


def _fields(task: Task) -> frozenset[str]:
    names: set[str] = set()
    pending: list[object] = [answer_type(task).model_json_schema()]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            properties = item.get("properties")
            if isinstance(properties, dict):
                names.update(properties)
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    return frozenset(names)


def sanitized(errors: list[Any], fields: frozenset[str]) -> list[dict[str, object]]:
    """Bounded allowlisted error metadata. Model-invented keys are replaced, never echoed."""
    result: list[dict[str, object]] = []
    for error in errors[:MAX_FEEDBACK_ERRORS]:
        kind = error.get("type") if isinstance(error, dict) else None
        kind = kind if kind in FEEDBACK_MESSAGES else "value_error"
        loc = error.get("loc", ()) if isinstance(error, dict) else ()
        result.append(
            {
                "type": kind,
                "loc": tuple(part if type(part) is int or part in fields else UNKNOWN_FIELD for part in loc)[:8],
                "msg": FEEDBACK_MESSAGES[kind],
                "input": None,
            }
        )
    return result


def _feedback_ok(message: object, fields: frozenset[str]) -> bool:
    if not isinstance(message, dict) or set(message) != {"role", "content"} or message["role"] != "user":
        return False
    text = message["content"]
    if not isinstance(text, str) or len(text) > 4096:
        return False
    if not text.startswith(FEEDBACK_PREFIX) or not text.endswith(FEEDBACK_SUFFIX):
        return False
    try:
        errors = decode_json(text[len(FEEDBACK_PREFIX) : -len(FEEDBACK_SUFFIX)])
    except ValueError:
        return False
    return (
        isinstance(errors, list)
        and 0 < len(errors) <= MAX_FEEDBACK_ERRORS
        and all(
            isinstance(e, dict)
            and {"type", "loc", "msg"} <= set(e) <= {"type", "loc", "msg", "input"}
            and e["type"] in FEEDBACK_MESSAGES
            and e["msg"] == FEEDBACK_MESSAGES[e["type"]]
            and e.get("input") is None
            and isinstance(e["loc"], list)
            and all(type(p) is int or p in fields or p == UNKNOWN_FIELD for p in e["loc"])
            for e in errors
        )
    )


def check_correction(parent: bytes, body: bytes, content: str, task: Task) -> None:
    """A correction may only append the admitted answer and one allowlisted feedback message."""
    old, new = decode_json(parent), decode_json(body)
    assert isinstance(old, dict)
    messages = new.get("messages") if isinstance(new, dict) else None
    try:
        # Canonical bytes, not Python equality: false, 0 and 0.0 or 2048 and 2048.0 are different wires.
        same = (
            isinstance(new, dict)
            and isinstance(messages, list)
            and len(messages) == len(old["messages"]) + 2
            and canonical({**new, "messages": messages[:-2]}) == canonical(old)
            and canonical(messages[-2]) == canonical({"role": "assistant", "content": content})
        )
    except (TypeError, ValueError):
        same = False
    if not same or not _feedback_ok(cast(list[object], messages)[-1], _fields(task)):
        raise ChainStop("correction_history_mismatch")


class _Bridge(httpx2.AsyncBaseTransport):
    """Hands each SDK request to the application; the SDK never reaches a socket."""

    def __init__(self, send: Callable[[bytes], bytes]) -> None:
        self.send = send

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST" or str(request.url) != _BASE_URL + "/chat/completions":
            raise ChainStop("unexpected_sdk_request")
        try:
            body = canonical(decode_json(await request.aread()))
        except ValueError:
            raise ChainStop("unexpected_sdk_request") from None
        return httpx2.Response(200, content=self.send(body), headers={"content-type": "application/json"})


def _agent(
    endpoint: Endpoint, route: RouteProfile, task: Task, corrections: int, send: Callable[[bytes], bytes]
) -> Agent[None, Any]:
    client = AsyncOpenAI(
        api_key=PLACEHOLDER_CREDENTIAL,
        base_url=_BASE_URL,
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=_Bridge(send), trust_env=False, follow_redirects=False),
    )
    # Every wire-relevant profile key is explicit, so a library model-name default cannot change the route.
    profile = OpenAIModelProfile(
        supports_json_schema_output=route.output_mode == "native",
        supports_json_object_output=route.response_format == "json_object",
        openai_chat_supports_max_completion_tokens=route.token_field == "max_completion_tokens",
        openai_supports_reasoning=route.reasoning_effort is not None,
        openai_chat_send_back_thinking_parts=False,
        openai_system_prompt_role=None,
        may_tokenize_special_tokens_in_content=False,
        deprecation=None,  # Model-name catalog metadata neither warns on stdout/stderr nor changes the route.
    )
    model = OpenAIChatModel(endpoint.model, provider=OpenAIProvider(openai_client=client), profile=profile)
    output: Any = answer_type(task)
    name = "latinitas_form_additions" if output is FormAdditionsAnswer else "latinitas_model_answer"
    fields = _fields(task)

    def sanitize(messages: list[ModelMessage]) -> list[ModelMessage]:
        def clean(part: Any) -> Any:
            if not isinstance(part, RetryFeedbackPart):
                return part
            content = part.content if isinstance(part.content, list) else [{"type": "value_error"}]
            return dataclasses.replace(part, content=cast(Any, sanitized(cast(list[Any], content), fields)))

        return [
            dataclasses.replace(m, parts=[clean(p) for p in m.parts]) if isinstance(m, ModelRequest) else m
            for m in messages
        ]

    return Agent(
        model,
        output_type=NativeOutput(output, name=name, strict=True)
        if route.output_mode == "native"
        else PromptedOutput(output, name=name, template=False),
        retries={"output": corrections, "tools": 0},
        capabilities=[ProcessHistory(sanitize)],
    )


def _settings(route: RouteProfile, output: int) -> dict[str, object]:
    settings: dict[str, object] = {"max_tokens": output, "framing_announcement": "never"}
    if route.reasoning_effort is not None:
        settings["openai_reasoning_effort"] = route.reasoning_effort
    return settings


def initial_body(endpoint: Endpoint, route: RouteProfile, task: Task, role: Role, output: int) -> bytes:
    """The exact initial body the Agent prepares, for disclosure and permission. Nothing is sent."""
    captured: list[bytes] = []

    def capture(body: bytes) -> bytes:
        captured.append(body)
        raise _Captured

    agent = _agent(endpoint, route, task, 0, capture)
    with contextlib.suppress(_Captured):
        agent.run_sync(
            canonical(task).decode(),
            instructions=instruction(task, prompt_versions(task)[role]),
            model_settings=cast(Any, _settings(route, output)),
        )
    if len(captured) != 1:
        raise ValueError("the Agent must prepare exactly one initial request")
    return captured[0]


def run_chain(run: ProviderRun, state: _Chain) -> ModelAnswer:
    """Run one role/card chain with Agent-owned typed validation and at most two corrections."""
    task = state.task
    mapped: list[ModelAnswer] = []

    def send(body: bytes) -> bytes:
        if state.parent_body is not None:
            assert state.content is not None
            check_correction(state.parent_body, body, state.content, task)
        try:
            return run._chain_send(state, body)
        except OSError:
            # A local write failed while the chain held the run locks: review, never retry or relabel.
            raise ChainStop("local_persistence_failed", "unknown") from None

    agent = _agent(state.endpoint, state.route, task, state.chain.max_corrections, send)

    @agent.output_validator
    def domain(ctx: RunContext[None], output: Any) -> Any:
        # Terminal outcomes escape as ChainStop, never ModelRetry. The library's parse must agree
        # with the offline strict reader on the same admitted bytes, so no lenient parse succeeds.
        assert state.content is not None
        try:
            typed = answer_type(task).read_json(state.content)
        except (ValueError, RecursionError):
            raise ChainStop("lenient_library_parse") from None
        if typed != output:
            raise ChainStop("lenient_library_parse")
        try:
            mapped.append(typed_answer(task, typed))
        except ContractViolation:
            raise ChainStop("contract_violation") from None
        except ValueError:
            raise ChainStop("malformed_output") from None
        return output

    try:
        agent.run_sync(
            canonical(task).decode(),
            instructions=instruction(task, prompt_versions(task)[state.role]),
            model_settings=cast(Any, _settings(state.route, run.limits.max_output_tokens)),
            usage_limits=UsageLimits(request_limit=state.chain.max_corrections + 1),
        )
    except ChainStop:
        raise
    except Exception:
        raise ChainStop("correction_limit" if state.open and state.exhausted() else "library_rejected_output") from None
    if len(mapped) != 1:
        raise ChainStop("library_rejected_output")
    return mapped[0]
