"""Pure corrective-history validation; send-count and wire seams stay in tests/integration/hosted_agent_test.py."""

import json
from typing import Any

import pytest

from latinitas_cards.acceptance_records import Binding, canonical, digest
from latinitas_cards.claim_review import Evidence
from latinitas_cards.hosted_agent import FEEDBACK_PREFIX, FEEDBACK_SUFFIX, check_correction
from latinitas_cards.providers import ChainStop, ModelTask

TASK = ModelTask(
    format="latinitas-model-task",
    version=1,
    task_sha256=digest("task"),
    binding=Binding(
        source_scope="synthetic",
        source_identity="demo",
        source_sha256=digest("public"),
        extraction_sha256=digest("extraction"),
        mapping_sha256=digest("mapping"),
        task_sha256=digest("task"),
        language="en",
        config_sha256=digest("config"),
    ),
    objective="Identify the supplied form.",
    target={"features": {"tense": "present"}},
    source_evidence=(Evidence("public", "demo", "1", "amās"),),
    reference_constraints=(),
)


def test_a_correction_may_only_append_the_answer_and_allowlisted_feedback() -> None:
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
    check_correction(canonical(parent), canonical(good), "{bad", TASK)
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
            check_correction(canonical(parent), json.dumps({**good, **change}).encode(), "{bad", TASK)
