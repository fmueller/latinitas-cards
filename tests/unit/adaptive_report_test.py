"""The fixed status of each adaptive stage outcome; expectations follow the T-274 acceptance classes."""

import re

import pytest
from markdown_it import MarkdownIt

from latinitas_cards.adaptive_report import STATUS_TEXT, AdaptiveChain, ChainEvidence, reason_code, stage_status
from latinitas_cards.pipeline_review import chain_lines


@pytest.mark.parametrize(
    "state,reason,status",
    [
        ("failed", "malformed_output", "format_failure"),
        ("failed", "unexpected_sdk_request", "budget_or_permission_denied"),
        ("deferred", "permission_or_scope", "budget_or_permission_denied"),
        ("deferred", "missing_token_bound", "budget_or_permission_denied"),
        ("failed", "card_budget_exhausted", "budget_or_permission_denied"),
        ("failed", "chain_deadline", "budget_or_permission_denied"),
        # A refused hosted correction keeps the class of its refusal, before or after a resume.
        ("failed", "correction_not_sent:budget_exhausted", "budget_or_permission_denied"),
        ("failed", "correction_not_sent:request_byte_limit", "request_byte_limit"),
        ("deferred", "missing_runtime_credential", "missing_resources"),
        ("failed", "transient", "missing_resources"),
        ("not_requested", "withheld: cltk_analysis_unavailable: form: x", "missing_resources"),
        ("not_requested", "withheld: phrase cue reveals the target", "unsupported_latin"),
        ("unknown", "malformed_output", "unknown_outcome"),
        ("failed", "transport_interrupted", "unknown_outcome"),
        # Another card's unknown call blocks this one: reconcile it and resume; nothing of this card is unknown.
        ("deferred", "in_flight_unknown", "not_evaluated"),
        ("failed", "abstained", "unresolved"),
        ("failed", "prerequisite_artifact_invalid", "not_evaluated"),
        ("failed", "chain_not_restartable", "not_evaluated"),
        ("not_requested", "rule_only_no_model_additions", "zero_call"),
    ],
)
def test_stage_outcomes_map_to_distinct_actionable_statuses(state: str, reason: str, status: str) -> None:
    assert stage_status(state, reason) == status


def test_preparation_prose_never_reaches_the_report() -> None:
    assert reason_code("withheld: cue <img src=x> reveals ` amō") == "withheld_before_call"
    assert reason_code("withheld: prepared root changed: x") == "prepared_root_changed"
    assert reason_code("free <a href=x>text</a>") == "source_or_evidence_unavailable"


def chain(**changes: object) -> AdaptiveChain:
    status = "unresolved"
    values: dict[str, object] = {
        "recipe": "form_translation",
        "recipe_contract": "adaptive-recipes/1",
        "interpretation": "unused",
        "mapper": "adaptive-assertions/1",
        "graph_sha256": "a" * 64,
        "producer": "adaptive-chain/1:x",
        "analyzer": "cltk-latin/2:\n# Forged heading <img src=https://evil.example/x.png>",
        "analysis_configuration_sha256": "b" * 64,
        "max_request_bytes": 16384,
        "max_card_sends": 2,
        "max_card_attempts": 4,
        "root_task_sha256": None,
        "evidence_registry_sha256": None,
        "stage_request_sha256": None,
        "evidence": (
            ChainEvidence(
                id="e1",
                kind="source",
                source="confirmed-deck-mapping",
                reference="x`](https://evil.example)\n\n[click](https://evil.example)",
                version="1",
            ),
        ),
        "skip": None,
        "stages": (),
        "status": status,
        "explanation": STATUS_TEXT[status][0],
        "action": STATUS_TEXT[status][1],
        "authority": "not_acceptance",
    }
    return AdaptiveChain.model_validate({**values, **changes})


def test_hostile_chain_values_stay_inert_and_fixed_texts_are_pinned() -> None:
    html = MarkdownIt("commonmark").render("\n".join(["- Card", *chain_lines(chain())]))
    outside = re.sub(r"<code>.*?</code>", "", html, flags=re.DOTALL)
    for marker in ("evil.example", "Forged heading", "<img", "<a ", "<h1"):
        assert marker not in outside, marker
    for tampered in (
        {"explanation": "Agreement proves the Latin."},
        {"recipe_contract": "x\n# Forged"},
        {"status": "agreement"},
    ):
        with pytest.raises(ValueError):
            chain(**tampered)
