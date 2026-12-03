"""Profile-v4 run wiring: per-card roots, graph stages and the `latinitas-adaptive-comparison` v1 proof.

Each assisted card is prepared from original evidence (T-272), skipped before any reservation when a
frozen zero-call predicate applies, and otherwise dispatched as a proposal then a blind counter-check
that both receive the same root projection. The prepared root is kept immutably, so readers verify
stage outputs against the ledger's call v3 records without re-running the analyzer. Nothing here
grants acceptance; schema validity and agreement are not Latin correctness.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .acceptance import _immutable
from .acceptance_records import canonical, digest
from .adaptive_preparation import ContextualAnalysis, Withheld, prepare, zero_call
from .adaptive_recipes import AdaptiveGraph, AdaptiveTask
from .cltk_execution import CLTKAnalysisV2
from .pipeline_consumers import Rendered, Source, rule_checks
from .providers import HostedPermission, ProviderRun, Scope, StageCall


@dataclass(frozen=True)
class CardStages:
    """An assisted card's immutable root, its disclosed graph, data scope and joint card key."""

    task: AdaptiveTask
    graph: AdaptiveGraph
    scope: tuple[Scope, ...]
    key: str


def card_key(card: Rendered) -> str:
    return digest((card.claims.note_id, card.claims.card_key))


def _root_path(root: Path, card: Rendered) -> Path:
    name = digest({"card": card_key(card), "binding": card.binding, "versions": card.versions})
    return root / "adaptive-tasks" / (name + ".json")


def plan(
    root: Path,
    card: Rendered,
    source: Source,
    graph: AdaptiveGraph,
    scope: tuple[Scope, ...],
    config_sha256: str,
    analyzer: CLTKAnalysisV2,
) -> CardStages | str:
    """The card's stages, or the reason it makes zero calls: rule-only, reference-solved or withheld before any call."""
    if (reason := zero_call(card.recipe, card.claims.assertions, (), None, None)) is not None:
        return reason
    binding = card.binding.model_copy(update={"config_sha256": config_sha256})
    try:
        prepared = prepare(source, card.objective, binding, analyzer)
    except Withheld as error:
        # CLTK ran: keep its observations and isolation proofs for audit even though nothing is sent.
        try:
            _retain(root, error.analysis)
        except ValueError as conflict:
            return "withheld: prepared root changed: " + str(conflict)
        return "withheld: " + str(error)
    except ValueError as error:
        return "withheld: " + str(error)
    checks = rule_checks(source, card, root)
    if (reason := zero_call(card.recipe, card.claims.assertions, checks, prepared.analysis, analyzer)) is not None:
        return reason
    try:
        # Calls bind this root; a later preparation that differs is withheld, never silently re-bound.
        _immutable(_root_path(root, card), canonical(prepared.task))
        _retain(root, prepared.analysis)
    except ValueError as error:
        return "withheld: prepared root changed: " + str(error)
    return CardStages(prepared.task, graph, scope, card_key(card))


def _retain(root: Path, analysis: ContextualAnalysis) -> None:
    """Keep the first full record (isolation proofs, raw output) behind the digest the hypothesis cites.

    An equal reference is the same outcome identity, so a record differing only in timing, raw streams
    or proof detail outside that identity is not a conflict. An unreadable record (such as one cut short
    by a crash) or another analysis's raises instead of being silently kept.
    """
    reference = analysis.reference()
    path = root / "adaptive-tasks" / "analyses" / (reference + ".json")
    try:
        _immutable(path, canonical(analysis))
    except ValueError:
        try:
            same = ContextualAnalysis.read_json(path.read_bytes()).reference() == reference
        except ValueError:
            same = False
        if not same:
            raise ValueError("retained analysis record is unreadable or another analysis's") from None


def stored_root(root: Path, card: Rendered) -> AdaptiveTask:
    task = AdaptiveTask.read_json(_root_path(root, card).read_bytes())
    unbound = {"config_sha256"}
    if task.request.recipe != card.recipe or task.binding.model_dump(exclude=unbound) != card.binding.model_dump(
        exclude=unbound
    ):
        raise ValueError("stored adaptive root differs from the current card")
    return task


def comparison_proof(root: Path, provider: ProviderRun, stages: CardStages, relation: str) -> dict[str, object]:
    """`latinitas-adaptive-comparison` v1, verified against the ledger's call v3 records, the graph and,
    for hosted stages, a stored permission's disclosed request. It never claims independent evidence."""
    task, graph, key = stages.task, stages.graph, stages.key
    calls: dict[str, StageCall] = {}
    for stage in graph.stages:
        endpoint = provider.endpoints[stage.role]
        assert endpoint is not None
        done = provider.stage_completed(stage.role, task, graph, stages.scope, key)
        call = next((c for c in provider.calls() if c.call_id == (done.call_id if done else None)), None)
        if (
            not isinstance(call, StageCall)
            or call.response_sha256 is None
            or (call.stage, call.graph_sha256, call.root_task_sha256, call.stage_request_sha256, call.card_key)
            != (stage.name, digest(graph), task.root_task_sha256, task.stage_request_sha256, key)
            or (call.endpoint_sha256, call.route_sha256) != (stage.endpoint_sha256, stage.route_sha256)
        ):
            raise ValueError("unverifiable adaptive comparison proof")
        if endpoint.locality != "local" and not _disclosed(root, graph, stage.name, task, call):
            raise ValueError("unverifiable adaptive comparison proof")
        calls[stage.name] = call
    return {
        "root_task_sha256": task.root_task_sha256,
        "evidence_registry_sha256": task.evidence_registry_sha256,
        "graph_sha256": digest(graph),
        "stage_requests": {name: call.stage_request_sha256 for name, call in calls.items()},
        "stage_outputs": {name: call.response_sha256 for name, call in calls.items()},
        # Both stages read the same analyzer configuration and hypotheses: a shared dependency, never corroboration.
        "shared_dependencies": {
            "analysis_configuration_sha256": task.analysis_configuration_sha256,
            "analyzer_hypotheses": [i.id for i in task.request.evidence if i.kind == "analyzer-hypothesis"],
        },
        "relation": relation,
    }


def _disclosed(root: Path, graph: AdaptiveGraph, stage: str, task: AdaptiveTask, call: StageCall) -> bool:
    expected = (digest(graph), stage, task.stage_request_sha256, call.root_request_sha256)
    for path in sorted((root / "permissions").glob("*.json")):
        permission = HostedPermission.read_json(path.read_bytes())
        for request in permission.disclosed_requests():
            if (request.graph_sha256, request.stage, request.stage_request_sha256, request.request_sha256) == expected:
                return True
    return False
