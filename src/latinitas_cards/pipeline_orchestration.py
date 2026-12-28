"""Bounded pipeline-local execution over the existing evidence and batch stores.

Transport results are inspectable hypotheses. Neither agreement nor this runner
supplies missing class-specific evidence, human review, or curated approval.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from typing import Literal, Self, cast
from uuid import uuid4

from pydantic import JsonValue, model_validator

from .acceptance import (
    _immutable,
    check_envelope,
    load_stage,
    reusable_stage,
    save_stage,
    save_stage_record,
    stage_artifact,
)
from .acceptance_policy import SupportRegistry, implementation_digest
from .acceptance_records import (
    Assertion,
    Binding,
    Check,
    Hash,
    Record,
    Stage,
    StageName,
    Text,
    Versions,
    canonical,
    decode_json,
    digest,
)
from .acceptance_registry import SUPPORT_REGISTRY
from .adaptive_recipes import AdaptiveTask, graph_commitments
from .adaptive_runtime import CardStages, card_key, comparison_proof, plan, stored_root
from .claim_review import Evidence
from .cltk_configuration import AnalysisConfiguration, build_configuration
from .cltk_evidence import production_comparisons
from .cltk_execution import CLTKAnalysisV2, ComparisonV2
from .cltk_library import BoundComparison, CLTKLatinLibrary
from .cltk_resolution import resolve
from .deck_evidence import CHECKER, DeckTask, analyze_deck
from .delegated_pipeline import check_export, open_run
from .delegation_store import default_directory
from .form_additions import RECIPE_ADDITIONS, FormAdditionsTask, FormFacts, requested
from .html_text import source_html_to_text
from .latin_library import LocalStanza, ProcessingUnavailable
from .pipeline_batches import _atomic, run_lock
from .pipeline_consumers import (
    Analysis,
    FormObjective,
    Objectives,
    Rendered,
    Run,
    Source,
    _cell,
    _decide,
    _entry,
    _export,
    _form,
    _versions,
    adaptive_graphs,
    current_cards,
    load_run,
    load_source,
    preview,
    rule_checks,
)
from .pipeline_profile import PipelineProfile, load_pipeline_profile
from .pipeline_reporting import build_report, safe_snapshot
from .pipeline_review import pair_state, render
from .providers import (
    ChainStop,
    Endpoint,
    HostedPermission,
    HTTPTransport,
    Limits,
    ModelTask,
    ProviderRun,
    Role,
    Scope,
    Span,
    Task,
    compare_answers,
    prompt_versions,
)
from .semantic_comparison import compare_source_answers
from .source_streams import OutputRefused
from .state_files import among_mandates, reject_state

STAGES: tuple[StageName, ...] = (
    "ingest",
    "analyze",
    "propose",
    "counter_check",
    "decide",
    "select",
    "render",
    "export",
)
PREREQUISITES: dict[StageName, StageName] = {"analyze": "ingest", "propose": "analyze", "counter_check": "propose"}
COVERAGE = (
    "Only supplied, confirmed source cells and finite rule recipes are enumerated. "
    "Independent Bennett diagnostics cover explicitly attested form/component/context cells and "
    "constructed phrases over five selected bilingual lexical readings, "
    "not arbitrary paradigms or exhaustive interpretation. "
    "Finite reviewed meaning/clause projections cover only their exact constructed cells and utterance vocabulary. "
    "Library morphology alone is not rendered-clause/translation entailment. Unsupported assertions remain withheld; "
    "model agreement grants no authority. Human reviews remain separately bound; curated approvals require T196."
)


class Execution(Record):
    format: Literal["latinitas-pipeline-execution"] = "latinitas-pipeline-execution"
    version: Literal[1] = 1
    run_id: Text
    ledger_config_sha256: Text
    output: Text
    library_resources: Text | None
    offline: bool = False
    local_only: bool = False


class ExecutionV2(Record):
    """Profile-v3 execution bound to one immutable CLTK analysis configuration."""

    format: Literal["latinitas-pipeline-execution"] = "latinitas-pipeline-execution"
    version: Literal[2] = 2
    run_id: Text
    ledger_config_sha256: Text
    output: Text
    library_resources: Text
    offline: bool = False
    local_only: bool = False
    analysis_configuration_sha256: Hash

    @model_validator(mode="after")
    def absolute_resources(self) -> Self:
        if not Path(self.library_resources).is_absolute():
            raise ValueError("execution v2 requires an absolute library resources directory")
        return self


type AnyExecution = Execution | ExecutionV2


class RequestContext(Record):
    endpoint: Endpoint
    task: ModelTask | FormAdditionsTask | AdaptiveTask
    recipe: Text
    scope: tuple[Scope, ...]


class Cancellation(Event):
    """The cancel command can interrupt HTTP polling without taking the writer lock."""

    def __init__(self, root: Path) -> None:
        super().__init__()
        self.path = root / "cancelled"

    def is_set(self) -> bool:
        return super().is_set() or self.path.exists()


def load_execution(root: Path) -> AnyExecution:
    data = (root / "execution.json").read_bytes()
    raw = decode_json(data)
    if isinstance(raw, dict) and raw.get("format") == "latinitas-pipeline-execution" and raw.get("version") == 2:
        return ExecutionV2.read_json(data)
    # Only execution-v2 preparation writes this file; a v1 record beside it is a downgrade.
    if os.path.lexists(root / "analysis-config.json"):
        raise ValueError("execution v1 record conflicts with the run's analysis configuration")
    return Execution.read_json(data)


def _has_v2_evidence(path: Path) -> bool:
    """Whether a retained record's own versions name the execution-v2 analyzer (never model/reviewer text)."""
    try:
        raw = decode_json(path.read_bytes())
    except (OSError, ValueError):
        return False  # Unreadable or malformed records keep their existing per-card handling.
    versions = raw.get("versions") if isinstance(raw, dict) else None
    analyzer = versions.get("analyzer") if isinstance(versions, dict) else None
    return isinstance(analyzer, str) and analyzer.startswith("cltk-latin/2:")


def analysis_configuration(root: Path, state: ExecutionV2) -> AnalysisConfiguration:
    configuration = AnalysisConfiguration.read_json((root / "analysis-config.json").read_bytes())
    if digest(configuration) != state.analysis_configuration_sha256:
        raise ValueError("run analysis configuration does not match its execution record")
    return configuration


def analyzer(root: Path, state: AnyExecution) -> CLTKLatinLibrary | CLTKAnalysisV2:
    """The profile-v3 analyzer this run was prepared with; v1 runs keep their original library."""
    if isinstance(state, ExecutionV2):
        return CLTKAnalysisV2(analysis_configuration(root, state), Path(state.library_resources))
    return CLTKLatinLibrary(Path(state.library_resources) if state.library_resources else None)


def _analysis(state: AnyExecution) -> str | None:
    return state.analysis_configuration_sha256 if isinstance(state, ExecutionV2) else None


def _config(profile: PipelineProfile, analysis: str | None = None) -> str:
    # Input commitments are checked per request, so editing a sibling does not
    # invalidate unrelated completed calls. Permissions still bind exact bodies.
    config: dict[str, object] = {
        "language": profile.language,
        "layout": profile.layout,
        "policy": profile.policy,
        "checker": implementation_digest(),
    }
    if analysis is not None:
        config["analysis_configuration"] = analysis
    if profile.version == 4:
        # Every disclosed graph, so any graph change is a new configuration; v1-v3 digests are unchanged.
        assert analysis is not None
        config["graphs"] = graph_commitments(g for g in adaptive_graphs(profile, analysis).values() if g)
    return digest(config)


def _provider(root: Path, state: AnyExecution, profile: PipelineProfile) -> ProviderRun:
    if isinstance(state, ExecutionV2):
        # Every provider entry point, including reconciliation, refuses a tampered run configuration.
        analysis_configuration(root, state)
    return ProviderRun(
        root / "providers",
        run_id=state.run_id,
        config_sha256=_config(profile, _analysis(state)),
        ledger_config_sha256=state.ledger_config_sha256,
        proposal=profile.providers.proposal,
        counter_check=profile.providers.counter_check,
        limits=Limits(**profile.processing.model_dump(include=set(Limits.model_fields))),
        accounting=profile.accounting,
    )


def prepare(
    profile_path: Path,
    output: Path,
    objectives_path: Path | None = None,
    library_resources: Path | None = None,
    *,
    offline: bool = False,
    local_only: bool = False,
    analysis_config: Path | None = None,
) -> Path:
    if output.exists():
        raise ValueError("choose a new output directory; use resume for an existing run")
    profile = load_pipeline_profile(profile_path)
    objectives = (
        Objectives.read_json(objectives_path.read_bytes())
        if objectives_path
        else Objectives(format="latinitas-grammar-objectives", version=1, forms=(), phrases=())
    )
    root = output / "run"
    reject_state(directory=output)
    if among_mandates(root, default_directory(profile_path)):
        raise OutputRefused(output, "lies among the delegation mandates; choose another folder")
    if profile.version != 4:  # v4 cards need the run's analysis configuration; validated once it is staged.
        current_cards(profile_path, profile, objectives, root)
    # Validate operational hard limits before allocating a run or dispatching.
    Limits(**profile.processing.model_dump(include=set(Limits.model_fields)))
    if local_only and any(
        e and e.locality != "local" for e in (profile.providers.proposal, profile.providers.counter_check)
    ):
        raise ValueError("local_only requires all endpoints and upstream processing to be local")
    configuration = None
    if profile.version not in (3, 4):
        if analysis_config is not None:
            raise ValueError("--analysis-config requires a profile-v3/v4 execution-v2 run")
    else:
        if library_resources is None:
            raise ValueError("execution v2 requires --library-resources with complete local CLTK/Stanza Latin models")
        requested = AnalysisConfiguration.read_json(analysis_config.read_bytes()) if analysis_config else None
        try:
            configuration = build_configuration(
                library_resources.resolve(), requested.package if requested else "default"
            )
        except ProcessingUnavailable as error:
            raise ValueError(str(error)) from error
        if requested is not None and requested != configuration:
            raise ValueError(
                "analysis configuration does not match the preflighted package, resources or implementation"
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    # No public run exists until both manifests and its empty spending ledger
    # are committed. A published run must never recreate a missing ledger.
    with TemporaryDirectory(prefix=".pipeline-initializing-", dir=output.parent) as temporary:
        staging = Path(temporary) / "output"
        staged_root = staging / "run"
        staging.mkdir(mode=0o700)
        staged_root.mkdir(mode=0o700)
        run_id = uuid4().hex
        _atomic(
            staged_root / "run.json",
            canonical(
                Run(
                    format="latinitas-grammar-run",
                    version=1,
                    profile_path=str(profile_path.resolve()),
                    profile=profile,
                    objectives=objectives,
                )
            ),
        )
        state: AnyExecution
        if configuration is None:
            state = Execution(
                run_id=run_id,
                ledger_config_sha256=digest({"run_id": run_id}),
                output=str(output.resolve()),
                library_resources=str(library_resources.resolve()) if library_resources else None,
                offline=offline,
                local_only=local_only,
            )
        else:
            assert library_resources is not None
            _atomic(staged_root / "analysis-config.json", canonical(configuration))
            state = ExecutionV2(
                run_id=run_id,
                ledger_config_sha256=digest({"run_id": run_id}),
                output=str(output.resolve()),
                library_resources=str(library_resources.resolve()),
                offline=offline,
                local_only=local_only,
                analysis_configuration_sha256=digest(configuration),
            )
        _atomic(staged_root / "execution.json", canonical(state))
        if profile.version == 4:
            current_cards(profile_path, profile, objectives, staged_root)
        _atomic(staged_root / "accounting-custody.json", canonical(profile.accounting))
        _provider(staged_root, state, profile).initialize()
        staging.rename(output)
    return root


def _task(
    card: Rendered, source: Source, profile: PipelineProfile, analysis: str | None = None
) -> tuple[Task, tuple[Scope, ...]] | None:
    """The card's answer-free model task, or None for a rule-only form card."""
    objective = card.objective
    if isinstance(objective, FormObjective) and not RECIPE_ADDITIONS.get(card.recipe):
        return None
    evidence, scopes = _sources(card, source, profile)
    binding = card.binding.model_copy(update={"config_sha256": _config(profile, analysis)})
    if isinstance(objective, FormObjective):
        assert objective.form is not None
        form = _form(source, _entry(source, objective.entry, objective.sense)[0], objective.form)
        # Rules fixed every other card field; the task carries only facts and the requested additions.
        additions = FormAdditionsTask(
            format="latinitas-form-additions-task",
            version=1,
            task_sha256=binding.task_sha256,
            binding=binding,
            recipe=cast(Literal["form_translation", "ppp_translation"], card.recipe),
            sense_key=objective.sense,
            form=FormFacts(surface=form.text, features=form.features, source_role=form.source_role),
            requested=requested(card.recipe),
            source_evidence=tuple(dict.fromkeys(evidence)),
            reference_constraints=(),
        )
        return additions, tuple(dict.fromkeys(scopes))
    registry = SupportRegistry.read_json(canonical(SUPPORT_REGISTRY))
    keys = next(e.target for e in registry.entries if e.recipe == card.recipe)
    features = None
    if objective.target:
        selected_binding = next(b for b in objective.selection.bindings if b.role == objective.target)
        features = _form(
            source, _entry(source, selected_binding.entry, selected_binding.sense)[0], selected_binding.form
        ).features
    feature_values = cast(dict[str, JsonValue], features.model_dump(exclude_none=True)) if features else {}
    values: dict[str, JsonValue] = {
        "meaning": profile.language,
        "features": feature_values,
        "context": "selected controlled phrase",
        **feature_values,
    }
    target: dict[str, JsonValue] = {key: values[key] for key in keys}
    pattern = next(p for p in source.data.patterns if p.key == objective.selection.pattern)
    contexts = objective.reference.contexts if card.recipe == "phrase_translation" else ()
    request_objective = canonical(
        {
            "recipe": card.recipe,
            "family": pattern.family,
            "function_words": pattern.function_words,
            "bindings": objective.selection.bindings,
            "contexts": contexts,
            "target": objective.target,
            "distinction": objective.distinction,
            "assertions": tuple({"id": a.id, "kind": a.kind} for a in card.claims.assertions),
        }
    ).decode()
    # Repeated entries or contexts share identical evidence and scopes; distinct equal-length contexts share a scope.
    evidence, scopes = list(dict.fromkeys(evidence)), list(dict.fromkeys(scopes))
    task = ModelTask(
        format="latinitas-model-task",
        version=1,
        task_sha256=binding.task_sha256,
        binding=binding,
        objective=request_objective,
        target=target,
        source_evidence=tuple(evidence),
        reference_constraints=(),
    )
    task.validate_recipe(card.recipe)
    return task, tuple(scopes)


def _sources(card: Rendered, source: Source, profile: PipelineProfile) -> tuple[list[Evidence], list[Scope]]:
    """The card's confirmed source cells, entries and, for phrases, pattern and contexts, with their data scopes."""
    objective = card.objective
    bindings = (
        ((objective.entry, objective.sense, objective.form, objective.anchors),)
        if isinstance(objective, FormObjective)
        else tuple((b.entry, b.sense, b.form, ()) for b in objective.selection.bindings)
    )
    evidence: list[Evidence] = []
    scopes: list[Scope] = []
    for identity, sense_key, form_key, anchors in bindings:
        entry, sense = _entry(source, identity, sense_key)
        record = source.records[identity]
        fields = source.deck.fields
        selected = []
        lemma = source_html_to_text(record.fields.get(fields.lexical_entry_field, "")).strip()
        if fields.meaning_field is None:
            raise ValueError("confirmed meaning mapping required")
        cells = [
            _cell(record, (fields.lexical_entry_field,), lemma),
            _cell(record, (fields.meaning_field,), sense.meaning),
        ]
        for key in (form_key,) if form_key else anchors:
            form = _form(source, entry, key)
            cells.append(_cell(record, (fields.lexical_entry_field, fields.principal_parts_field), form.text))
        for cell in dict.fromkeys(cells):
            text = cell.extract(record)
            extracted = " ".join(source_html_to_text(record.fields[cell.field]).split())
            start = extracted.find(text)
            if start < 0:
                raise ValueError("mapped span is absent from extracted field")
            selected.append({"field": cell.field, "start": start, "end": start + len(text), "text": text})
            scopes.append(
                Scope(
                    source_identity=identity,
                    fields=(cell.field,),
                    spans=(Span(start=start, end=start + len(text)),),
                    language=profile.language,
                )
            )
        evidence.append(
            Evidence("confirmed-deck-mapping", source.scope + "/" + identity, "1", canonical(selected).decode())
        )
        supplied = canonical({"entry": entry, "identity": asdict(source.identities[identity])}).decode()
        evidence.append(
            Evidence(
                "unverified-form-entry" if isinstance(objective, FormObjective) else "unverified-phrase-entry",
                source.scope + "/" + identity,
                "1",
                supplied,
            )
        )
        scopes.append(
            Scope(
                source_identity=identity,
                fields=("phrase-input/entry",),
                spans=(Span(start=0, end=len(supplied)),),
                language=profile.language,
            )
        )
    if isinstance(objective, FormObjective):
        return evidence, scopes
    pattern = next(p for p in source.data.patterns if p.key == objective.selection.pattern)
    supplied_pattern = canonical(pattern).decode()
    evidence.append(
        Evidence("unverified-phrase-pattern", source.scope + "/" + card.binding.source_identity, "1", supplied_pattern)
    )
    scopes.append(
        Scope(
            source_identity=card.binding.source_identity,
            fields=("phrase-input/pattern",),
            spans=(Span(start=0, end=len(supplied_pattern)),),
            language=profile.language,
        )
    )
    contexts = objective.reference.contexts if card.recipe == "phrase_translation" else ()
    for context in contexts:
        evidence.append(
            Evidence("unverified-phrase-context", source.scope + "/" + card.binding.source_identity, "1", context)
        )
        scopes.append(
            Scope(
                source_identity=card.binding.source_identity,
                fields=("phrase-objective/context",),
                spans=(Span(start=0, end=len(context)),),
                language=profile.language,
            )
        )
    return evidence, scopes


def _stage(root: Path, state: AnyExecution, card: Rendered, name: StageName, envelope: dict[str, object]) -> str:
    identity = digest({"stage": name, "binding": card.binding, "versions": card.versions, "envelope": envelope})
    return save_stage(
        root,
        run_id=state.run_id,
        stage_id=identity,
        stage=name,
        binding=card.binding,
        versions=card.versions,
        envelope=envelope,
    ).stage_id


def _analyze(root: Path, state: AnyExecution, card: Rendered, source: Source) -> dict[str, object]:
    profile_version: int = load_run(root).profile.version
    cltk_mode = profile_version in (3, 4)
    resources = Path(state.library_resources) if state.library_resources else None
    library: CLTKLatinLibrary | CLTKAnalysisV2 | LocalStanza | None
    if cltk_mode:
        library = analyzer(root, state)
    elif resources:
        library = LocalStanza(resources)
    else:
        library = None
    independent = rule_checks(source, card, root)
    comparisons: tuple[BoundComparison | ComparisonV2, ...] = ()
    if cltk_mode and isinstance(library, CLTKLatinLibrary | CLTKAnalysisV2):
        comparisons = production_comparisons(source, card, library)
    context_inputs: tuple[object, ...] = (
        card.binding,
        card.versions,
        card.claims.assertions,
        library.version if library else None,
        independent,
    )
    if cltk_mode:
        # Retained evidence keeps raw timing/streams; the reuse context binds only their stable identity.
        context_inputs += (tuple(c.identity() if isinstance(c, ComparisonV2) else c for c in comparisons),)
    context = digest(context_inputs)
    metadata_path = root / "analysis-contexts" / card.analysis_path.name
    if metadata_path.exists():
        metadata = decode_json(metadata_path.read_bytes())
        if not isinstance(metadata, dict):
            raise ValueError("invalid analysis context")
        if metadata.get("context") == context:
            if hashlib.sha256(card.analysis_path.read_bytes()).hexdigest() != metadata["analysis_digest"]:
                raise ValueError("analysis artifact digest mismatch")
            old = Analysis.read_json(card.analysis_path.read_bytes())
            for identity in old.stage_ids:
                stage_artifact(root, load_stage(root, identity))
            cached = cast(dict[str, object], metadata["outcome"])
            if cached.get("state") != "failed":
                return {**cached, "_reused": True}
    library_state = "not_configured"
    # A v1 record has no resolution; the acceptance reader refuses it in an execution-v2 run.
    resolved = tuple(
        (
            c,
            resolve(
                c,
                card.claims.assertions,
                independent,
                library.configuration.checker_sha256,
                binding=card.binding,
                versions=card.versions,
                cells=card.claims.decisions[0].reader.cells,
                objective=card.objective,
                presentation_config=card.presentation_config,
            )
            if isinstance(library, CLTKAnalysisV2) and isinstance(c, ComparisonV2)
            else None,
        )
        for c in comparisons
    )
    constraints: tuple[Evidence, ...] = tuple(
        e for c, r in resolved for e in (c.evidence(), *((r.evidence(),) if r else ()))
    )
    # Comparisons that withhold rule checks; only complete independent support lifts a disagreement.
    blocking = tuple(
        c
        for c, r in resolved
        if c.outcome in ("incompatible", "unavailable", "disagreement")
        and (r is None or r.status != "reference-resolved")
    )
    if comparisons:
        # Execution-v2 combined outcomes keep the v1 library states downstream.
        v2 = {"corroboration": "compatible", "disagreement": "incompatible"}
        outcomes = {v2.get(c.outcome, c.outcome) for c in comparisons}
        if "unavailable" in outcomes:
            library_state = "unavailable"
        elif "incompatible" in outcomes:
            library_state = "incompatible"
        elif "unknown" in outcomes:
            library_state = "unknown"
        else:
            library_state = "compatible"
    # Tests substitute LocalStanza, so select the legacy library by exclusion rather than isinstance.
    if (
        not cltk_mode
        and library is not None
        and not isinstance(library, CLTKLatinLibrary | CLTKAnalysisV2)
        and isinstance(card.objective, FormObjective)
        and card.objective.form
    ):
        objective = card.objective
        entry, sense = _entry(source, objective.entry, objective.sense)
        assert objective.form is not None
        form = _form(source, entry, objective.form)
        meaning_field = source.deck.fields.meaning_field
        if meaning_field is None:
            raise ValueError("confirmed meaning mapping required")
        try:
            analysis = analyze_deck(
                root,
                record=source.records[entry.identity],
                profile=source.deck,
                source_scope=source.scope,
                task=DeckTask(
                    form=_cell(
                        source.records[entry.identity],
                        (source.deck.fields.principal_parts_field, source.deck.fields.lexical_entry_field),
                        form.text,
                    ),
                    meaning=_cell(source.records[entry.identity], (meaning_field,), sense.meaning),
                    pos=entry.pos,
                    features=form.features,
                    source_role=form.source_role,
                    selected_sense=sense.key,
                    preposition=None,
                    extra_assertions=(),
                ),
                versions=card.versions.model_copy(update={"analyzer": library.version, "checker": CHECKER}),
                library=library,
            )
            library_state = analysis.state
            constraints = tuple(dict.fromkeys(e for check in analysis.checks for e in check.evidence))
        except ValueError:
            library_state = "unsupported_library_task"
    stages, checks = [], []
    for assertion, rule_check in zip(card.claims.assertions, independent, strict=True):
        evidence = tuple(dict.fromkeys((*rule_check.evidence, *constraints)))
        envelope = check_envelope(card.binding, card.versions, "rule", (assertion,), reference_constraints=evidence)
        stages.append(_stage(root, state, card, "analyze", envelope))
        check_result, objections = rule_check.result, rule_check.objections
        if cltk_mode and blocking:
            check_result = "unresolved"
            objections = tuple(dict.fromkeys((*objections, *(f"cltk_{c.outcome}: {c.reason}" for c in blocking))))
        elif library_state == "unavailable":
            check_result, objections = "unresolved", ("processing_unavailable",)
        elif check_result == "pass" and library_state == "contradiction":
            check_result, objections = "fail", ("library_contradiction",)
        checks.append(
            Check(
                id=assertion.id,
                assertion_ids=(assertion.id,),
                method="rule",
                version=card.versions.checker,
                result=check_result,
                evidence=evidence,
                alternatives=(),
                objections=objections,
                input_sha256=digest(envelope),
            )
        )
    result = Analysis(
        format="latinitas-grammar-analysis",
        version=1,
        binding=card.binding,
        versions=card.versions,
        assertions=card.claims.assertions,
        checks=tuple(checks),
        stage_ids=tuple(stages),
    )
    card.analysis_path.parent.mkdir(exist_ok=True, mode=0o700)
    # Independent analyses still pass through the full public decision reader.
    if not cltk_mode and card.analysis_path.exists() and not metadata_path.exists():
        old = Analysis.read_json(card.analysis_path.read_bytes())
        if old.binding == card.binding and old.versions == card.versions and old.assertions == card.claims.assertions:
            for stage_id in old.stage_ids:
                stage = load_stage(root, stage_id)
                if stage.binding != card.binding or stage.versions != card.versions:
                    raise ValueError("stale analysis stage context")
                stage_artifact(root, stage)
            result = old
    _atomic(card.analysis_path, canonical(result))
    outcome: dict[str, object] = {
        "analysis": str(card.analysis_path),
        "library": library_state,
        "coverage_limit": COVERAGE,
    }
    if library_state == "unavailable":
        outcome.update(state="failed", reason="processing_unavailable")
    metadata_path.parent.mkdir(exist_ok=True, mode=0o700)
    _atomic(
        metadata_path,
        canonical(
            {
                "context": context,
                "analysis_digest": hashlib.sha256(card.analysis_path.read_bytes()).hexdigest(),
                "outcome": outcome,
            }
        ),
    )
    return outcome


def _summary(
    root: Path,
    state: AnyExecution,
    source: Source,
    profile: PipelineProfile,
    name: StageName,
    rows: list[dict[str, object]],
    *,
    card: Rendered | None = None,
    prerequisites: tuple[str, ...] = (),
) -> str:
    binding = card.binding if card else Binding.model_validate(source.data.binding)
    # Run-level records span cards of several protocols; each per-card stage carries its own.
    versions = card.versions if card else _versions(profile, None)
    envelope = {
        "effective_profile": profile,
        "outcomes": [{key: value for key, value in row.items() if key != "reuse"} for row in rows],
        "prerequisite_output_sha256s": tuple(load_stage(root, p).output_sha256 for p in prerequisites),
    }
    identity = digest({"stage": name, "binding": binding, "versions": versions, "envelope": envelope})
    failure = next((r for r in rows if r.get("state") in ("unknown", "failed", "deferred", "cancelled")), None)
    if failure is not None:
        status = cast(Literal["unknown", "failed", "deferred", "cancelled"], failure["state"])
        save_stage_record(
            root,
            Stage(
                run_id=state.run_id,
                stage_id=identity,
                stage=name,
                binding=binding,
                versions=versions,
                prerequisite_ids=prerequisites,
                state=status,
                input_sha256=digest(envelope),
                output_sha256=None,
                artifact=None,
                call_ids=tuple(str(r["call_id"]) for r in rows if r.get("call_id")),
                reason=str(failure.get("reason", status)),
                started_at=None,
                finished_at=None,
            ),
        )
    else:
        save_stage(
            root,
            run_id=state.run_id,
            stage_id=identity,
            stage=name,
            binding=binding,
            versions=versions,
            envelope=envelope,
            prerequisite_ids=prerequisites,
        )
    return identity


def _card_key(card: Rendered, name: StageName) -> str:
    return name + "/" + digest((card.claims.note_id, card.claims.card_key))


def _model_envelope(
    root: Path, card: Rendered, role: Role, *, max_output_tokens: int | None = None
) -> dict[str, object]:
    saved = load_run(root)
    profile = saved.profile
    if max_output_tokens is not None:
        profile = profile.model_copy(
            update={"processing": profile.processing.model_copy(update={"max_output_tokens": max_output_tokens})}
        )
    source = load_source(Path(saved.profile_path), profile)
    if profile.version == 4:
        return _adaptive_envelope(root, card, source, profile, role)
    built = _task(card, source, profile, _analysis(load_execution(root)))
    if built is None:
        raise ValueError("rule-only card has no model invocation")
    task, scope = built
    provider = _provider(root, load_execution(root), profile)
    result = provider.completed(role, task, scope)
    if result is None or result.answer is None:
        raise ValueError("missing successful proposal-free invocation")
    envelope: dict[str, object] = {"task": task, "result": result.answer, "call_id": result.call_id}
    if role == "proposal":
        return envelope
    proposal = provider.completed("proposal", task, scope)
    if proposal is None or proposal.answer is None:
        raise ValueError("missing successful proposal-free invocations")
    calls = {call.call_id: call for call in provider.calls()}
    assert proposal.call_id is not None and result.call_id is not None
    envelope["semantic_comparison"] = compare_source_answers(
        source, card, task, proposal.answer, result.answer, calls[proposal.call_id], calls[result.call_id]
    )
    return envelope


def _adaptive_stages(root: Path, card: Rendered, source: Source, profile: PipelineProfile) -> CardStages:
    """The card's stored root with its current graph and scope; never re-analyzed or re-prepared here."""
    analysis = _analysis(load_execution(root))
    assert analysis is not None
    graph = adaptive_graphs(profile, analysis)[card.recipe]
    if graph is None or not graph.stages:
        raise ValueError("card has no adaptive model stage")
    return CardStages(
        stored_root(root, card), graph, tuple(dict.fromkeys(_sources(card, source, profile)[1])), card_key(card)
    )


def _adaptive_envelope(
    root: Path, card: Rendered, source: Source, profile: PipelineProfile, role: Role
) -> dict[str, object]:
    stages = _adaptive_stages(root, card, source, profile)
    provider = _provider(root, load_execution(root), profile)
    result = provider.stage_completed(role, stages.task, stages.graph, stages.scope, stages.key)
    if result is None or result.answer is None:
        raise ValueError("missing successful adaptive stage")
    envelope: dict[str, object] = {
        "task": stages.task,
        "graph": stages.graph,
        "result": result.answer,
        "call_id": result.call_id,
    }
    if role == "proposal":
        return envelope
    proposal = provider.stage_completed("proposal", stages.task, stages.graph, stages.scope, stages.key)
    if proposal is None or proposal.answer is None:
        raise ValueError("missing successful adaptive stages")
    calls = {call.call_id: call for call in provider.calls()}
    assert proposal.call_id is not None and result.call_id is not None
    semantic = compare_source_answers(
        source, card, stages.task, proposal.answer, result.answer, calls[proposal.call_id], calls[result.call_id]
    )
    envelope["semantic_comparison"] = semantic
    envelope["adaptive_comparison"] = comparison_proof(root, provider, stages, str(semantic["relation"]))
    return envelope


def read_source_comparison(root: Path, card: Rendered) -> dict[str, object] | None:
    """Rebuild a persisted proof from current sources and actual saved calls."""
    if card.versions.proposal_prompt is None or card.versions.counter_prompt is None:
        return None
    path = root / "stage-index.json"
    if not path.exists():
        return None
    index = decode_json(path.read_bytes())
    if not isinstance(index, dict):
        raise ValueError("stage index must be an object")
    identity = _prerequisite(root, index, card, "counter_check")
    if identity is None:
        return None
    wrapper_stage = load_stage(root, identity)
    wrapper = cast(dict[str, object], stage_artifact(root, wrapper_stage))
    for row in cast(list[dict[str, object]], wrapper.get("outcomes", [])):
        stage_id = row.get("stage_id")
        if not isinstance(stage_id, str):
            continue
        if stage_id not in wrapper_stage.prerequisite_ids:
            raise ValueError("uncommitted model outcome reference")
        model_stage = load_stage(root, stage_id)
        envelope = stage_artifact(root, model_stage)
        expected = _model_envelope(root, card, "counter_check")
        if model_stage.stage != "counter_check" or canonical(envelope) != canonical(expected):
            raise ValueError("source comparison proof mismatch")
        return cast(dict[str, object], expected["semantic_comparison"])
    # LLM-off stages have no model artifact and supply no semantic proof.
    return None


def read_acceptance_model_checks(
    root: Path, binding: Binding, versions: Versions, assertions: tuple[Assertion, ...]
) -> tuple[tuple[Check, ...], tuple[str, ...]]:
    """Reconstruct the complete original card and both actual invocations.

    The original blind check covers exactly the task's requested assertions and
    cannot be projected to a subset of them.
    Returning verified records does not make unresolved siblings eligible and
    does not change the diagnostic artifact's lack of acceptance authority.
    """
    if versions.proposal_prompt is None or versions.counter_prompt is None:
        return (), ()
    saved = load_run(root)
    cards, _ = current_cards(Path(saved.profile_path), saved.profile, saved.objectives, root)
    matches = [
        card
        for card in cards
        if card.binding == binding and card.versions == versions and card.claims.assertions == assertions
    ]
    if len(matches) != 1:
        raise ValueError("model evidence requires the complete current card")
    card = matches[0]
    proof = read_source_comparison(root, card)
    if proof is None:
        return (), ()
    comparisons = cast(list[dict[str, object]], proof["comparisons"])
    checks = tuple(
        Check.read_json(canonical(check)) for check in (proof["blind_check"], *(c["check"] for c in comparisons))
    )
    index = cast(dict[str, str], decode_json((root / "stage-index.json").read_bytes()))
    return checks, (index[_card_key(card, "counter_check")],)


def _prerequisite(root: Path, index: dict[str, JsonValue], card: Rendered, name: StageName) -> str | None:
    identity = index.get(_card_key(card, name))
    if not isinstance(identity, str):
        return None
    stage = load_stage(root, identity)
    if stage.stage != name:
        raise ValueError("indexed prerequisite stage type mismatch")
    if stage.state != "succeeded" or stage.binding != card.binding or stage.versions != card.versions:
        return None
    reusable_stage(root, identity, binding=card.binding, versions=card.versions, input_sha256=stage.input_sha256)
    # Wrapper integrity alone does not validate the mutable analysis files it
    # commits. Follow ancestors even when their IDs left the current index.
    capacity = load_run(root).profile.processing.max_output_tokens
    stale = False
    pending, visited = [(stage, capacity)], set[str]()
    while pending:
        current, historical_capacity = pending.pop()
        if current.stage_id in visited:
            continue
        visited.add(current.stage_id)
        envelope = cast(dict[str, object], stage_artifact(root, current))
        if current.stage in ("propose", "counter_check"):
            if set(envelope) == {"effective_profile", "outcomes", "prerequisite_output_sha256s"}:
                historical_capacity = PipelineProfile.read_json(
                    canonical(envelope["effective_profile"])
                ).processing.max_output_tokens
                stale |= historical_capacity != capacity
                for outcome in cast(list[dict[str, object]], envelope["outcomes"]):
                    if "stage_id" in outcome and outcome["stage_id"] not in current.prerequisite_ids:
                        raise ValueError("uncommitted model outcome reference")
            else:
                role: Role = "proposal" if current.stage == "propose" else "counter_check"
                if canonical(envelope) != canonical(
                    _model_envelope(root, card, role, max_output_tokens=historical_capacity)
                ):
                    raise ValueError("source comparison or model stage proof mismatch")
        for row in cast(list[dict[str, object]], envelope.get("outcomes", [])):
            if "analysis" not in row:
                continue
            data = Path(str(row["analysis"])).read_bytes()
            if hashlib.sha256(data).hexdigest() != row["analysis_sha256"]:
                raise ValueError("analysis prerequisite digest mismatch")
            analysis = Analysis.read_json(data)
            assertions = {a.id: a for a in analysis.assertions}
            if (
                analysis.binding != card.binding
                or analysis.versions != card.versions
                or any(assertions.get(a.id) != a for a in card.claims.assertions)
            ):
                raise ValueError("stale analysis prerequisite")
            # Independent proofs retain their own run identities; they are
            # separately validated roots, not foreign orchestration children.
            for proof_id in analysis.stage_ids:
                proof = load_stage(root, proof_id)
                reusable_stage(
                    root, proof_id, binding=card.binding, versions=card.versions, input_sha256=proof.input_sha256
                )
        pending.extend((load_stage(root, p), historical_capacity) for p in current.prerequisite_ids)
    return None if stale else identity


def cancel(root: Path) -> dict[str, object]:
    state = load_execution(root)
    _atomic(root / "cancelled", b"cancelled\n")
    return {"run_id": state.run_id, "status": "cancelled", "applied_to_anki": False}


def execute(
    root: Path,
    *,
    profile_path: Path | None = None,
    only: StageName | None = None,
    permission_path: Path | None = None,
    offline: bool = False,
    local_only: bool = False,
    continue_cancelled: bool = False,
    retry_unknown: bool = False,
    confirm_duplicate_billing: bool = False,
    disclose: Callable[[str], None] | None = None,
    reconcile_receipt: str | None = None,
) -> dict[str, object]:
    with run_lock(root):
        state = load_execution(root)
        saved = load_run(root)
        path = profile_path or Path(saved.profile_path)
        profile = load_pipeline_profile(path) if profile_path else saved.profile
        custody_path = root / "accounting-custody.json"
        original_accounting = decode_json(custody_path.read_bytes()) if custody_path.exists() else None
        if canonical(profile.accounting) != canonical(original_accounting):
            raise ValueError("accounting mode/purpose is immutable for a run; use its original profile")
        if isinstance(state, ExecutionV2):
            if profile.version not in (3, 4):
                raise ValueError("execution v2 requires its original profile version 3 or 4")
            analysis_configuration(root, state)
        elif any(
            _has_v2_evidence(p)
            for pattern in ("stages/*.json", "analyses/*.json", "artifacts/*.json", "decisions/*/*.json")
            for p in root.glob(pattern)
        ):
            # Only execution v2 writes these; a v1 record cannot re-analyze and overwrite them.
            raise ValueError("execution v1 record conflicts with retained execution-v2 analyses")
        if retry_unknown and profile.version == 4:
            # v4 stages never re-dispatch an unknown call; reconciliation is the only way out.
            raise ValueError("--retry-unknown is not available for profile v4; reconcile the unknown call")
        source = load_source(path, profile)
        cards, skipped = current_cards(path, profile, saved.objectives, root)
        if only in (None, "export"):
            # A run that must not export is refused before this command writes anything.
            check_export(open_run(root, path), cards, source)
        provider = _provider(root, state, profile)
        offline = offline or state.offline
        local_only = local_only or state.local_only
        if local_only and any(e and e.locality != "local" for e in provider.endpoints.values()):
            raise ValueError("local_only requires all endpoints and upstream processing to be local")
        # Invocation restrictions can only narrow this run. Start a new run to
        # relax them; neither profile replacement nor a hosted grant does so.
        if (offline, local_only) != (state.offline, state.local_only):
            state = state.model_copy(update={"offline": offline, "local_only": local_only})
            _atomic(root / "execution.json", canonical(state))
        permission = HostedPermission.read_json(permission_path.read_bytes()) if permission_path else None
        if permission is not None:
            if permission.run_id != state.run_id:
                raise ValueError("hosted permission belongs to another run")
            _immutable(root / "permissions" / (permission.permission_id + ".json"), canonical(permission))
        if profile_path:
            _atomic(
                root / "run.json",
                canonical(saved.model_copy(update={"profile_path": str(path.resolve()), "profile": profile})),
            )
        cancellation = Cancellation(root)
        if continue_cancelled:
            cancellation.path.unlink(missing_ok=True)
        report: dict[str, object] = {
            "run_id": state.run_id,
            "effective_profile": profile.model_dump(mode="json"),
            "status": "cancelled" if cancellation.is_set() else "completed",
            "coverage_limit": COVERAGE,
            "applied_to_anki": False,
            "skipped": skipped,
            "network_policy": {"offline": offline, "local_only": local_only},
        }
        if not cancellation.is_set() and any(s["reason"] == "processing_limit" for s in skipped):
            report["status"] = "deferred"
        outcomes: dict[str, list[dict[str, object]]] = {}
        index_path = root / "stage-index.json"
        index = decode_json(index_path.read_bytes()) if index_path.exists() else {}
        if not isinstance(index, dict):
            raise ValueError("invalid stage index")
        invalid_stages: dict[str, str] = {}
        for key, identity in index.items():
            try:
                stage = load_stage(root, str(identity))
                if stage.state == "succeeded":
                    stage_artifact(root, stage)
            except (OSError, ValueError, KeyError, TypeError) as error:
                invalid_stages[key] = str(error)
        report["invalid_stages"] = [
            {"index_key": key, "stage_id": index[key], "state": "failed", "detail": detail}
            for key, detail in invalid_stages.items()
        ]
        if invalid_stages and not cancellation.is_set():
            report["status"] = "failed"
        llm_off = offline or not any(provider.endpoints.values())
        disclosures: list[object] = []
        tasks: dict[tuple[str, str], tuple[Task, tuple[Scope, ...]]] = {}
        plans: dict[tuple[str, str], CardStages | str] = {}
        if not llm_off and profile.version == 4:
            # v4 never builds legacy tasks or prompts: each card is prepared or skipped before any reservation.
            assert isinstance(state, ExecutionV2)
            v2 = analyzer(root, state)
            assert isinstance(v2, CLTKAnalysisV2)
            graphs = adaptive_graphs(profile, state.analysis_configuration_sha256)
            for card in cards:
                graph = graphs[card.recipe]  # current_cards built only cards whose recipe has a graph.
                assert graph is not None
                scope = tuple(dict.fromkeys(_sources(card, source, profile)[1]))
                planned = plan(root, card, source, graph, scope, _config(profile, _analysis(state)), v2)
                if isinstance(planned, CardStages):
                    try:
                        disclosures.append(decode_json(provider.stage_disclosure(planned.task, graph, scope)))
                    except ChainStop as stop:
                        # A body over the byte cap, an uncarriable schema or a refused hosted SDK request
                        # stops only this card, before any call.
                        planned = stop.reason
                plans[card.claims.note_id, card.claims.card_key] = planned
        elif not llm_off:
            for card in cards:
                built = _task(card, source, profile, _analysis(state))
                if built is None:
                    continue
                tasks[card.claims.note_id, card.claims.card_key] = built
                task, scope = built
                disclosures.append(decode_json(provider.disclosure(task, scope, recipe=card.recipe)))
        if not llm_off:
            disclosure_text = canonical(
                {"run_id": state.run_id, "config_sha256": _config(profile, _analysis(state)), "tasks": disclosures}
            ).decode()
            _atomic(root / "disclosure.json", disclosure_text.encode())
            if disclose:
                disclose(disclosure_text)
        status_rank = {"completed": 0, "succeeded": 0, "deferred": 1, "failed": 2, "unknown": 3, "cancelled": 4}
        for name in (only,) if only else STAGES:
            if cancellation.is_set():
                report["status"] = "cancelled"
                break
            rows: list[dict[str, object]] = []
            children: list[str] = []
            if name in ("ingest", "analyze", "propose", "counter_check"):
                for card in cards:
                    if cancellation.is_set():
                        report["status"] = "cancelled"
                        break
                    required = PREREQUISITES.get(name)
                    problem = None
                    invalid_current = False
                    reuse = "not_processed"
                    try:
                        _prerequisite(root, index, card, name)
                    except (OSError, ValueError, KeyError, TypeError) as error:
                        invalid_current, problem = True, str(error)
                    previous = None
                    if problem is None:
                        try:
                            previous = _prerequisite(root, index, card, required) if required else None
                        except (OSError, ValueError, KeyError, TypeError) as error:
                            problem = str(error)
                    if problem is not None:
                        row: dict[str, object] = {
                            "state": "failed",
                            "reason": "prerequisite_artifact_invalid",
                            "detail": problem,
                        }
                    elif required and previous is None and not (name in ("propose", "counter_check") and llm_off):
                        row = {
                            "state": "deferred",
                            "reason": "prerequisite_" + required + "_incomplete",
                        }
                    elif name == "ingest":
                        row = {"stage_id": _stage(root, state, card, name, {"binding": card.binding})}
                    elif name == "analyze":
                        row = _analyze(root, state, card, source)
                        reuse = "reused" if row.pop("_reused", False) else "processed"
                        row["analysis_sha256"] = hashlib.sha256(card.analysis_path.read_bytes()).hexdigest()
                    elif llm_off:
                        row = {"state": "not_requested", "reason": "LLM-off"}
                    elif profile.version == 4:
                        planned = plans[card.claims.note_id, card.claims.card_key]
                        if isinstance(planned, str):
                            row = {"state": "not_requested", "reason": planned}
                        else:
                            row, reuse = _adaptive_row(
                                root, state, card, provider, planned, name, permission, cancellation, profile
                            )
                    elif (card.claims.note_id, card.claims.card_key) not in tasks:
                        row = {"state": "not_requested", "reason": "rule_only_no_model_additions"}
                    else:
                        task, scope = tasks[card.claims.note_id, card.claims.card_key]
                        role: Role = "proposal" if name == "propose" else "counter_check"
                        endpoint = provider.endpoints[role]
                        credential = (
                            os.environ.get(endpoint.credential_ref) if endpoint and endpoint.credential_ref else None
                        )
                        proposal = provider.completed("proposal", task, scope) if role == "counter_check" else None
                        completed = provider.completed(role, task, scope)
                        if role == "counter_check" and proposal is None:
                            row = {"state": "deferred", "reason": "prerequisite_proposal_incomplete"}
                        elif completed is None and endpoint and endpoint.credential_ref and not credential:
                            row = {"state": "deferred", "reason": "missing_runtime_credential"}
                        else:
                            assert endpoint is not None
                            context = RequestContext(endpoint=endpoint, task=task, recipe=card.recipe, scope=scope)
                            _immutable(root / "request-contexts" / (digest(context) + ".json"), canonical(context))
                            bound = None if profile.accounting else input_token_bound(endpoint)
                            prior_calls = {call.call_id for call in provider.calls()}
                            result = completed or provider.request(
                                role,
                                task,
                                recipe=card.recipe,
                                scope=scope,
                                prompt_version=prompt_versions(task)[role],
                                transport=HTTPTransport(credential),
                                token_bound=bound,
                                permission=permission,
                                cancel=cancellation,
                                retry_unknown=retry_unknown,
                                duplicate_warning_confirmed=confirm_duplicate_billing,
                            )
                            row = asdict(result)
                            dispatched = any(
                                call.call_id not in prior_calls and call.reason != "not_dispatched"
                                for call in provider.calls()
                            )
                            reuse = "reused" if completed else "processed" if dispatched else "not_processed"
                            if result.answer is not None:
                                row["reason"] = "transport_only_not_acceptance"
                                envelope = _model_envelope(root, card, role)
                                if role == "counter_check":
                                    proof = cast(dict[str, object], envelope["semantic_comparison"])
                                    row["semantic_comparison"] = proof["relation"]
                                row["stage_id"] = _stage(
                                    root,
                                    state,
                                    card,
                                    name,
                                    envelope,
                                )
                                if role == "counter_check":
                                    row["authority"] = "transport_only_not_acceptance"
                                    assert proposal is not None and proposal.answer is not None
                                    row["comparison"] = asdict(compare_answers(proposal.answer, result.answer))
                    prerequisites: tuple[str, ...] = (previous,) if previous else ()
                    if isinstance(row.get("stage_id"), str):
                        prerequisites += (str(row["stage_id"]),)
                    execution_stage = _summary(
                        root,
                        state,
                        source,
                        profile,
                        name,
                        [row],
                        card=card,
                        prerequisites=prerequisites,
                    )
                    # Retain the damaged commitment: replay cannot replace it
                    # with a failure wrapper and then treat the branch as fresh.
                    if not invalid_current:
                        index[_card_key(card, name)] = execution_stage
                    if load_stage(root, execution_stage).state == "succeeded":
                        children.append(execution_stage)
                    # Persist per-card progress before processing another card.
                    _atomic(index_path, canonical(index))
                    rows.append(
                        {
                            "note_id": card.claims.note_id,
                            "card_key": card.claims.card_key,
                            **row,
                            "execution_stage_id": execution_stage,
                            **({"reuse": reuse} if name != "ingest" else {}),
                        }
                    )
            elif name == "decide":
                rows = [_decide(root, None)]
                if rows[0]["analysis_errors"]:
                    rows[0].update(state="failed", reason="analysis_processing_failed")
            elif name in ("select", "render"):
                rows = [preview(root)]
            elif name == "export":
                if cancellation.is_set():
                    report["status"] = "cancelled"
                    break
                if profile.accounting and profile.accounting.purpose != "runtime":
                    rows = [{"state": "not_requested", "reason": "isolated_artifact_not_learning_export"}]
                else:
                    output = Path(state.output) / ("cards-" + digest(preview(root)) + ".csv")
                    exported = _export(root, output, None, None, None, reconcile_receipt, resume=only is None)
                    report["file_export"] = exported
                    rows = [exported]
            outcomes[name] = rows
            # Decision/selection/export validate their independent proof and
            # eligibility stores directly, so unrelated provider failures do
            # not bar valid human/library-supported cards.
            if name not in invalid_stages:
                index[name] = _summary(root, state, source, profile, name, rows, prerequisites=tuple(children))
            _atomic(index_path, canonical(index))
            for row in rows:
                status = str(row.get("state", "completed"))
                if status_rank.get(status, 0) > status_rank.get(str(report["status"]), 0):
                    report["status"] = status
        report["stages"] = outcomes
        report["stage_ids"] = index
        report["disclosure"] = disclosures
        report["provider_calls"] = [c.model_dump(mode="json") for c in provider.calls()]
        if provider.campaign:
            with provider.campaign.lock():
                report["accounting_provenance"] = provider.campaign.load().model_dump(mode="json")
            report["actual_plan_deduction"] = "unknown; reported usage is not a billing receipt"
        if only in ("select", "render"):
            report.update(preview(root))
        report = build_report(
            root,
            report,
            hashlib.sha256(permission_path.read_bytes()).hexdigest() if permission_path else None,
            permission,
        )
        secrets = tuple(
            value
            for endpoint in provider.endpoints.values()
            if endpoint and endpoint.credential_ref
            if (value := os.environ.get(endpoint.credential_ref))
        )
        try:
            report = safe_snapshot(report, secrets)
        except (ValueError, TypeError):
            raise ValueError("pipeline_report_redaction_or_validation_failed") from None
        # Both views come from this one validated snapshot; each file is replaced atomically,
        # the pair is not, so a reader compares review.md's recorded digest with report.json.
        data, output = canonical(report), Path(state.output)
        review = render(report, hashlib.sha256(data).hexdigest()).encode()
        _atomic(output / "report.json", data)
        _atomic(output / "review.md", review)
        return {**cast(dict[str, object], decode_json(data)), "review": pair_state(output, data)}


def _adaptive_row(
    root: Path,
    state: AnyExecution,
    card: Rendered,
    provider: ProviderRun,
    stages: CardStages,
    name: StageName,
    permission: HostedPermission | None,
    cancellation: Event,
    profile: PipelineProfile,
) -> tuple[dict[str, object], str]:
    """One v4 stage row: reuse an exact completed stage or dispatch it; the counter-check needs the proposal."""
    role: Role = "proposal" if name == "propose" else "counter_check"
    endpoint = provider.endpoints[role]
    assert endpoint is not None
    credential = os.environ.get(endpoint.credential_ref) if endpoint.credential_ref else None
    completed = provider.stage_completed(role, stages.task, stages.graph, stages.scope, stages.key)
    proposal = None
    if role == "counter_check":
        proposal = provider.stage_completed("proposal", stages.task, stages.graph, stages.scope, stages.key)
        if proposal is None:
            return {"state": "deferred", "reason": "prerequisite_proposal_incomplete"}, "not_processed"
    if completed is None and endpoint.credential_ref and not credential:
        return {"state": "deferred", "reason": "missing_runtime_credential"}, "not_processed"
    context = RequestContext(endpoint=endpoint, task=stages.task, recipe=card.recipe, scope=stages.scope)
    _immutable(root / "request-contexts" / (digest(context) + ".json"), canonical(context))
    prior = {call.call_id for call in provider.calls()}
    result = completed or provider.stage(
        role,
        stages.task,
        stages.graph,
        card_key=stages.key,
        scope=stages.scope,
        transport=HTTPTransport(credential),
        token_bound=None if profile.accounting else input_token_bound(endpoint),
        permission=permission,
        cancel=cancellation,
    )
    row = asdict(result)
    dispatched = any(c.call_id not in prior and c.reason != "not_dispatched" for c in provider.calls())
    reuse = "reused" if completed else "processed" if dispatched else "not_processed"
    if result.answer is not None:
        row["reason"] = "transport_only_not_acceptance"
        envelope = _model_envelope(root, card, role)
        if role == "counter_check":
            assert proposal is not None and proposal.answer is not None
            row["semantic_comparison"] = cast(dict[str, object], envelope["semantic_comparison"])["relation"]
            row["authority"] = "transport_only_not_acceptance"
            row["comparison"] = asdict(compare_answers(proposal.answer, result.answer))
        row["stage_id"] = _stage(root, state, card, name, envelope)
    return row, reuse


def input_token_bound(endpoint: Endpoint) -> Callable[[bytes], int] | None:
    """No installed adapter qualifies complete service-side input accounting.

    Compatible model labels do not establish tokenizer/framing bounds. New
    dispatch fails closed; controlled engineering tests inject their own bound.
    Completed exact calls remain reusable without this dispatch prerequisite.
    """
    return None


def reconcile_call(
    root: Path,
    call_id: str,
    *,
    response: Path | None,
    abandon: bool,
    request_sha256: str | None,
    provider_request_id: str | None,
) -> dict[str, object]:
    with run_lock(root):
        state, saved = load_execution(root), load_run(root)
        provider = _provider(root, state, saved.profile)
        if abandon:
            if response is not None:
                raise ValueError("choose response retrieval or abandonment, not both")
            provider.abandon(call_id)
            return {
                "call_id": call_id,
                "state": "abandoned",
                "warning": "reservation retained; retry may duplicate billing",
            }
        if response is None or request_sha256 is None or provider_request_id is None:
            raise ValueError("response, original request digest and provider request ID are required")
        call = next((c for c in provider.calls() if c.call_id == call_id), None)
        if call is None:
            raise ValueError("unknown call ID")
        for path in (root / "request-contexts").glob("*.json"):
            context = RequestContext.read_json(path.read_bytes())
            if path.stem != digest(context):
                raise ValueError("request context digest mismatch")
            if digest(context.endpoint) == call.endpoint_sha256:
                try:
                    result = provider.reconcile(
                        call_id,
                        endpoint=context.endpoint,
                        task=context.task,
                        request_sha256=request_sha256,
                        provider_request_id=provider_request_id,
                        response=response.read_bytes(),
                        credential=os.environ.get(context.endpoint.credential_ref)
                        if context.endpoint.credential_ref
                        else None,
                    )
                except ValueError as error:
                    if str(error) == "reconciliation task mismatch":
                        continue
                    raise
                return cast(dict[str, object], decode_json(canonical(asdict(result))))
        raise ValueError("original request context is unavailable")


def report(root: Path) -> dict[str, object]:
    try:
        output = Path(load_execution(root).output)
        data = (output / "report.json").read_bytes()
        return {**safe_snapshot(decode_json(data)), "review": pair_state(output, data)}
    except (OSError, ValueError, TypeError):
        # Validation errors can quote corrupted records or credential-bearing
        # exception text. The report command must not print those raw inputs.
        raise ValueError("pipeline_report_unavailable_or_invalid") from None
