"""Bound production/check integration through strict serialized v3 profiles."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from grammar_pipeline_test import call, fixture, write

from latinitas_cards import pipeline_orchestration as workflow
from latinitas_cards.acceptance_records import canonical, digest
from latinitas_cards.cltk_library import BoundComparison, CLTKLatinLibrary, Token, WorkerResult
from latinitas_cards.pipeline_consumers import Analysis, current_cards, load_run, load_source, rule_checks


@pytest.mark.parametrize(
    "outcome,selected",
    [("compatible", False), ("unknown", False), ("incompatible", False), ("unavailable", False), ("compatible", True)],
)
def test_bound_production_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str, selected: bool) -> None:
    profile, objectives, _ = fixture(tmp_path)
    settings = json.loads(profile.read_bytes())
    settings["version"] = 3
    settings["processing"]["mode"] = "ordinary"
    write(profile, settings)
    raw = json.loads(objectives.read_bytes())
    raw["forms"] = [raw["forms"][0]]
    if selected:
        raw["forms"][0].update(
            entry="p",
            form="ppp",
            anchors=[],
            recipe="adjective_declension",
            target={"case": "accusative", "number": "singular", "gender": "feminine"},
        )
    write(objectives, raw)
    root = tmp_path / "run"
    call(
        "adapt",
        "--kind",
        "phrase-inputs",
        "--profile",
        str(profile),
        "--objectives",
        str(objectives),
        "--output",
        str(root),
    )
    run = load_run(root)
    cards, _ = current_cards(profile, run.profile, run.objectives, root)
    card = next(c for c in cards if c.objective.object_key == "production")
    source = load_source(profile, run.profile)
    independent = rule_checks(source, card, root)
    state = workflow.Execution(
        run_id="synthetic", ledger_config_sha256="0" * 64, output=str(tmp_path), library_resources=None, offline=True
    )
    workflow._analyze(root, state, card, source)
    (root / "analysis-contexts" / card.analysis_path.name).unlink()
    texts = []

    def analyze(self: CLTKLatinLibrary, text: str) -> WorkerResult:
        texts.append(text)
        feats = {
            "amō": "Person=1|Number=Sing|Tense=Pres|Mood=Ind|Voice=Act",
            "amāre": "Tense=Pres|Voice=Act",
            "amās": "Person=2|Number=Sing|Tense=Pres|Mood=Ind|Voice=Act",
            "amātus": "Case=Nom|Number=Sing|Gender=Masc|Tense=Perf|Voice=Pass",
            "amātam": "Case=Acc|Number=Sing|Gender=Fem|Tense=Perf|Voice=Pass",
        }[text]
        if outcome == "unknown":
            feats = ""
        return WorkerResult(
            normalized=text,
            tokens=(
                Token(
                    text=text,
                    start=0,
                    end=len(text),
                    lemma="laudo" if outcome == "incompatible" else "amo",
                    upos="VERB",
                    feats=feats,
                ),
            ),
            models=("la/pos/model.pt",),
            error="missing local model" if outcome == "unavailable" else None,
            network_attempts=0,
        )

    monkeypatch.setattr(CLTKLatinLibrary, "_load", analyze)
    result = workflow._analyze(root, state, card, source)
    assert result["library"] == outcome
    assert texts == (["amātus", "amō", "amātam"] if selected else ["amō", "amāre", "amās"])
    analysis = Analysis.read_json(card.analysis_path.read_bytes())
    assert {c.id for c in analysis.checks} == {c.id for c in independent}
    assert all(c.method == "rule" for c in analysis.checks)
    if outcome in ("compatible", "unknown"):
        assert [c.result for c in analysis.checks] == [c.result for c in independent]
    else:
        assert all(c.result == "unresolved" for c in analysis.checks)
    evidence = next(c.evidence for c in analysis.checks if c.id == "target")
    bound = [BoundComparison.read_json(e.text) for e in evidence if e.source == "bound-cltk-comparison"]
    assert [b.exact for b in bound] == texts
    assert bound[-1].outcome == outcome
    assert {b.outcome for b in bound} <= ({"compatible", "unknown"} if outcome == "unknown" else {outcome})
    assert (tmp_path / "deck.csv").read_bytes().find("amō — amāre".encode()) >= 0
    metadata: dict[str, Any] = json.loads((root / "analysis-contexts" / card.analysis_path.name).read_bytes())
    assert metadata["analysis_digest"]
    assert canonical(Analysis.read_json(canonical(analysis))) == canonical(analysis)
    if outcome == "compatible" and not selected:
        assert workflow._analyze(root, state, card, source)["_reused"] is True
        outcome = "incompatible"
        rebuilt = workflow._analyze(root, state, card, source)
        assert "_reused" not in rebuilt and rebuilt["library"] == "incompatible"
        changed = Analysis.read_json(card.analysis_path.read_bytes())
        assert all(c.result == "unresolved" for c in changed.checks)
        assert changed.checks != analysis.checks


def test_worker_denies_network_and_parent_does_not_import_optional_packages() -> None:
    script = """
import io
import json
import sys
from types import SimpleNamespace
from latinitas_cards import cltk_worker as worker
from latinitas_cards.acceptance_records import canonical, digest
from latinitas_cards.cltk_library import CLTKLatinLibrary
assert 'cltk' not in sys.modules and 'stanza' not in sys.modules
receipt = CLTKLatinLibrary(None).compare('amās', ())
assert receipt.outcome == 'unavailable' and 'CLTK' in receipt.reason
def preflight(resources):
    sys.audit('socket.getaddrinfo', 'example.com', 443, 0, 0, 0)
    return ()
worker.preflight = preflight
worker.resource_fingerprint = lambda _: 'synthetic'
sys.stdin = SimpleNamespace(buffer=io.BytesIO(canonical({
    'text': 'amās', 'resources': '.', 'fingerprint': 'synthetic'
})))
original_stdout = sys.stdout
output = io.BytesIO()
sys.stdout = SimpleNamespace(buffer=output)
worker.main()
sys.stdout = original_stdout
result = json.loads(output.getvalue())
assert result['network_attempts'] == 1 and 'PermissionError' in result['error'], result
assert 'cltk' not in sys.modules and 'stanza' not in sys.modules
print('optional imports absent; worker initialization network attempt denied and recorded')
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "optional imports absent; worker initialization network attempt denied and recorded"


def test_execution_v2_preparation_binds_configuration_and_keeps_v1_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cltk_fakes import pinned_versions, synthetic_resources
    from grammar_pipeline_test import runner
    from production_presentation_test import production_fixture

    from latinitas_cards.cli import app
    from latinitas_cards.cltk_configuration import AnalysisConfiguration

    pinned_versions(monkeypatch)
    profile, objectives = production_fixture(tmp_path)
    resources = synthetic_resources(tmp_path / "models")
    base = ["run", "--profile", str(profile), "--objectives", str(objectives), "--prepare-only", "--offline"]

    def run(name: str, *extra: str) -> Any:
        return runner.invoke(app, ["pipeline", *base, "--output", str(tmp_path / name), *extra, "--json"])

    assert run("missing").exit_code != 0 and not (tmp_path / "missing").exists()
    assert run("default", "--library-resources", str(resources)).exit_code == 0
    root = tmp_path / "default" / "run"
    execution = workflow.load_execution(root)
    configuration = AnalysisConfiguration.read_json((root / "analysis-config.json").read_bytes())
    assert isinstance(execution, workflow.ExecutionV2) and configuration.package == "default"
    assert execution.analysis_configuration_sha256 == digest(configuration)
    # A strict FILE selects its package; it must match its own preflight exactly.
    raw = json.loads(canonical(configuration))
    request = tmp_path / "perseus.json"
    request.write_bytes(canonical({**raw, "package": "perseus"}))
    assert run("stale", "--library-resources", str(resources), "--analysis-config", str(request)).exit_code != 0
    from latinitas_cards.cltk_configuration import build_configuration

    request.write_bytes(canonical(build_configuration(resources, "perseus")))
    assert run("perseus", "--library-resources", str(resources), "--analysis-config", str(request)).exit_code == 0
    perseus = workflow.load_execution(tmp_path / "perseus" / "run")
    assert isinstance(perseus, workflow.ExecutionV2)
    assert perseus.analysis_configuration_sha256 != execution.analysis_configuration_sha256
    request.write_bytes(canonical({**raw, "unexpected": True}))
    assert run("extra", "--library-resources", str(resources), "--analysis-config", str(request)).exit_code != 0
    # Tampering with the run's copy refuses resume instead of re-reading the caller's file.
    stored = root / "analysis-config.json"
    stored.write_bytes(canonical({**raw, "resources_sha256": "0" * 64}))
    resumed = runner.invoke(app, ["pipeline", "resume", "--run", str(root), "--json"])
    assert resumed.exit_code != 0 and "analysis configuration" in resumed.output
    with pytest.raises(ValueError, match="analysis configuration"):
        workflow.reconcile_call(
            root, "unknown", response=None, abandon=True, request_sha256=None, provider_request_id=None
        )
    # A downgraded record beside the run's v2 configuration is tampering, refused before
    # resume can overwrite execution-v2 analyses with the historical adapter.
    legacy = json.loads((root / "execution.json").read_bytes())
    del legacy["analysis_configuration_sha256"]
    legacy.update(version=1, library_resources=None)
    (root / "execution.json").write_bytes(canonical(legacy))
    with pytest.raises(ValueError, match="analysis configuration"):
        workflow.load_execution(root)
    downgraded = runner.invoke(app, ["pipeline", "resume", "--run", str(root), "--json"])
    assert downgraded.exit_code != 0 and "analysis configuration" in downgraded.output
    # Historical execution-v1 runs never had that file; they stay readable and are not upgraded.
    stored = stored.rename(tmp_path / "removed-analysis-config.json")
    assert type(workflow.load_execution(root)) is workflow.Execution
    legacy["analysis_configuration_sha256"] = execution.analysis_configuration_sha256
    (root / "execution.json").write_bytes(canonical(legacy))
    with pytest.raises(ValueError):
        workflow.load_execution(root)
    # Profiles v1/v2 refuse the option rather than ignoring it.
    legacy_profile, legacy_objectives, _ = fixture(tmp_path / "v1")
    base[2], base[4] = str(legacy_profile), str(legacy_objectives)
    refused = run("legacy", "--analysis-config", str(stored))
    assert refused.exit_code != 0 and "profile-v3" in refused.output


def test_execution_v2_reanalysis_reuses_identical_observations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cltk_fakes import install_v2
    from grammar_pipeline_test import runner
    from production_presentation_test import production_fixture

    from latinitas_cards.cli import app

    profile, objectives = production_fixture(tmp_path)

    def load(_: object, text: str) -> WorkerResult:
        token = Token(text=text, start=0, end=len(text), lemma="amo", upos="VERB", feats="")
        return WorkerResult(normalized=text, tokens=(token,), models=(), error=None, network_attempts=0)

    resources = install_v2(monkeypatch, tmp_path, load)
    output = tmp_path / "workflow"
    arguments = ("--profile", str(profile), "--objectives", str(objectives), "--output", str(output))
    call("run", *arguments, "--prepare-only", "--offline", *resources)
    root = output / "run"
    call("stage", "analyze", "--run", str(root))
    first = {p: p.read_bytes() for p in root.rglob("*.json") if p.parent.name in ("analyses", "analysis-contexts")}
    assert first
    # Timing, raw streams and temporary paths differ per dispatch; identical observations must not churn reviews.
    call("stage", "analyze", "--run", str(root))
    assert {p: p.read_bytes() for p in first} == first
    # Downgrading the record and removing its configuration must not let the historical
    # adapter re-analyze over retained execution-v2 evidence.
    legacy = json.loads((root / "execution.json").read_bytes())
    del legacy["analysis_configuration_sha256"]
    legacy.update(version=1, library_resources=None)
    (root / "execution.json").write_bytes(canonical(legacy))
    (root / "analysis-config.json").unlink()
    for command in (["resume", "--run", str(root)], ["stage", "analyze", "--run", str(root)]):
        refused = runner.invoke(app, ["pipeline", *command, "--json"])
        assert refused.exit_code != 0 and "retained execution-v2 analyses" in refused.output
    assert {p: p.read_bytes() for p in first} == first
    # Removing analyses, check artifacts and decisions still leaves v2 stage records.
    for path in (*root.glob("analyses/*.json"), *root.glob("artifacts/*.json"), *root.glob("decisions/*/*.json")):
        path.unlink()
    refused = runner.invoke(app, ["pipeline", "resume", "--run", str(root), "--json"])
    assert refused.exit_code != 0 and "retained execution-v2 analyses" in refused.output
    assert {p: p.read_bytes() for p in first if p.exists()} == {p: b for p, b in first.items() if p.exists()}
    assert not list(root.glob("analyses/*.json"))
