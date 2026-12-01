"""Production/check integration before T-267 enables the strict v3 profile."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from grammar_pipeline_test import call, fixture, write

from latinitas_cards import pipeline_orchestration as workflow
from latinitas_cards.acceptance_records import canonical
from latinitas_cards.cltk_library import BoundComparison, CLTKLatinLibrary, Token, WorkerResult
from latinitas_cards.pipeline_consumers import Analysis, current_cards, load_run, load_source, rule_checks


@pytest.mark.parametrize(
    "outcome,selected",
    [("compatible", False), ("unknown", False), ("incompatible", False), ("unavailable", False), ("compatible", True)],
)
def test_bound_production_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str, selected: bool) -> None:
    profile, objectives, _ = fixture(tmp_path)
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
    # Profile v3 serialization/presentation is the next task, not a legacy reader extension.
    future_run = run.model_copy(update={"profile": run.profile.model_copy(update={"version": 3})})
    monkeypatch.setattr(workflow, "load_run", lambda _: future_run)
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
from latinitas_cards.acceptance_records import canonical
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
