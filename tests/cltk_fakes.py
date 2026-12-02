"""Synthetic execution-v2 CLTK resources and isolated-worker results; never loads models."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from latinitas_cards import cltk_configuration
from latinitas_cards.acceptance_records import canonical, digest
from latinitas_cards.cltk_configuration import WorkerPayload, WorkerRequest
from latinitas_cards.cltk_isolation import IsolatedRun, IsolationProof
from latinitas_cards.cltk_library import Token, WorkerResult

PACKAGES = {
    name: {
        "tokenize": f"{name}_nocharlm",
        "mwt": name,
        "pos": f"{name}_nocharlm",
        "lemma": f"{name}_nocharlm",
        "depparse": f"{name}_nocharlm",
    }
    for name in ("ittb", "perseus")
}
PACKAGES["default"] = PACKAGES.pop("ittb")


def synthetic_resources(root: Path, *, perseus: bool = True) -> Path:
    """Stanza-shaped metadata: POS/depparse need pretrain, tokenize needs MWT; perseus files are optional."""
    latin: dict[str, dict[str, object]] = {"packages": {name: dict(p) for name, p in PACKAGES.items()}}
    files = {(p, m) for package in PACKAGES.values() for p, m in package.items()} | {("pretrain", "conll17")}
    for processor, model in sorted(files):
        data = f"synthetic {processor}/{model}".encode()
        entry: dict[str, object] = {"md5": hashlib.md5(data, usedforsecurity=False).hexdigest()}
        if processor in ("pos", "depparse"):
            entry["dependencies"] = [{"model": "pretrain", "package": "conll17"}]
        latin.setdefault(processor, {})[model] = entry
        if perseus or "perseus" not in model:
            path = root / "la" / processor / f"{model}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    root.mkdir(parents=True, exist_ok=True)
    (root / "resources.json").write_text(json.dumps({"la": latin}))
    return root.resolve()


def pinned_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cltk_configuration, "version", lambda name: "2.5.1" if name == "cltk" else "1.15.0")


def proof(**changes: object) -> IsolationProof:
    fields: dict[str, object] = {
        "platform": "synthetic-linux",
        "architecture": "x86_64",
        "python": "3.14.7 synthetic",
        "interpreter_sha256": "1" * 64,
        "boundary_sha256": "2" * 64,
        "established": True,
        "capabilities": (),
        "communication_attempts": (),
        "process_refusals": (),
        "inspection_qualification": None,
        "termination": None,
    }
    return IsolationProof.model_validate({**fields, **changes})


type Analyze = Callable[[str], tuple[str, tuple[Token, ...]] | str]


def token(text: str, start: int, lemma: str, upos: str, feats: str = "") -> Token:
    return Token(text=text, start=start, end=start + len(text), lemma=lemma, upos=upos, feats=feats)


class FakeRunner:
    """Answers each dispatched query; a str result is a worker error. Records every dispatch."""

    def __init__(self, analyze: Analyze, models: tuple[str, ...] | None = None, **proof_changes: object) -> None:
        self.analyze = analyze
        self.models = models
        self.calls: list[str] = []
        self.proof_changes = proof_changes

    def __call__(self, command: list[str], *, input: bytes, resources: Path, timeout: float) -> IsolatedRun:
        request = WorkerRequest.read_json(input)
        assert request.configuration_sha256 == digest(request.configuration)
        assert Path(request.resources) == resources
        self.calls.append(request.text)
        result = self.analyze(request.text)
        normalized, tokens, error = ("", (), result) if isinstance(result, str) else (result[0], result[1], None)
        payload = WorkerPayload(
            normalized=normalized,
            tokens=tokens,
            models=tuple(m.path for m in request.configuration.models) if self.models is None else self.models,
            error=error,
            configuration_sha256=request.configuration_sha256,
        )
        # Real Stanza logs carry timestamps, so raw stderr differs between otherwise identical runs.
        stderr = f"synthetic stderr {len(self.calls)}".encode()
        return IsolatedRun(canonical(payload), stderr, proof(**self.proof_changes), None)


def forge(result: Any, identity: str) -> Any:
    """Rewrite a ComparisonV2 with mutually equal but foreign resource fingerprints or loaded models."""
    from latinitas_cards.cltk_execution import ComparisonV2

    raw = json.loads(canonical(result))
    for observation in raw["observations"]:
        if identity == "resources":
            observation["resources_before"] = observation["resources_after"] = "f" * 64
        else:
            observation["worker"]["models"] = ["la/pos/forged.pt"]
    return ComparisonV2.read_json(canonical(raw))


def install_v2(monkeypatch: pytest.MonkeyPatch, root: Path, load: Callable[[Any, str], WorkerResult]) -> list[str]:
    """Route public execution-v2 runs through a FakeRunner built from a v1-style fake; returns CLI arguments."""
    from latinitas_cards import cltk_execution

    def analyze(text: str) -> tuple[str, tuple[Token, ...]] | str:
        result = load(None, text)
        return result.error or (result.normalized, result.tokens)

    pinned_versions(monkeypatch)
    monkeypatch.setattr(cltk_execution, "run_isolated", FakeRunner(analyze))
    return ["--library-resources", str(synthetic_resources(root / "models"))]
