"""Finite CLTK comparison contracts; no optional runtime imports."""

import json
import subprocess
import sys
from hashlib import md5
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from latinitas_cards import cltk_library
from latinitas_cards.acceptance_records import canonical
from latinitas_cards.cltk_library import (
    BoundComparison,
    CLTKLatinLibrary,
    ComparedReading,
    Token,
    WorkerResult,
    compare_readings,
    lemma_key,
    mapped_reading,
)
from latinitas_cards.cltk_worker import preflight
from latinitas_cards.latin_library import ProcessingUnavailable
from latinitas_cards.phrase_inputs import Features


@pytest.mark.parametrize(
    ("lemma", "pos", "features", "expected"),
    [
        ("AMO", "verb", Features(person="2", number="singular"), "compatible"),
        ("amō", "verb", Features(number="singular"), "unknown"),
        ("amō", "verb", Features(person="3", number="singular"), "incompatible"),
        ("amō", "noun", Features(person="2", number="singular"), "incompatible"),
        ("laudō", "verb", Features(person="2", number="singular"), "incompatible"),
        ("", "verb", Features(person="2", number="singular"), "unknown"),
    ],
)
def test_comparison(lemma: str, pos: str, features: Features, expected: str) -> None:
    supplied = ComparedReading(lemma="amō", pos="verb", features=Features(person="2", number="singular"))
    observed = ComparedReading(lemma=lemma, pos=pos, features=features)
    assert compare_readings((supplied,), (observed,)) == expected
    assert lemma_key("VĪĀS") == lemma_key("viās") == "vias"
    assert lemma_key("māter") != lemma_key("matera")


def test_attested_syncretism_does_not_make_model_exhaustive(monkeypatch: pytest.MonkeyPatch) -> None:
    genitive = ComparedReading(lemma="porta", pos="noun", features=Features(case="genitive", number="singular"))
    dative = genitive.model_copy(update={"features": Features(case="dative", number="singular")})
    result = WorkerResult(
        normalized="portae",
        tokens=(Token(text="portae", start=0, end=6, lemma="porta", upos="NOUN", feats="Case=Dat|Number=Sing"),),
        models=(),
        error=None,
        network_attempts=0,
    )
    monkeypatch.setattr(CLTKLatinLibrary, "_load", lambda self, text: result)
    library = CLTKLatinLibrary(None)
    assert library.compare("portae", (genitive, dative)).outcome == "incompatible"
    bound = library.compare("portae", (genitive,), attested=(dative,))
    assert bound.outcome == "compatible" and bound.supplied == (genitive,) and bound.attested == (dative,)
    assert not library.ambiguity_complete


@pytest.mark.parametrize("feats,expected", [("Number=Dual", "incompatible"), ("Number=Sing,Plur", "compatible")])
def test_known_ud_features_are_not_missing(feats: str, expected: str) -> None:
    supplied = ComparedReading(lemma="porta", pos="noun", features=Features(number="plural"))
    token = Token(text="portae", start=0, end=6, lemma="porta", upos="NOUN", feats=feats)
    assert compare_readings((supplied,), (mapped_reading(token),)) == expected


def test_absent_resources_are_actionable_and_no_optional_imports(tmp_path: Path) -> None:
    library = CLTKLatinLibrary(tmp_path / "missing")
    with pytest.raises(ProcessingUnavailable, match="CLTK|resources"):
        library.analyze("amās")
    try:
        version("cltk")
        version("stanza")
    except PackageNotFoundError:
        bound = library.compare("amās", ())
        assert bound.cltk == "absent" and bound.backend_version == "absent"
        assert bound.outcome == "unavailable" and "install the locked CPU annotate extra" in bound.reason


@pytest.mark.parametrize("control", ["aligned", "normalized", "offset", "empty", "network", "error", "changed"])
def test_bound_adapter_checks_worker_receipts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, control: str) -> None:
    resources = tmp_path / "models"
    (resources / "la").mkdir(parents=True)
    (resources / "resources.json").write_text("{}")
    model = resources / "la" / "depparse.pt"
    model.write_bytes(b"synthetic-model")
    monkeypatch.setattr(cltk_library, "version", lambda name: "2.5.1" if name == "cltk" else "1.15.0")
    library = CLTKLatinLibrary(resources)
    reading = ComparedReading(lemma="amō", pos="verb", features=Features(person="2"))
    token = Token(text="amās", start=0, end=4, lemma="amo", upos="VERB", feats="Person=2")

    def worker(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        assert kwargs["env"]["STANZA_RESOURCES_DIR"] == str(resources)
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert "OPENAI_API_KEY" not in kwargs["env"]
        assert json.loads(kwargs["input"])["text"] == "amās"
        if control == "changed":
            model.write_bytes(b"changed-resource")
        result = WorkerResult(
            normalized="amas" if control == "normalized" else "amās",
            tokens=()
            if control == "empty"
            else (token.model_copy(update={"start": 1}) if control == "offset" else token,),
            models=("la/depparse.pt",),
            error="missing dependency" if control == "error" else None,
            network_attempts=1 if control == "network" else 0,
        )
        return subprocess.CompletedProcess(command, 0, canonical(result))

    monkeypatch.setattr(subprocess, "run", worker)
    bound = library.compare("amās", (reading,))
    assert bound.outcome == ("compatible" if control == "aligned" else "unavailable")
    assert bound.exact == "amās" and bound.resources == library.fingerprint
    if control == "normalized":
        assert bound.normalized == "amas" and bound.tokens == (token,)
    assert BoundComparison.read_json(canonical(bound)) == bound
    bad = json.loads(canonical(bound))
    bad["version"] = 2
    with pytest.raises(ValueError):
        BoundComparison.read_json(canonical(bad))


def test_cache_binds_exact_text_resources_and_instance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cltk_library, "version", lambda name: "2.5.1" if name == "cltk" else "1.15.0")
    calls = []

    def worker(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        request = json.loads(kwargs["input"])
        text = request["text"]
        calls.append((text, request["resources"]))
        result = WorkerResult(
            normalized=text,
            tokens=(Token(text=text, start=0, end=len(text), lemma="via", upos="NOUN", feats="Case=Acc|Number=Plur"),),
            models=("la/depparse.pt",),
            error=None,
            network_attempts=0,
        )
        return subprocess.CompletedProcess(command, 0, canonical(result))

    monkeypatch.setattr(subprocess, "run", worker)
    reading = ComparedReading(lemma="via", pos="noun", features=Features(case="accusative", number="plural"))
    for directory in ("one", "two"):
        resources = tmp_path / directory
        (resources / "la").mkdir(parents=True)
        (resources / "resources.json").write_text("{}")
        library = CLTKLatinLibrary(resources)
        assert library.compare("viās", (reading,)).outcome == "compatible"
        assert library.compare("viās", (reading,)).outcome == "compatible"
        assert library.compare("vīās", (reading,)).outcome == "compatible"  # No quantity authority.
        (resources / "la" / "depparse.pt").write_bytes(b"changed")
        assert library.compare("viās", (reading,)).outcome == "unavailable"
    linked = tmp_path / "linked"
    (linked / "la").mkdir(parents=True)
    (linked / "shared-pos").mkdir()
    (linked / "resources.json").write_text("{}")
    (linked / "shared-pos" / "model.pt").write_bytes(b"synthetic")
    (linked / "la" / "pos").symlink_to("../shared-pos", target_is_directory=True)
    bound = CLTKLatinLibrary(linked).compare("viās", (reading,))
    assert bound.outcome == "unavailable" and "symlink" in bound.reason
    assert calls == [(text, str(tmp_path / directory)) for directory in ("one", "two") for text in ("viās", "vīās")]


@pytest.mark.parametrize("control", ["complete", "missing-depparse", "missing-dependency", "corrupt", "outside-latin"])
def test_worker_preflights_every_selected_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, control: str) -> None:
    processors = ["tokenize", "pos", "lemma", "depparse"]
    selected: list[tuple[str, list[object]]] = [
        (p, []) for p in processors if not (control == "missing-depparse" and p == "depparse")
    ]
    files = [*processors, "pretrain"]
    checksum = md5(b"synthetic", usedforsecurity=False).hexdigest()
    metadata = {"la": {p: {"default": {"md5": checksum}} for p in files}}
    if control == "outside-latin":
        metadata["la"]["pos"]["../../shared-pos"] = {"md5": checksum}
        (tmp_path / "shared-pos.pt").write_bytes(b"synthetic")
    for name in files:
        path = tmp_path / "la" / name / "default.pt"
        path.parent.mkdir(parents=True)
        if not (control == "missing-dependency" and name == "pretrain"):
            path.write_bytes(b"corrupt" if control == "corrupt" and name == "depparse" else b"synthetic")
    common = SimpleNamespace(
        process_pipeline_parameters=lambda *args: ("la", str(tmp_path), None, {}),
        load_resources_json=lambda _: metadata,
        maintain_processor_list=lambda *args: selected,
        add_dependencies=lambda metadata, lang, models: [*models, ("pretrain", [])],
        flatten_processor_list=lambda models: [
            (p, "../../shared-pos" if control == "outside-latin" and p == "pos" else "default") for p, _ in models
        ],
    )
    monkeypatch.setitem(sys.modules, "stanza.resources.common", common)
    if control == "complete":
        assert preflight(tmp_path) == tuple(sorted(f"la/{p}/default.pt" for p in files))
    else:
        with pytest.raises(ValueError, match="depparse|pretrain|Latin model tree"):
            preflight(tmp_path)


def test_ud_mood_and_tense_imp_map_to_their_own_features() -> None:
    # UD uses Imp for both Mood=imperative and Tense=imperfect; Stanza returns Mood=Imp for laudānt.
    imperative = ComparedReading(lemma="laudō", pos="verb", features=Features(mood="imperative", person="2"))
    imperfect = ComparedReading(lemma="laudō", pos="verb", features=Features(tense="imperfect", person="3"))
    token = Token(text="lauda", start=0, end=5, lemma="laudo", upos="VERB", feats="Mood=Imp|Person=2|Tense=Pres")
    assert compare_readings((imperative,), (mapped_reading(token),)) == "compatible"
    past = token.model_copy(update={"feats": "Mood=Ind|Person=3|Tense=Imp"})
    assert compare_readings((imperfect,), (mapped_reading(past),)) == "compatible"
    # A value legal under another key is not mapped across keys; it stays a retained raw alternative.
    crossed = mapped_reading(token.model_copy(update={"feats": "Mood=Pres|Tense=Ind|Case=Sing|Person=2"}))
    assert crossed.features == Features(person="2")
    assert crossed.feature_values == ("case=Sing", "mood=Pres", "person=2", "tense=Ind")
