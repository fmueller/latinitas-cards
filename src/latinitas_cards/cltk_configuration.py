"""Strict execution-v2 CLTK analysis configuration and isolated worker protocol.

The isolated worker imports this module, so it must not import the launcher.
"""

from __future__ import annotations

import hashlib
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from .acceptance_records import Hash, Record, Text, canonical, digest
from .cltk_library import CLTK_VERSION, STANZA_VERSION, Token, resource_fingerprint
from .latin_library import ProcessingUnavailable

type Package = Literal["default", "perseus"]
PROCESSORS: tuple[Literal["tokenize"], Literal["pos"], Literal["lemma"], Literal["depparse"]] = (
    "tokenize",
    "pos",
    "lemma",
    "depparse",
)
SETUP = "provision the configured package's complete local Latin models separately, then rerun offline"


class Model(Record):
    path: Text
    sha256: Hash
    manifest_md5: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
    processor: Text
    package: Text

    @model_validator(mode="after")
    def latin_path(self) -> Self:
        path = PurePosixPath(self.path)
        if path.parts[:1] != ("la",) or ".." in path.parts or path.as_posix() != self.path or path.is_absolute():
            raise ValueError("model paths must be normalized relative paths under la/")
        return self


class AnalysisConfiguration(Record):
    format: Literal["latinitas-cltk-analysis-configuration"] = "latinitas-cltk-analysis-configuration"
    version: Literal[1] = 1
    cltk: Literal["2.5.1"] = "2.5.1"
    stanza: Literal["1.15.0"] = "1.15.0"
    backend: Literal["stanza"] = "stanza"
    language: Literal["lati1261"] = "lati1261"
    cpu: Literal[True] = True
    package: Package
    processors: tuple[Literal["tokenize"], Literal["pos"], Literal["lemma"], Literal["depparse"]] = PROCESSORS
    resources_sha256: Hash
    resource_manifest_sha256: Hash
    models: tuple[Model, ...] = Field(min_length=1)
    adapter: Literal["cltk-latin/2"] = "cltk-latin/2"
    linguistic_mapping: Literal["ud-latin/1"] = "ud-latin/1"
    lemma_normalization: Literal["NFD;remove-U+0304,U+0306;NFC;casefold/1"] = "NFD;remove-U+0304,U+0306;NFC;casefold/1"
    input_preparation: Literal["exact-then-strip-macron/1"] = "exact-then-strip-macron/1"
    span_mapping: Literal["unicode-cluster-spans/1"] = "unicode-cluster-spans/1"
    comparison: Literal["all-observations/1"] = "all-observations/1"
    resolution: Literal["independent-complete/1"] = "independent-complete/1"
    isolation: Literal["linux-netns-seccomp/3"] = "linux-netns-seccomp/3"
    checker_sha256: Hash

    @model_validator(mode="after")
    def sorted_models(self) -> Self:
        paths = [model.path for model in self.models]
        if paths != sorted(set(paths)):
            raise ValueError("configuration models must be sorted by unique path")
        return self


def resolve_models(resources: Path, package: Package) -> tuple[Model, ...]:
    """Mirror Stanza's package, automatic-MWT and transitive dependency selection from resources.json.

    The isolated worker cross-checks this list against Stanza's own resolver before analysis.
    """
    from .acceptance_records import decode_json

    try:
        metadata = decode_json((resources / "resources.json").read_bytes())
        latin = metadata["la"]  # type: ignore[index]
        selected = dict(latin["packages"][package])
        pending = [(p, selected[p]) for p in (*PROCESSORS, "mwt") if p in selected]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ProcessingUnavailable(
            f"local Stanza Latin resources.json unusable for package {package}; {SETUP}"
        ) from exc
    if not set(PROCESSORS) <= {p for p, _ in pending}:
        raise ProcessingUnavailable(f"package {package} lacks tokenize/pos/lemma/depparse models; {SETUP}")
    found: dict[tuple[str, str], Model] = {}
    latin_root = (resources / "la").resolve()
    while pending:
        processor, name = pending.pop(0)
        if (processor, name) in found:
            continue
        try:
            entry = latin[processor][name]
            expected = entry["md5"]
            pending.extend((d["model"], d["package"]) for d in entry.get("dependencies", ()))
        except (KeyError, TypeError) as exc:
            raise ProcessingUnavailable(f"Stanza metadata lacks {processor}/{name}; {SETUP}") from exc
        path = resources / "la" / processor / f"{name}.pt"
        if path.is_symlink() or not path.resolve().is_relative_to(latin_root) or not path.is_file():
            raise ProcessingUnavailable(f"local CLTK/Stanza model missing: {processor}/{name}; {SETUP}")
        data = path.read_bytes()
        if hashlib.md5(data, usedforsecurity=False).hexdigest() != expected:
            raise ProcessingUnavailable(f"local CLTK/Stanza model checksum mismatch: {processor}/{name}; {SETUP}")
        found[(processor, name)] = Model(
            path=path.relative_to(resources).as_posix(),
            sha256=hashlib.sha256(data).hexdigest(),
            manifest_md5=expected,
            processor=processor,
            package=name,
        )
    return tuple(sorted(found.values(), key=lambda m: m.path))


def installed_versions() -> tuple[str, str]:
    try:
        return version("cltk"), version("stanza")
    except PackageNotFoundError:
        return "absent", "absent"


def build_configuration(resources: Path, package: Package) -> AnalysisConfiguration:
    """Preflight one explicit package; there is no fallback to another package."""
    from .acceptance_policy import implementation_digest

    if installed_versions() != (CLTK_VERSION, STANZA_VERSION):
        raise ProcessingUnavailable("CLTK 2.5.1 and Stanza 1.15.0 required; install the locked CPU annotate extra")
    if not resources.is_absolute():
        raise ProcessingUnavailable("CLTK resources must be an absolute directory")
    before = resource_fingerprint(resources)
    models = resolve_models(resources, package)
    manifest = hashlib.sha256((resources / "resources.json").read_bytes()).hexdigest()
    if resource_fingerprint(resources) != before:
        raise ProcessingUnavailable("CLTK resources changed during preflight; rerun preparation")
    return AnalysisConfiguration(
        package=package,
        resources_sha256=before,
        resource_manifest_sha256=manifest,
        models=models,
        checker_sha256=implementation_digest(),
    )


class WorkerRequest(Record):
    format: Literal["latinitas-cltk-worker-request"] = "latinitas-cltk-worker-request"
    version: Literal[2] = 2
    text: Text
    resources: Text
    configuration_sha256: Hash
    configuration: AnalysisConfiguration


class WorkerPayload(Record):
    """The worker's own stdout record; the launcher adds isolation proof, timing and raw streams."""

    normalized: str
    tokens: tuple[Token, ...]
    models: tuple[str, ...]
    error: str | None
    configuration_sha256: Hash

    @model_validator(mode="after")
    def unique_arrays(self) -> Self:
        # Backend tokens keep their multiplicity.
        return self


def worker_main() -> None:
    """Run inside the execution-v2 isolation boundary after its instrumentation."""
    import contextlib
    from importlib import import_module

    from .annotation import analyze_cltk_word
    from .cltk_worker import preflight

    normalized, tokens, error = "", [], None
    models: tuple[str, ...] = ()
    configuration_sha256 = "0" * 64
    try:
        request = WorkerRequest.read_json(sys.stdin.buffer.read())
        configuration_sha256 = request.configuration_sha256
        configuration = request.configuration
        resources = Path(request.resources)
        if digest(configuration) != configuration_sha256 or not resources.is_absolute():
            raise ValueError("worker request configuration binding mismatch")
        if resource_fingerprint(resources) != configuration.resources_sha256:
            raise ValueError("CLTK resource fingerprint changed before worker initialization")
        # Backend diagnostics go to stderr so stdout carries exactly one payload.
        with contextlib.redirect_stdout(sys.stderr):
            models = preflight(resources, configuration.package)
            if models != tuple(m.path for m in configuration.models):
                raise ValueError("Stanza's resolved model set differs from the configured models")
            from cltk import NLP
            from cltk.core.data_types import CLTKConfig, StanzaBackendConfig

            if import_module("torch").cuda.is_available():
                raise ValueError("CLTK worker requires CPU-only execution")
            nlp = NLP(
                cltk_config=CLTKConfig(
                    language_code=configuration.language,
                    backend=configuration.backend,
                    suppress_banner=True,
                    stanza=StanzaBackendConfig(model=configuration.package),
                )
            )
            doc = nlp.analyze(request.text)
            if doc.metadata.get("stanza_package") != configuration.package:
                raise ValueError("CLTK did not carry the configured Stanza package")
            normalized = doc.normalized_text or ""
            for word in doc.words:
                mapped = analyze_cltk_word(word)
                tokens.append(
                    Token(
                        text=word.string or "",
                        start=word.index_char_start,
                        end=word.index_char_stop,
                        lemma=mapped.lemma,
                        upos=mapped.upos,
                        feats=mapped.morph_features,
                    )
                )
        if resource_fingerprint(resources) != configuration.resources_sha256:
            raise ValueError("CLTK resource fingerprint changed during worker analysis")
    except Exception as exc:
        error = f"CLTK setup/analysis unavailable ({type(exc).__name__}): {exc}"
    sys.stdout.buffer.write(
        canonical(
            WorkerPayload(
                normalized=normalized,
                tokens=tuple(tokens),
                models=models,
                error=error,
                configuration_sha256=configuration_sha256,
            )
        )
    )
    sys.stdout.flush()
