"""Resource-bound CLTK comparison, separate from legacy deck corroboration."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import unicodedata
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, cast

from .acceptance_records import Record, canonical, digest
from .claim_review import Evidence
from .latin_library import LibraryReading, ProcessingUnavailable
from .phrase_inputs import POS, Features, Sense

ADAPTER = "cltk-latin/1"
MAPPING = "ud-latin/1"
CLTK_VERSION = "2.5.1"
STANZA_VERSION = "1.15.0"
CONFIG = {"backend": "stanza", "language": "lati1261", "package": "default", "cpu": True}
LEMMA_NORMALIZATION = "NFD;remove-U+0304,U+0306;NFC;casefold/1"
type Comparison = Literal["compatible", "unknown", "incompatible", "unavailable"]


class ComparedReading(Record):
    lemma: str
    pos: str
    features: Features
    feature_values: tuple[str, ...] = ()


class Token(Record):
    text: str
    start: int | None
    end: int | None
    lemma: str
    upos: str
    feats: str


class WorkerResult(Record):
    format: Literal["latinitas-cltk-worker"] = "latinitas-cltk-worker"
    version: Literal[1] = 1
    normalized: str
    tokens: tuple[Token, ...]
    models: tuple[str, ...]
    error: str | None
    network_attempts: int


class BoundComparison(Record):
    format: Literal["latinitas-cltk-comparison"] = "latinitas-cltk-comparison"
    version: Literal[1] = 1
    exact: str
    normalized: str
    analyzer: str
    adapter: str
    mapping: str
    cltk: str
    backend: str
    backend_version: str
    resources: str
    configuration: str
    lemma_normalization: str
    models: tuple[str, ...]
    tokens: tuple[Token, ...]
    supplied: tuple[ComparedReading, ...]
    attested: tuple[ComparedReading, ...]
    observed: tuple[ComparedReading, ...]
    network_attempts: int
    outcome: Comparison
    reason: str

    def evidence(self) -> Evidence:
        return Evidence("bound-cltk-comparison", digest(self), "1", canonical(self).decode())


def lemma_key(text: str) -> str:
    """Comparison only: never use this key to establish a surface or quantity."""
    decomposed = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", "".join(c for c in decomposed if c not in "\u0304\u0306")).casefold()


def pair_result(expected: ComparedReading, actual: ComparedReading) -> Comparison:
    fields: list[tuple[str, tuple[str, ...]]] = [
        (lemma_key(expected.lemma), (lemma_key(actual.lemma),)),
        (expected.pos, (actual.pos,)),
    ]
    for name, wanted in expected.features.model_dump(exclude_none=True).items():
        value = getattr(actual.features, name)
        available = (
            (value,)
            if value
            else tuple(item.split("=", 1)[1] for item in actual.feature_values if item.startswith(name + "="))
        )
        fields.append((wanted, available))
    if any(wanted and any(got) and wanted not in got for wanted, got in fields):
        return "incompatible"
    if any(not wanted or not any(got) for wanted, got in fields):
        return "unknown"
    return "compatible"


def compare_readings(supplied: tuple[ComparedReading, ...], observed: tuple[ComparedReading, ...]) -> Comparison:
    results = [pair_result(expected, actual) for actual in observed for expected in supplied]
    if "compatible" in results:
        return "compatible"
    if not results or "unknown" in results:
        return "unknown"
    return "incompatible"


def mapped_reading(token: Token) -> ComparedReading:
    names = {
        "Case": "case",
        "Number": "number",
        "Gender": "gender",
        "Person": "person",
        "Tense": "tense",
        "Mood": "mood",
        "Voice": "voice",
    }
    # Values are legal per key: UD spells Mood=imperative and Tense=imperfect both as Imp, and a
    # value of another key (Mood=Pres) stays a raw retained alternative instead of a feature.
    ud_values = {
        "Case": {
            "Nom": "nominative",
            "Acc": "accusative",
            "Gen": "genitive",
            "Dat": "dative",
            "Abl": "ablative",
            "Voc": "vocative",
            "Loc": "locative",
        },
        "Number": {"Sing": "singular", "Plur": "plural"},
        "Gender": {"Masc": "masculine", "Fem": "feminine", "Neut": "neuter"},
        "Person": {"1": "1", "2": "2", "3": "3"},
        "Tense": {"Pres": "present", "Perf": "perfect", "Imp": "imperfect", "Fut": "future", "Pqp": "pluperfect"},
        "Mood": {"Ind": "indicative", "Sub": "subjunctive", "Imp": "imperative", "Impv": "imperative"},
        "Voice": {"Act": "active", "Pass": "passive"},
    }
    ud = dict(part.split("=", 1) for part in token.feats.split("|") if "=" in part)
    return ComparedReading(
        lemma=token.lemma,
        pos={"NOUN": "noun", "ADJ": "adjective", "VERB": "verb", "AUX": "verb"}.get(token.upos, token.upos.lower()),
        features=Features.model_validate(
            {names[k]: ud_values[k][v] for k, v in ud.items() if k in names and v in ud_values[k]}
        ),
        feature_values=tuple(
            sorted(
                {
                    names[k] + "=" + ud_values[k].get(v, v)
                    for k, raw in ud.items()
                    if k in names
                    for v in raw.split(",")
                    if v
                }
            )
        ),
    )


def resource_fingerprint(resources: Path) -> str:
    manifest = resources / "resources.json"
    if not manifest.is_file() or not (resources / "la").is_dir():
        raise ProcessingUnavailable(
            "local CLTK/Stanza resources absent; install the CPU annotate extra and Latin models"
        )
    latin = resources / "la"
    paths = sorted(latin.rglob("*"))
    if latin.is_symlink() or any(p.is_symlink() and p.is_dir() for p in paths):
        raise ProcessingUnavailable("CLTK model directory symlinks are unsupported; use a complete local model tree")
    files = [manifest, *(p for p in paths if p.is_file())]
    return digest([(p.relative_to(resources).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest()) for p in files])


class CLTKLatinLibrary:
    """One fresh CPU process per exact input; no shared Stanza pipeline cache."""

    ambiguity_complete = False

    def __init__(self, resources: Path | None) -> None:
        self.resources = resources.resolve() if resources is not None else None
        self._error: str | None = None
        try:
            self._cltk, self._stanza = version("cltk"), version("stanza")
        except PackageNotFoundError:
            self._cltk, self._stanza = "absent", "absent"
        try:
            if self.resources is None:
                raise ProcessingUnavailable("CLTK resources directory not configured; supply --library-resources")
            self.fingerprint = resource_fingerprint(self.resources)
        except (OSError, ProcessingUnavailable) as exc:
            self.fingerprint, self._error = "unavailable", str(exc)
        self.version = ":".join((ADAPTER, MAPPING, self._cltk, self._stanza, self.fingerprint, digest(CONFIG)))
        self._cache: dict[str, WorkerResult] = {}

    def senses(self, lemma: str, language: str) -> tuple[Sense, ...]:
        return ()

    def _load(self, text: str) -> WorkerResult:
        if (self._cltk, self._stanza) != (CLTK_VERSION, STANZA_VERSION):
            raise ProcessingUnavailable("CLTK 2.5.1 and Stanza 1.15.0 required; install the locked CPU annotate extra")
        if self._error or self.resources is None:
            raise ProcessingUnavailable(self._error or "CLTK resources absent")
        try:
            if resource_fingerprint(self.resources) != self.fingerprint:
                raise ProcessingUnavailable(
                    "CLTK resources changed since version capture; rerun with rebound resources"
                )
            key = digest((text, self.version))
            if key in self._cache:
                return self._cache[key]
            with TemporaryDirectory(prefix="latinitas-cltk-") as home:
                env = {
                    "PATH": os.defpath,
                    "HOME": home,
                    "STANZA_RESOURCES_DIR": str(self.resources),
                    "CUDA_VISIBLE_DEVICES": "",
                    "OMP_NUM_THREADS": "1",
                    "TOKENIZERS_PARALLELISM": "false",
                }
                process = subprocess.run(
                    [sys.executable, "-m", "latinitas_cards.cltk_worker"],
                    input=canonical({"text": text, "resources": str(self.resources), "fingerprint": self.fingerprint}),
                    capture_output=True,
                    timeout=120,
                    env=env,
                    check=False,
                )
            if process.returncode != 0:
                raise ProcessingUnavailable("isolated CLTK worker failed; check the locked CPU installation and models")
            result = WorkerResult.read_json(process.stdout)
            if resource_fingerprint(self.resources) != self.fingerprint:
                raise ProcessingUnavailable("CLTK resources changed during analysis")
            if not result.error and not result.network_attempts:
                self._cache[key] = result
            return result
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            raise ProcessingUnavailable(str(exc)) from exc

    @staticmethod
    def _validate(result: WorkerResult, text: str) -> None:
        if result.network_attempts:
            raise ProcessingUnavailable("CLTK attempted network access; provision complete local Latin models offline")
        if result.error:
            raise ProcessingUnavailable(result.error)
        if result.normalized != text:
            raise ProcessingUnavailable("CLTK normalization changed exact input; review quantities and alignment")
        if len(result.tokens) != 1 or (result.tokens[0].text, result.tokens[0].start, result.tokens[0].end) != (
            text,
            0,
            len(text),
        ):
            raise ProcessingUnavailable("CLTK empty or misaligned output; review exact cue/target token")

    def analyze(self, text: str) -> tuple[LibraryReading, ...]:
        result = self._load(text)
        self._validate(result, text)
        reading = mapped_reading(result.tokens[0])
        if reading.pos not in ("noun", "verb", "adjective") or not reading.lemma:
            return ()
        return (LibraryReading(reading.lemma, cast(POS, reading.pos), reading.features),)

    def compare(
        self, text: str, supplied: tuple[ComparedReading, ...], *, attested: tuple[ComparedReading, ...] = ()
    ) -> BoundComparison:
        result = WorkerResult(normalized="", tokens=(), models=(), error=None, network_attempts=0)
        try:
            result = self._load(text)
            self._validate(result, text)
            observed = tuple(mapped_reading(t) for t in result.tokens)
            outcome = compare_readings((*supplied[:1], *attested), observed)
            reason = "non_exhaustive_comparison_not_quantity_authority"
        except ProcessingUnavailable as exc:
            observed, outcome, reason = (), "unavailable", str(exc)
        return BoundComparison(
            exact=text,
            normalized=result.normalized,
            analyzer=self.version,
            adapter=ADAPTER,
            mapping=MAPPING,
            cltk=self._cltk,
            backend="stanza",
            backend_version=self._stanza,
            resources=self.fingerprint,
            configuration=digest(CONFIG),
            lemma_normalization=LEMMA_NORMALIZATION,
            models=result.models,
            tokens=result.tokens,
            supplied=supplied,
            attested=attested,
            observed=observed,
            network_attempts=result.network_attempts,
            outcome=outcome,
            reason=reason,
        )
