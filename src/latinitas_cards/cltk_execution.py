"""Execution-v2 CLTK observations of exact and macron-stripped queries, combined without choosing a variant.

Observations are dependent analyzer hypotheses. Query preparation never establishes quantity,
changes card/source bytes or makes a card eligible.
"""

from __future__ import annotations

import time
import unicodedata
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BeforeValidator, Field, model_validator

from .acceptance_records import Hash, Record, Text, canonical, digest
from .claim_review import Evidence
from .cltk_configuration import (
    AnalysisConfiguration,
    WorkerPayload,
    WorkerRequest,
    build_configuration,
    installed_versions,
)
from .cltk_isolation import IsolatedRun, IsolationProof, run_isolated
from .cltk_library import (
    CLTK_VERSION,
    STANZA_VERSION,
    ComparedReading,
    Comparison,
    Token,
    mapped_reading,
    pair_result,
    resource_fingerprint,
)
from .latin_library import ProcessingUnavailable

type UInt = Annotated[int, Field(ge=0)]


def _ordered(pair: tuple[int, int]) -> tuple[int, int]:
    if pair[0] > pair[1]:
        raise ValueError("interval start must not exceed its end")
    return pair


def _nonempty(pair: tuple[int, int]) -> tuple[int, int]:
    if pair[0] >= pair[1]:
        raise ValueError("span must satisfy start < end")
    return pair


# JSON arrays nested below a record arrive as lists; intervals stay strict pairs of integers.
type Interval = Annotated[
    tuple[UInt, UInt], BeforeValidator(lambda v: tuple(v) if type(v) is list else v), AfterValidator(_ordered)
]
# Frozen Span: half-open and nonempty. Records also bound it by the length of its owning text.
type Span = Annotated[Interval, AfterValidator(_nonempty)]
type Runner = Callable[..., IsolatedRun]
WORKER = "from latinitas_cards.cltk_configuration import worker_main; worker_main()"
QUERY_ONLY = "non_exhaustive_comparison_not_quantity_authority"


def strip_macrons(text: str) -> str:
    """Analyzer query only: remove U+0304 after NFD and recompose; breves and case are kept."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFD", text).replace("\u0304", ""))


class MappingUnit(Record):
    # A leading sequence of only macrons maps to the empty query interval [0, 0]; such a
    # mapping is never dispatched and is representable only in an unavailable observation.
    original: Span
    query: Interval

    @model_validator(mode="after")
    def unique_arrays(self) -> Self:
        # Interval pairs are coordinates, not sets: [0, 0] is not a duplicate entry.
        return self


class Query(Record):
    variant: Literal["exact", "macron-stripped"]
    text: str
    selected: Span | None
    mapping: tuple[MappingUnit, ...]

    @model_validator(mode="after")
    def selection_in_text(self) -> Self:
        if self.selected is not None and not _valid(self.selected, len(self.text)):
            raise ValueError("query selection must lie within its query text")
        if any(unit.query[1] > len(self.text) for unit in self.mapping):
            raise ValueError("query mapping must lie within its query text")
        return self


def _sequences(text: str) -> list[tuple[int, int]]:
    """Maximal canonical combining sequences, including a leading one."""
    bounds, start = [], 0
    while start < len(text):
        end = start + 1
        while end < len(text) and unicodedata.combining(text[end]):
            end += 1
        bounds.append((start, end))
        start = end
    return bounds


def _project(units: Sequence[MappingUnit], span: tuple[int, int], *, to_query: bool) -> tuple[int, int] | None:
    source, target = ("original", "query") if to_query else ("query", "original")
    starts = {getattr(u, source)[0]: getattr(u, target)[0] for u in units}
    ends = {getattr(u, source)[1]: getattr(u, target)[1] for u in units}
    if span[0] in starts and span[1] in ends:
        return starts[span[0]], ends[span[1]]
    return None


def _valid(span: tuple[int, int] | None, length: int) -> bool:
    return span is not None and 0 <= span[0] < span[1] <= length


def mapping_error(exact: str, selected: Interval, query: Query) -> str | None:
    """Independently check that a query is the expected variant with a complete reversible mapping."""
    if not exact.strip():
        return "exact input is empty or whitespace-only"
    if not _valid(selected, len(exact)):
        return "selected span outside exact input"
    expected = exact if query.variant == "exact" else strip_macrons(exact)
    if query.text != expected:
        return "prepared query text is not the configured variant of the exact input"
    if not query.text.strip():
        return "prepared query text is empty or whitespace-only"
    original = query_position = 0
    for unit in query.mapping:
        if unit.original[0] != original or unit.query[0] != query_position:
            return "query mapping has a hole or overlap"
        if not (_valid(unit.original, len(exact)) and _valid(unit.query, len(query.text))):
            return "a character sequence was removed entirely or mapped outside its text"
        piece = exact[unit.original[0] : unit.original[1]]
        mapped = query.text[unit.query[0] : unit.query[1]]
        if mapped != (piece if query.variant == "exact" else strip_macrons(piece)):
            return "query mapping is not reversible to its original sequence"
        if query.variant == "exact" and len(piece) != 1:
            return "exact queries use identity code-point units"
        original, query_position = unit.original[1], unit.query[1]
    if (original, query_position) != (len(exact), len(query.text)):
        return "query mapping is incomplete"
    if query.selected is None or query.selected != _project(query.mapping, selected, to_query=True):
        return "selected span falls inside a transformed sequence"
    return None


def prepare_queries(exact: str, selected: Interval) -> tuple[Query, ...]:
    """Exact first, then one macron-stripped query only when it differs."""
    queries = [
        Query(
            variant="exact",
            text=exact,
            selected=selected if _valid(selected, len(exact)) else None,
            mapping=tuple(MappingUnit(original=(i, i + 1), query=(i, i + 1)) for i in range(len(exact))),
        )
    ]
    stripped = strip_macrons(exact)
    if stripped != exact:
        units, position = [], 0
        for start, end in _sequences(exact):
            length = len(strip_macrons(exact[start:end]))
            units.append(MappingUnit(original=(start, end), query=(position, position + length)))
            position += length
        if position != len(stripped):
            # NFC joined starters across sequences, so no per-sequence mapping is reversible: keep it incomplete.
            units = []
        selection = _project(units, selected, to_query=True) if _valid(selected, len(exact)) else None
        queries.append(
            Query(
                variant="macron-stripped",
                text=stripped,
                selected=selection if _valid(selection, len(stripped)) else None,
                mapping=tuple(units),
            )
        )
    return tuple(queries)


class WorkerResultV2(Record):
    format: Literal["latinitas-cltk-worker"] = "latinitas-cltk-worker"
    version: Literal[2] = 2
    normalized: str
    tokens: tuple[Token, ...]
    models: tuple[str, ...]
    error: str | None
    network_attempts: UInt
    configuration_sha256: Hash
    isolation: IsolationProof
    elapsed_ns: UInt
    raw_stdout: str
    raw_stderr: str

    @model_validator(mode="after")
    def unique_arrays(self) -> Self:
        if self.network_attempts != len(self.isolation.communication_attempts):
            raise ValueError("network_attempts must equal the retained communication attempts")
        return self


class MappedToken(Record):
    token_index: UInt
    original: Span
    query: Span


def compare_all(permitted: tuple[ComparedReading, ...], observed: tuple[ComparedReading, ...]) -> Comparison:
    """Per observed reading a compatible alternative wins; across readings any incompatible wins."""
    if not permitted or not observed:
        return "unknown"
    results: list[Comparison] = []
    for actual in observed:
        pairs = {pair_result(expected, actual) for expected in permitted}
        results.append("compatible" if "compatible" in pairs else "unknown" if "unknown" in pairs else "incompatible")
    if "incompatible" in results:
        return "incompatible"
    return "compatible" if "compatible" in results else "unknown"


type Derived = tuple[tuple[MappedToken, ...], tuple[ComparedReading, ...], Comparison, str]


def _derive(
    exact: str,
    selected: Interval,
    query: Query,
    configuration_sha256: str,
    before: str | None,
    after: str | None,
    worker: WorkerResultV2 | None,
    error: str | None,
    permitted: tuple[ComparedReading, ...],
) -> Derived:
    def unavailable(reason: str) -> Derived:
        return (), (), "unavailable", reason

    if error:
        return unavailable(error)
    if problem := mapping_error(exact, selected, query):
        return unavailable(problem)
    if worker is None or before is None or after is None:
        return unavailable("missing worker result or resource fingerprint")
    if before != after:
        return unavailable("CLTK resources changed during analysis")
    if worker.configuration_sha256 != configuration_sha256:
        return unavailable("worker result belongs to another configuration")
    proof = worker.isolation
    if (
        not proof.established
        or proof.termination
        or proof.communication_attempts
        or any(r.classification == "unclassified" for r in proof.process_refusals)
    ):
        return unavailable("isolation not established cleanly; communication or process launch refused")
    if worker.error:
        return unavailable(worker.error)
    if worker.normalized != query.text:
        return unavailable("CLTK normalization changed the prepared query")
    assert query.selected is not None
    low, high = query.selected
    mapped = []
    for index, token in enumerate(worker.tokens):
        start, end = token.start, token.end
        if (
            start is None
            or end is None
            or not 0 <= start < end <= len(query.text)
            or query.text[start:end] != token.text
        ):
            return unavailable("CLTK token offsets or text cannot be mapped")
        if end <= low or start >= high:
            continue
        original = _project(query.mapping, (start, end), to_query=False)
        if start < low or end > high or original is None:
            return unavailable("CLTK token crosses the selected span or a transformed sequence")
        mapped.append(MappedToken(token_index=index, original=original, query=(start, end)))
    position = low
    for unit in mapped:
        if unit.query[0] != position:
            return unavailable("CLTK tokens leave a gap or overlap in the selected span")
        position = unit.query[1]
    if not mapped or position != high:
        return unavailable("CLTK tokens do not cover the selected span")
    observed = tuple(mapped_reading(worker.tokens[t.token_index]) for t in mapped)
    if len(mapped) > 1:
        return tuple(mapped), observed, "incompatible", "segmentation_disagreement: fully mapped split selection"
    return tuple(mapped), observed, compare_all(permitted, observed), QUERY_ONLY


def _selection_error(exact: str, selected: tuple[int, int]) -> str | None:
    # Empty input keeps the only possible selection [0, 0] so its unavailable observation is retained.
    if _valid(selected, len(exact)) or (exact, selected) == ("", (0, 0)):
        return None
    return "selected span must satisfy 0 <= start < end <= len(exact)"


class Observation(Record):
    format: Literal["latinitas-cltk-observation"] = "latinitas-cltk-observation"
    version: Literal[1] = 1
    # Empty or whitespace-only input is representable only as an unavailable observation with an error.
    exact: str
    selected: Interval
    query: Query
    configuration_sha256: Hash
    resources_before: Hash | None
    resources_after: Hash | None
    worker: WorkerResultV2 | None
    error: Text | None
    mapped_tokens: tuple[MappedToken, ...]
    supplied: tuple[ComparedReading, ...]
    attested: tuple[ComparedReading, ...]
    observed: tuple[ComparedReading, ...]
    outcome: Comparison
    reason: Text

    @model_validator(mode="after")
    def unique_arrays(self) -> Self:
        # Observed readings keep backend multiplicity; derived fields must match their inputs.
        if problem := _selection_error(self.exact, self.selected):
            raise ValueError(problem)
        # Query provenance is derived, even in an unavailable observation: only the deterministic
        # preparation of this exact input and selection, including a deleted cluster's [n, n], is retained.
        if self.query not in prepare_queries(self.exact, self.selected):
            raise ValueError("observation query is not prepared from its exact input and selection")
        if mapping_error(self.exact, self.selected, self.query) and not self.error:
            raise ValueError("an unmappable or empty query requires an explicit error")
        derived = _derive(
            self.exact,
            self.selected,
            self.query,
            self.configuration_sha256,
            self.resources_before,
            self.resources_after,
            self.worker,
            self.error,
            tuple(dict.fromkeys((*self.supplied, *self.attested))),
        )
        if (self.mapped_tokens, self.observed, self.outcome, self.reason) != derived:
            raise ValueError("observation outcome does not follow from its retained inputs")
        if (self.resources_before is None or self.resources_after is None) and not self.error:
            raise ValueError("an unreadable resource fingerprint requires an explicit error")
        return self


def observe(
    exact: str,
    selected: Interval,
    query: Query,
    configuration_sha256: str,
    supplied: tuple[ComparedReading, ...],
    attested: tuple[ComparedReading, ...],
    *,
    before: str | None = None,
    after: str | None = None,
    worker: WorkerResultV2 | None = None,
    error: str | None = None,
) -> Observation:
    if (before is None or after is None) and not error:
        error = "CLTK resource fingerprint unavailable"
    mapped, observed, outcome, reason = _derive(
        exact,
        selected,
        query,
        configuration_sha256,
        before,
        after,
        worker,
        error,
        tuple(dict.fromkeys((*supplied, *attested))),
    )
    return Observation(
        exact=exact,
        selected=selected,
        query=query,
        configuration_sha256=configuration_sha256,
        resources_before=before,
        resources_after=after,
        worker=worker,
        error=error,
        mapped_tokens=mapped,
        supplied=supplied,
        attested=attested,
        observed=observed,
        outcome=outcome,
        reason=reason,
    )


type Combined = Literal["corroboration", "unknown", "disagreement", "unavailable"]


def combine(observations: Sequence[Observation]) -> tuple[Combined, str]:
    outcomes = {o.outcome for o in observations}
    result: Combined
    if "unavailable" in outcomes:
        result = "unavailable"
    elif "incompatible" in outcomes:
        result = "disagreement"
    elif "compatible" in outcomes:
        result = "corroboration"
    else:
        result = "unknown"
    return result, "; ".join(f"{o.query.variant}={o.outcome}: {o.reason}" for o in observations)


class ComparisonV2(Record):
    format: Literal["latinitas-cltk-comparison"] = "latinitas-cltk-comparison"
    version: Literal[2] = 2
    exact: str
    selected: Interval
    configuration_sha256: Hash
    observations: tuple[Observation, ...]
    outcome: Combined
    reason: Text

    @model_validator(mode="after")
    def unique_arrays(self) -> Self:
        # Replaces the generic duplicate check: [0, 0] is a coordinate pair, and the observations
        # must equal the distinct prepared queries; each Observation bounds the shared selection.
        expected = prepare_queries(self.exact, self.selected)
        if tuple(o.query for o in self.observations) != expected:
            raise ValueError("comparison must retain the complete ordered query set")
        first = self.observations[0]
        shared = (self.exact, self.selected, self.configuration_sha256, first.supplied, first.attested)
        if any(
            (o.exact, o.selected, o.configuration_sha256, o.supplied, o.attested) != shared for o in self.observations
        ):
            raise ValueError("observations belong to another comparison")
        if (self.outcome, self.reason) != combine(self.observations):
            raise ValueError("comparison outcome does not combine every observation")
        return self

    def evidence(self) -> Evidence:
        return Evidence("bound-cltk-comparison", digest(self), "2", canonical(self).decode())

    def bound_to(self, configuration: AnalysisConfiguration) -> bool:
        """Whether every analyzed observation used exactly this configuration's resources and models.

        Retained records can be internally consistent yet carry mutually equal wrong identities.
        """
        models = tuple(m.path for m in configuration.models)
        return self.configuration_sha256 == digest(configuration) and all(
            o.outcome == "unavailable"
            or (
                o.resources_before == o.resources_after == configuration.resources_sha256
                and o.worker is not None
                and o.worker.models == models
            )
            for o in self.observations
        )

    def identity(self) -> object:
        """Reuse identity: every outcome-relevant field, without per-dispatch timing, raw streams or temp paths."""
        raw = self.model_dump(mode="json")
        for observation in raw["observations"]:
            worker = observation["worker"]
            if worker is not None:
                for name in ("elapsed_ns", "raw_stdout", "raw_stderr"):
                    del worker[name]
                proof = worker["isolation"]
                proof["process_refusals"] = [r["classification"] for r in proof["process_refusals"]]
                proof["inspection_qualification"] = proof["inspection_qualification"] is not None
        return raw


class CLTKAnalysisV2:
    """One isolated CPU process per distinct query; every attempted query is retained."""

    ambiguity_complete = False

    def __init__(self, configuration: AnalysisConfiguration, resources: Path, *, runner: Runner | None = None) -> None:
        from .acceptance_policy import implementation_digest

        self.configuration = configuration
        self.configuration_sha256 = digest(configuration)
        self.resources = resources
        self._runner = runner or run_isolated
        self._cache: dict[str, WorkerResultV2] = {}
        self._error: str | None = None
        if installed_versions() != (CLTK_VERSION, STANZA_VERSION):
            self._error = "CLTK 2.5.1 and Stanza 1.15.0 required; install the locked CPU annotate extra"
        elif implementation_digest() != configuration.checker_sha256:
            self._error = "CLTK analysis implementation changed since preparation; prepare a new run"
        # The current tree fingerprint keeps cache/review identities from outliving changed resources. It is
        # present only when a fresh preflight of these resources reproduces the run configuration exactly, so
        # an edited configuration (foreign models, package or fingerprint) never yields a matching identity.
        try:
            current = build_configuration(resources, configuration.package)
        except (OSError, ProcessingUnavailable):
            current = None
        fingerprint = current.resources_sha256 if current == configuration else "unavailable"
        self.version = f"{configuration.adapter}:{self.configuration_sha256}:{fingerprint}"

    def _fingerprint(self) -> str | None:
        try:
            return resource_fingerprint(self.resources)
        except (OSError, ProcessingUnavailable):
            return None

    def _execute(self, text: str) -> tuple[str | None, str | None, WorkerResultV2 | None, str | None]:
        before = self._fingerprint()
        if before != self.configuration.resources_sha256:
            return before, before, None, "CLTK resources absent or changed since preparation; prepare a new run"
        if self._error:
            return before, before, None, self._error
        if text in self._cache:
            return before, before, self._cache[text], None
        request = WorkerRequest(
            text=text,
            resources=str(self.resources),
            configuration_sha256=self.configuration_sha256,
            configuration=self.configuration,
        )
        started = time.monotonic_ns()
        try:
            run = self._runner(["-c", WORKER], input=canonical(request), resources=self.resources, timeout=300)
        except OSError as exc:
            return before, self._fingerprint(), None, f"isolation setup unavailable: {exc}"
        elapsed = time.monotonic_ns() - started
        after = self._fingerprint()
        try:
            payload: WorkerPayload | None = WorkerPayload.read_json(run.stdout)
        except ValueError:
            payload = None
        worker = WorkerResultV2(
            normalized=payload.normalized if payload else "",
            tokens=payload.tokens if payload else (),
            models=payload.models if payload else (),
            error=payload.error if payload else "isolated CLTK worker produced no valid result payload",
            network_attempts=len(run.proof.communication_attempts),
            configuration_sha256=payload.configuration_sha256 if payload else self.configuration_sha256,
            isolation=run.proof,
            elapsed_ns=elapsed,
            raw_stdout=run.stdout.decode("utf-8", "backslashreplace"),
            raw_stderr=run.stderr.decode("utf-8", "backslashreplace"),
        )
        error = run.error
        if not error and not worker.error and worker.models != tuple(m.path for m in self.configuration.models):
            error = "worker loaded models other than the configured package"
        if (
            not error
            and not worker.error
            and after == before
            and worker.configuration_sha256 == self.configuration_sha256
        ):
            self._cache[text] = worker
        return before, after, worker, error

    def compare(
        self,
        exact: str,
        supplied: tuple[ComparedReading, ...],
        *,
        attested: tuple[ComparedReading, ...] = (),
        selected: Span | None = None,
    ) -> ComparisonV2:
        span = selected or (0, len(exact))
        if problem := _selection_error(exact, span):
            raise ValueError(problem)
        observations = []
        for query in prepare_queries(exact, span):
            problem = mapping_error(exact, span, query)
            before, after, worker, error = (None, None, None, problem) if problem else self._execute(query.text)
            observations.append(
                observe(
                    exact,
                    span,
                    query,
                    self.configuration_sha256,
                    supplied,
                    attested,
                    before=before,
                    after=after,
                    worker=worker,
                    error=error,
                )
            )
        outcome, reason = combine(observations)
        return ComparisonV2(
            exact=exact,
            selected=span,
            configuration_sha256=self.configuration_sha256,
            observations=tuple(observations),
            outcome=outcome,
            reason=reason,
        )
