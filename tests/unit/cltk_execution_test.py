"""Execution-v2 query preparation, span mapping and all-observation combination."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from cltk_fakes import FakeRunner, forge, pinned_versions, synthetic_resources, token

from latinitas_cards.acceptance_records import canonical, digest
from latinitas_cards.cltk_configuration import AnalysisConfiguration, build_configuration
from latinitas_cards.cltk_execution import (
    CLTKAnalysisV2,
    ComparisonV2,
    MappedToken,
    Observation,
    Query,
    mapping_error,
    prepare_queries,
)
from latinitas_cards.cltk_library import ComparedReading, Token
from latinitas_cards.latin_library import ProcessingUnavailable
from latinitas_cards.phrase_inputs import Features

AMAS = ComparedReading(
    lemma="amō",
    pos="verb",
    features=Features(person="2", number="singular", tense="present", mood="indicative", voice="active"),
)
VERB = "Mood=Ind|Number=Sing|Person=2|Tense=Pres|VerbForm=Fin|Voice=Act"


@pytest.mark.parametrize(
    ("exact", "selected", "stripped", "units"),
    [
        ("amās", (0, 4), "amas", [[0, 1], [1, 2], [2, 3], [3, 4]]),
        ("ama\u0304s", (0, 5), "amas", [[0, 1], [1, 2], [2, 4], [4, 5]]),
        # Breve and case survive; only the macron is removed.
        ("Ămās", (0, 4), "Ămas", [[0, 1], [1, 2], [2, 3], [3, 4]]),
        ("𝔞mās", (0, 4), "𝔞mas", [[0, 1], [1, 2], [2, 3], [3, 4]]),
    ],
)
def test_exact_first_then_one_stripped_query(
    exact: str, selected: tuple[int, int], stripped: str, units: list[list[int]]
) -> None:
    first, second = prepare_queries(exact, selected)
    assert (first.variant, first.text, first.selected) == ("exact", exact, selected)
    assert (second.variant, second.text, second.selected) == ("macron-stripped", stripped, (0, len(stripped)))
    assert [list(u.original) for u in second.mapping] == units
    assert all(mapping_error(exact, selected, q) is None for q in (first, second))
    assert prepare_queries("amas", (0, 4))[0].text == "amas" and len(prepare_queries("amas", (0, 4))) == 1


def test_repeated_word_is_selected_by_span_and_mapping_tampering_is_refused() -> None:
    exact = "ama\u0304s, ama\u0304s."
    _, stripped = prepare_queries(exact, (7, 12))
    assert stripped.text == "amas, amas." and stripped.selected == (6, 10)
    raw = json.loads(canonical(stripped))
    units = raw["mapping"]
    for change in (
        {"selected": [0, 4]},
        {"text": "ama\u0304s, amas."},
        {"mapping": units[:-1]},
        {"mapping": [*units[:2], units[3], units[2], *units[4:]]},
        {"mapping": [*units[:2], {"original": [2, 3], "query": [2, 3]}, *units[3:]]},
    ):
        assert mapping_error(exact, (7, 12), Query.read_json(canonical({**raw, **change}))) is not None
    # A selection ending inside a decomposed a-macron cannot be projected.
    assert prepare_queries("ama\u0304s", (0, 3))[1].selected is None


@pytest.fixture
def library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, AnalysisConfiguration]:
    pinned_versions(monkeypatch)
    resources = synthetic_resources(tmp_path / "models")
    return resources, build_configuration(resources, "default")


def compare(
    setup: tuple[Path, AnalysisConfiguration], runner: FakeRunner, exact: str, *readings: ComparedReading, **kw: object
) -> ComparisonV2:
    resources, configuration = setup
    result = CLTKAnalysisV2(configuration, resources, runner=runner).compare(exact, readings, **kw)  # type: ignore[arg-type]
    assert ComparisonV2.read_json(canonical(result)) == result
    return result


def test_adverb_and_verb_observations_are_a_disagreement_not_a_vote(
    library: tuple[Path, AnalysisConfiguration],
) -> None:
    runner = FakeRunner(
        lambda t: (t, (token(t, 0, "amo", "VERB", VERB) if t == "amas" else token(t, 0, "amas", "ADV"),))
    )
    result = compare(library, runner, "amās", AMAS)
    assert runner.calls == ["amās", "amas"]
    assert [o.outcome for o in result.observations] == ["incompatible", "compatible"]
    assert result.outcome == "disagreement"
    assert [o.worker.raw_stderr for o in result.observations if o.worker] == [
        "synthetic stderr 1",
        "synthetic stderr 2",
    ]


def test_failed_exact_query_still_runs_and_retains_the_variant(library: tuple[Path, AnalysisConfiguration]) -> None:
    runner = FakeRunner(lambda t: "backend crashed" if t == "amās" else (t, (token(t, 0, "amo", "VERB", VERB),)))
    result = compare(library, runner, "amās", AMAS)
    assert runner.calls == ["amās", "amas"]
    assert [o.outcome for o in result.observations] == ["unavailable", "compatible"]
    assert result.outcome == "unavailable"
    # A failed query is never outweighed by another query's disagreement.
    adverb = FakeRunner(lambda t: "backend crashed" if t == "amās" else (t, (token(t, 0, "amas", "ADV"),)))
    assert compare(library, adverb, "amās", AMAS).outcome == "unavailable"
    assert compare(library, runner, "amas", AMAS).outcome == "corroboration"
    assert runner.calls[2:] == ["amas"]  # An identical query is not run twice.


@pytest.mark.parametrize(
    ("exact", "analysis", "expected"),
    [
        # Backend text changed: even when it equals another prepared variant it is unavailable.
        # Tokens are consistent with the query, so only the normalized-text check can refuse it.
        ("amās", lambda t: ("amas", (token(t, 0, "bonus", "ADJ"),)), "unavailable"),
        ("bonam", lambda t: (t, (token(t[:4], 0, "bona", "ADJ"), token(t[4:], 4, "m", "X"))), "disagreement"),
        ("bonam", lambda t: (t, (token(t[:2], 0, "bo", "X"), token(t[3:], 3, "am", "X"))), "unavailable"),
        ("bonam", lambda t: (t, (token(t, 0, "bonus", "ADJ", "Case=Acc|Gender=Fem|Number=Sing"),)), "corroboration"),
        # Stanza MWT expansions carry no offsets; token text must equal the query at its offsets.
        (
            "bonam",
            lambda t: (t, (Token(text=t, start=None, end=None, lemma="bonus", upos="ADJ", feats=""),)),
            "unavailable",
        ),
        (
            "bonam",
            lambda t: (t, (token("bonum", 0, "bonus", "ADJ", "Case=Acc|Gender=Fem|Number=Sing"),)),
            "unavailable",
        ),
    ],
)
def test_segmentation_and_backend_normalization(
    library: tuple[Path, AnalysisConfiguration], exact: str, analysis: object, expected: str
) -> None:
    reading = ComparedReading(
        lemma="bonus", pos="adjective", features=Features(case="accusative", number="singular", gender="feminine")
    )
    result = compare(library, FakeRunner(analysis), exact, reading)  # type: ignore[arg-type]
    assert result.outcome == expected
    assert all(o.worker is not None for o in result.observations)
    first = result.observations[0]
    if exact == "amās":
        assert first.reason == "CLTK normalization changed the prepared query"
    if expected == "disagreement":
        assert first.reason.startswith("segmentation_disagreement") and len(first.mapped_tokens) == 2


def test_context_tokens_outside_span_are_retained_and_crossing_tokens_unavailable(
    library: tuple[Path, AnalysisConfiguration],
) -> None:
    def sentence(t: str) -> tuple[str, tuple[object, ...]]:
        return t, (
            token(t[:4], 0, "amas", "ADV"),
            token(",", 4, ",", "PUNCT"),
            token(t[6:10], 6, "amo", "VERB", VERB),
            token(".", 10, ".", "PUNCT"),
        )

    result = compare(library, FakeRunner(sentence), "amās, amās.", AMAS, selected=(6, 10))  # type: ignore[arg-type]
    assert result.outcome == "corroboration"
    assert all(len(o.worker.tokens) == 4 for o in result.observations if o.worker)
    assert [[m.token_index for m in o.mapped_tokens] for o in result.observations] == [[2], [2]]
    crossing = FakeRunner(lambda t: (t, (token(t[:4], 0, "x", "X"), token(t[4:], 4, "amo", "VERB", VERB))))
    assert compare(library, crossing, "amās, amās.", AMAS, selected=(6, 10)).outcome == "unavailable"


def test_alternatives_keep_compatible_readings_but_any_incompatible_reading_wins(
    library: tuple[Path, AnalysisConfiguration],
) -> None:
    fem = ComparedReading(
        lemma="bonus", pos="adjective", features=Features(case="nominative", number="singular", gender="feminine")
    )
    neut = ComparedReading(
        lemma="bonus", pos="adjective", features=Features(case="accusative", number="plural", gender="neuter")
    )
    one = FakeRunner(lambda t: (t, (token(t, 0, "bonus", "ADJ", "Case=Nom|Gender=Fem|Number=Sing"),)))
    # The compatible alternative is not first: a first-reading-only comparator would disagree.
    assert compare(library, one, "bona", neut, fem).outcome == "corroboration"
    assert compare(library, one, "bona", neut).outcome == "disagreement"


@pytest.mark.parametrize(
    ("exact", "dispatched"),
    [
        ("", []),
        ("  \t", []),
        ("\u0304", ["\u0304"]),
        ("\u0304a", ["\u0304a"]),
        ("\u1100\u1161\u0304", ["\u1100\u1161\u0304"]),
        (" \u0304", [" \u0304"]),
    ],
)
def test_empty_or_vanishing_queries_are_unavailable_without_dispatch(
    library: tuple[Path, AnalysisConfiguration], exact: str, dispatched: list[str]
) -> None:
    runner = FakeRunner(lambda t: (t, (token(t, 0, "amo", "VERB", VERB),)))
    result = compare(library, runner, exact, AMAS)
    # A leading macron is a real exact query, but stripping removes its sequence entirely: never dispatched.
    assert runner.calls == dispatched
    assert result.outcome == "unavailable"
    last = result.observations[-1]
    assert last.outcome == "unavailable" and last.error and last.worker is None
    assert all(Observation.read_json(canonical(o)) == o for o in result.observations)
    # NFC can join starters across sequences (Hangul jamo); an irreversible mapping is retained incomplete,
    # never with intervals outside its query text.
    assert all(u.query[1] <= len(o.query.text) for o in result.observations for u in o.query.mapping)
    # The unavailable form needs its explicit error; dropping it is not a readable record.
    raw = json.loads(canonical(last))
    with pytest.raises(ValueError, match="requires an explicit error"):
        Observation.read_json(
            canonical({**raw, "error": None, "resources_before": "a" * 64, "resources_after": "a" * 64})
        )


def test_retained_spans_are_strict_and_bound_to_their_text(library: tuple[Path, AnalysisConfiguration]) -> None:
    analysis = CLTKAnalysisV2(library[1], library[0], runner=FakeRunner(lambda t: "backend crashed"))
    for span in ((3, 1), (2, 2), (0, 9)):
        with pytest.raises(ValueError):
            analysis.compare("amās", (AMAS,), selected=span)
    failed = json.loads(canonical(analysis.compare("amās", (AMAS,)).observations[0]))
    # With an explicit error the outcome is unavailable before any mapping check, so only the span contract
    # can refuse these reads.
    failed["error"] = failed["reason"]
    Observation.read_json(canonical(failed))
    for change in (
        {"selected": [0, 9]},
        {"selected": [3, 1]},
        {"query": {**failed["query"], "selected": [4, 2]}},
        {"query": {**failed["query"], "selected": [0, 9]}},
        {"query": {**failed["query"], "mapping": [{"original": [0, 1], "query": [1, 0]}]}},
        {"query": {**failed["query"], "mapping": [{"original": [2, 2], "query": [2, 2]}]}},
        # Ordered but not derived from the exact input: out of bounds, or an empty interval nothing deleted.
        {"query": {**failed["query"], "mapping": [{"original": [0, 1], "query": [0, 99]}]}},
        {"query": {**failed["query"], "mapping": [{"original": [0, 1], "query": [2, 2]}]}},
    ):
        with pytest.raises(ValueError):
            Observation.read_json(canonical({**failed, **change}))
    with pytest.raises(ValueError):
        Query.read_json(
            canonical(
                {"variant": "exact", "text": "ab", "selected": None, "mapping": [{"original": [0, 2], "query": [0, 9]}]}
            )
        )
    with pytest.raises(ValueError):
        MappedToken.read_json(canonical({"token_index": 0, "original": [3, 1], "query": [3, 1]}))


def test_forged_fingerprints_or_models_are_not_bound_to_the_configuration(
    library: tuple[Path, AnalysisConfiguration],
) -> None:
    resources, configuration = library
    result = compare(library, FakeRunner(lambda t: (t, (token(t, 0, "amo", "VERB", VERB),))), "amās", AMAS)
    assert result.outcome == "corroboration" and result.bound_to(configuration)
    for forged in (forge(result, "resources"), forge(result, "models")):
        # Mutually equal but wrong identities still read as a corroborating record.
        assert forged.outcome == "corroboration" and not forged.bound_to(configuration)
    other = build_configuration(resources, "perseus")
    assert not result.bound_to(other)


@pytest.mark.parametrize("control", ["communication", "termination", "refusal", "models", "resources"])
def test_isolation_and_resource_failures_are_unavailable(
    library: tuple[Path, AnalysisConfiguration], control: str
) -> None:
    from latinitas_cards.cltk_inspection import ProcessRefusal
    from latinitas_cards.cltk_isolation import Attempt

    refusal = ProcessRefusal(
        event="subprocess.Popen", audit_sha256="3" * 64, classification="unclassified", qualification_sha256=None
    )

    changes: dict[str, object] = {
        "communication": {"communication_attempts": (Attempt(event="socket.connect", detail="redacted"),)},
        "termination": {"termination": "worker exit -31"},
        "refusal": {"process_refusals": (refusal,)},
        # The configured package was not the one the worker loaded.
        "models": {"models": ("la/pos/perseus_nocharlm.pt",)},
        "resources": {},
    }[control]  # type: ignore[assignment]

    def analysis(t: str) -> tuple[str, tuple[object, ...]]:
        if control == "resources":
            (library[0] / "la" / "pos" / "ittb_nocharlm.pt").write_bytes(b"changed")
        return t, (token(t, 0, "amo", "VERB", VERB),)

    result = compare(library, FakeRunner(analysis, **changes), "amas", AMAS)  # type: ignore[arg-type]
    assert result.outcome == "unavailable"
    observation = result.observations[0]
    if control == "communication":
        assert observation.worker and observation.worker.network_attempts == 1


def test_comparison_reader_refuses_omitted_reordered_or_altered_observations(
    library: tuple[Path, AnalysisConfiguration],
) -> None:
    runner = FakeRunner(lambda t: (t, (token(t, 0, "amo", "VERB", VERB if t == "amas" else ""),)))
    raw = json.loads(canonical(compare(library, runner, "amās", AMAS)))
    first, second = raw["observations"]
    altered = {**second, "outcome": "incompatible"}
    for change in (
        {"observations": [first]},
        {"observations": [second, first]},
        {"observations": [first, altered]},
        {"outcome": "unknown"},
        {"configuration_sha256": "0" * 64},
    ):
        with pytest.raises(ValueError):
            ComparisonV2.read_json(canonical({**raw, **change}))


def test_package_preflight_resolves_dependencies_and_separates_identities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pinned_versions(monkeypatch)
    resources = synthetic_resources(tmp_path / "models")
    default, perseus = (build_configuration(resources, p) for p in ("default", "perseus"))
    assert [m.path for m in default.models] == [
        "la/depparse/ittb_nocharlm.pt",
        "la/lemma/ittb_nocharlm.pt",
        "la/mwt/ittb.pt",
        "la/pos/ittb_nocharlm.pt",
        "la/pretrain/conll17.pt",
        "la/tokenize/ittb_nocharlm.pt",
    ]
    assert digest(default) != digest(perseus) and default.resources_sha256 == perseus.resources_sha256
    assert AnalysisConfiguration.read_json(canonical(default)) == default
    raw = json.loads(canonical(default))
    changes: list[dict[str, object]] = [
        {"package": "proiel"},
        {"isolation": "linux-netns-seccomp/2"},
        {"extra": 1},
        {"models": []},
    ]
    for change in changes:
        with pytest.raises(ValueError):
            AnalysisConfiguration.read_json(canonical({**raw, **change}))
    missing = synthetic_resources(tmp_path / "partial", perseus=False)
    with pytest.raises(ProcessingUnavailable, match="missing"):
        build_configuration(missing, "perseus")
    (missing / "la" / "pretrain" / "conll17.pt").write_bytes(b"corrupt")
    with pytest.raises(ProcessingUnavailable, match="checksum"):
        build_configuration(missing, "default")
