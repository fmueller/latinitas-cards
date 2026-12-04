"""Resolution v1: complete independent support resolves a retained disagreement; nothing else does."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from cltk_fakes import FakeRunner, pinned_versions, synthetic_resources, token

from latinitas_cards.acceptance_records import Assertion, Check, canonical, digest
from latinitas_cards.claim_review import Evidence
from latinitas_cards.cltk_configuration import build_configuration
from latinitas_cards.cltk_execution import CLTKAnalysisV2, ComparisonV2
from latinitas_cards.cltk_library import ComparedReading
from latinitas_cards.cltk_resolution import GUIDANCE, Resolution, bound, report, resolve
from latinitas_cards.form_evidence import attested_segmentation
from latinitas_cards.latin_library import bennett_sections
from latinitas_cards.phrase_inputs import Features

AMAS = ComparedReading(
    lemma="amō",
    pos="verb",
    features=Features(person="2", number="singular", tense="present", mood="indicative", voice="active"),
)
VERB = "Mood=Ind|Number=Sing|Person=2|Tense=Pres|VerbForm=Fin|Voice=Act"
(BENNETT,) = bennett_sections(101)
DECK = Evidence("confirmed-deck-mapping", "synthetic/v", "1", "amō, amāre")
CHECKER = "c" * 64
PRESENT_2S = Features(person="2", number="singular", tense="present", mood="indicative", voice="active")
SOURCE = {"version": 2, "lemma": "amō", "pos": "verb", "cue": "amāre", "anchors": [{"text": "amō"}, {"text": "amāre"}]}
TARGET = {"version": 2, "surface": "amās", "features": PRESENT_2S.model_dump(), "source_role": "derived"}


def claims(*, with_caveat: bool = False, **target: object) -> tuple[Assertion, ...]:
    """Displayed source/target/rendered values; only the attested cell they display is an applicable reference."""
    values = {
        "source": SOURCE,
        "target": {**TARGET, "anchors": [], "rule": "regular-first-present-active/1", **target},
        "rendered": {"version": 2, "answer": "amās"},
    }
    caveat = Assertion(
        id="caveat-0", kind="explanation", value="Plain caveat", selected_sense=None, alternatives=(), evidence=()
    )
    labels = tuple(
        Assertion(id=name, kind="label", value=json.dumps(value), selected_sense=None, alternatives=(), evidence=())
        for name, value in values.items()
    )
    return (*labels, caveat) if with_caveat else labels


ASSERTIONS = claims()


def check(name: str, result: str = "pass", *evidence: Evidence) -> Check:
    return Check(
        id=name,
        assertion_ids=(name,),
        method="rule",
        version="1",
        result=result,  # type: ignore[arg-type]
        evidence=evidence or (DECK, BENNETT),
        alternatives=(),
        objections=() if result == "pass" else ("synthetic_open",),
        input_sha256="0" * 64,
    )


COMPLETE = tuple(check(a.id) for a in ASSERTIONS)


@pytest.fixture
def analyze(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    pinned_versions(monkeypatch)
    resources = synthetic_resources(tmp_path / "models")
    configuration = build_configuration(resources, "default")

    def run(exact: str, answer, **proof: object) -> ComparisonV2:  # type: ignore[no-untyped-def]
        runner = FakeRunner(answer, None, **proof)
        return CLTKAnalysisV2(configuration, resources, runner=runner).compare(exact, (AMAS,))

    return run


def adverb_then_verb(text: str):  # type: ignore[no-untyped-def]
    return text, (token(text, 0, "amo", "VERB", VERB) if text == "amas" else token(text, 0, "amas", "ADV"),)


def verb(text: str):  # type: ignore[no-untyped-def]
    return text, (token(text, 0, "amo", "VERB", VERB),)


def roundtrip(resolution: Resolution) -> Resolution:
    assert Resolution.read_json(canonical(resolution)) == resolution
    return resolution


def test_complete_independent_support_resolves_a_retained_disagreement(analyze) -> None:  # type: ignore[no-untyped-def]
    comparison = analyze("amās", adverb_then_verb)
    assert comparison.outcome == "disagreement"
    resolution = roundtrip(resolve(comparison, ASSERTIONS, COMPLETE, CHECKER))
    assert resolution.status == "reference-resolved"
    assert [a.result for a in resolution.assertions] == ["pass"] * 3
    # The complete proof set is committed; a pass additionally needs the digest-pinned reference.
    assert [c.evidence for c in resolution.reference_commitments] == [DECK, BENNETT]
    assert resolution.comparison_sha256 == digest(comparison) and resolution.follows(comparison)
    # The raw disagreement and both observations stay in the bound comparison.
    assert [o.outcome for o in comparison.observations] == ["incompatible", "compatible"]


@pytest.mark.parametrize(
    "checks,reason",
    [
        ((*COMPLETE[:2], check("rendered", "unresolved")), "independent_support_unresolved"),
        ((*COMPLETE[:2], check("rendered", "fail")), "independent_check_failed"),
        (COMPLETE[:2], "no_independent_check"),
        ((*COMPLETE[:2], check("rendered", "pass", DECK)), "no_pinned_reference"),
    ],
)
def test_missing_or_conflicting_support_leaves_every_outcome_unresolved(analyze, checks, reason) -> None:  # type: ignore[no-untyped-def]
    for answer in (adverb_then_verb, verb):
        comparison = analyze("amās", answer)
        resolution = roundtrip(resolve(comparison, ASSERTIONS, checks, CHECKER))
        # An agreeing analyzer never turns a failed or unresolved independent check into pass.
        assert resolution.status == "unresolved"
        rendered = resolution.assertions[2]
        assert rendered.result != "pass" and rendered.reason.startswith(reason)


def test_analyzer_output_is_never_an_independent_reference(analyze) -> None:  # type: ignore[no-untyped-def]
    comparison = analyze("amās", verb)
    dependent = comparison.evidence()
    # The adaptive analyzer hypothesis shares the same backend: never an independent reference either.
    hypothesis = Evidence("cltk-analysis", "0" * 64, "latinitas-cltk-contextual-analysis/1", '{"text":"amās"}')
    checks = tuple(check(a.id, "pass", DECK, dependent, hypothesis) for a in ASSERTIONS)
    resolution = resolve(comparison, ASSERTIONS, checks, CHECKER)
    assert resolution.status == "unresolved"
    assert [c.evidence for c in resolution.reference_commitments] == [DECK]
    forged = json.loads(canonical(resolve(comparison, ASSERTIONS, COMPLETE, CHECKER)))
    forged["reference_commitments"][0]["evidence"] = json.loads(canonical(dependent))
    forged["reference_commitments"][0]["sha256"] = digest(dependent)
    for row in forged["assertions"]:
        row["reference_sha256s"] = [digest(dependent)]
    with pytest.raises(ValueError, match="independent reference"):
        Resolution.read_json(canonical(forged))


def test_corroboration_and_unknown_still_need_complete_support(analyze) -> None:  # type: ignore[no-untyped-def]
    corroborated = analyze("amas", verb)
    unknown = analyze("amas", lambda t: (t, (token(t, 0, "amo", "VERB", ""),)))
    assert (corroborated.outcome, unknown.outcome) == ("corroboration", "unknown")
    for comparison in (corroborated, unknown):
        assert resolve(comparison, ASSERTIONS, COMPLETE, CHECKER).status == "independently-supported"
        assert resolve(comparison, ASSERTIONS, COMPLETE[:2], CHECKER).status == "unresolved"


@pytest.mark.parametrize(
    "answer,proof",
    [
        (lambda t: "backend crashed", {}),
        (verb, {"established": False}),
        (verb, {"communication_attempts": ({"event": "socket.connect", "detail": "redacted"},)}),
    ],
)
def test_unavailable_analysis_is_not_bypassed_by_complete_support(analyze, answer, proof) -> None:  # type: ignore[no-untyped-def]
    comparison = analyze("amās", answer, **proof)
    assert comparison.outcome == "unavailable"
    assert roundtrip(resolve(comparison, ASSERTIONS, COMPLETE, CHECKER)).status == "unavailable"


def test_altered_or_unknown_pinned_reference_is_refused(analyze) -> None:  # type: ignore[no-untyped-def]
    comparison = analyze("amās", verb)
    for wrong in (replace(BENNETT, text=BENNETT.text + " amāssimus"), replace(BENNETT, reference="§101")):
        with pytest.raises(ValueError, match="pinned reference"):
            resolve(comparison, ASSERTIONS, tuple(check(a.id, "pass", wrong) for a in ASSERTIONS), CHECKER)


def test_retained_resolution_tampering_is_refused(analyze) -> None:  # type: ignore[no-untyped-def]
    disagreement = analyze("amās", adverb_then_verb)
    corroboration = analyze("amas", verb)
    raw = json.loads(canonical(resolve(disagreement, ASSERTIONS, COMPLETE[:2], CHECKER)))
    mutations: tuple[dict[str, object], ...] = (
        {"status": "reference-resolved"},
        {"assertions": raw["assertions"][:2] * 2},
        {"assertions": []},
        {"reference_commitments": []},
        {"reference_commitments": raw["reference_commitments"] * 2},
        {"unexpected": True},
    )
    for mutation in mutations:
        with pytest.raises(ValueError):
            Resolution.read_json(canonical({**raw, **mutation}))
    orphan = json.loads(canonical(raw))
    orphan["reference_commitments"][0]["assertion_ids"] = ["source"]
    with pytest.raises(ValueError, match="reference links"):
        Resolution.read_json(canonical(orphan))
    # Re-bound to another comparison: internally valid, but its status does not follow that outcome.
    supported = resolve(corroboration, ASSERTIONS, COMPLETE, CHECKER)
    rebound = Resolution.read_json(
        canonical({**json.loads(canonical(supported)), "comparison_sha256": digest(disagreement)})
    )
    assert not rebound.follows(disagreement)
    with pytest.raises(ValueError, match="does not follow"):
        bound((disagreement.evidence(), rebound.evidence()))


def test_every_comparison_needs_its_own_resolution(analyze) -> None:  # type: ignore[no-untyped-def]
    first, second = analyze("amās", adverb_then_verb), analyze("amas", verb)
    one, two = (resolve(c, ASSERTIONS, COMPLETE, CHECKER) for c in (first, second))
    evidence = (first.evidence(), one.evidence(), second.evidence(), two.evidence())
    assert [r.status for _, r in bound(evidence)] == ["reference-resolved", "independently-supported"]
    for missing in (
        (first.evidence(), one.evidence(), second.evidence()),
        (first.evidence(), one.evidence(), two.evidence()),
    ):
        with pytest.raises(ValueError, match="exactly one resolution"):
            bound(missing)
    with pytest.raises(ValueError, match="exactly one resolution"):
        bound(
            (
                *evidence,
                replace(one.evidence(), text=canonical(resolve(first, ASSERTIONS, COMPLETE[:2], CHECKER)).decode()),
            )
        )
    with pytest.raises(ValueError, match="versioned keys"):
        bound((first.evidence(), replace(one.evidence(), version="2")))
    unsupported = replace(one.evidence(), version="3")
    with pytest.raises(ValueError, match="unsupported resolution version"):
        bound((first.evidence(), unsupported))


def test_report_field_has_fixed_ordered_guidance(analyze) -> None:  # type: ignore[no-untyped-def]
    resolved = analyze("amās", adverb_then_verb)
    unavailable = analyze("vias", lambda t: "backend crashed")
    pairs = ((resolved, COMPLETE), (unavailable, COMPLETE))
    field = report(e for c, checks in pairs for e in (c.evidence(), resolve(c, ASSERTIONS, checks, CHECKER).evidence()))
    assert field is not None
    assert [g.code for g in field.guidance] == ["reference_resolved", "analyzer_query_only", "isolation_unavailable"]
    assert all(g.explanation == GUIDANCE[g.code] for g in field.guidance)
    assert [(c.raw_outcome, c.status) for c in field.comparisons] == [
        ("disagreement", "reference-resolved"),
        ("unavailable", "unavailable"),
    ]
    assert [v.query for v in field.comparisons[0].variants] == ["amās", "amas"]
    assert report((DECK,)) is None
    changed = json.loads(canonical(field))
    changed["guidance"] = changed["guidance"][::-1]
    with pytest.raises(ValueError, match="cltk_guidance_mismatch"):
        type(field).read_json(canonical(changed))


def test_fully_mapped_split_is_resolved_only_with_complete_support(analyze) -> None:  # type: ignore[no-untyped-def]
    def split(text: str):  # type: ignore[no-untyped-def]
        if text == "amas":
            return verb(text)
        return text, (token(text[:2], 0, "am", "VERB"), token(text[2:], 2, "ās", "PART"))

    comparison = analyze("amās", split)
    assert comparison.outcome == "disagreement"
    assert comparison.observations[0].reason.startswith("segmentation_disagreement")
    assert resolve(comparison, ASSERTIONS, COMPLETE, CHECKER).status == "reference-resolved"
    assert resolve(comparison, ASSERTIONS, COMPLETE[:2], CHECKER).status == "unresolved"


def test_report_rows_must_follow_their_raw_outcome_and_commitments(analyze) -> None:  # type: ignore[no-untyped-def]
    unavailable = analyze("amās", lambda t: "backend crashed")
    field = report((unavailable.evidence(), resolve(unavailable, ASSERTIONS, COMPLETE, CHECKER).evidence()))
    assert field is not None
    raw = json.loads(canonical(field))
    row = raw["comparisons"][0]
    forged = {**row, "status": "reference-resolved"}
    orphan = {**row, "reference_sha256s": ["e" * 64]}
    for comparisons, guidance in (
        ([forged], [{"code": c, "explanation": GUIDANCE[c]} for c in ("reference_resolved", "analyzer_query_only")]),
        ([orphan], raw["guidance"]),
    ):
        with pytest.raises(ValueError, match="cltk_guidance_mismatch"):
            type(field).read_json(canonical({**raw, "comparisons": comparisons, "guidance": guidance}))


@pytest.mark.parametrize(
    "target",
    [
        # Passing role rule without a paradigm reference; the check still carries shared pinned sections.
        {"rule": None, "source_role": "present_1s"},
        # An authentic pinned table that does not contain this lexeme's exact cell.
        {"surface": "laudās"},
        {"surface": "amas"},
        {"features": PRESENT_2S.model_copy(update={"person": "3"}).model_dump()},
    ],
)
def test_shared_pinned_sections_are_not_applicable_references(analyze, target) -> None:  # type: ignore[no-untyped-def]
    comparison = analyze("amās", adverb_then_verb)
    meaning = bennett_sections(20, 23, 63, 101)
    checks = tuple(check(a.id, "pass", DECK, *meaning) for a in ASSERTIONS)
    assert resolve(comparison, ASSERTIONS, checks, CHECKER).status == "reference-resolved"
    resolution = resolve(comparison, claims(**target), checks, CHECKER)
    assert resolution.status == "unresolved"
    rows = {a.assertion_id: a for a in resolution.assertions}
    assert rows["target"].result == "unresolved" and rows["target"].reason == "no_applicable_reference"


def test_a_plain_text_caveat_keeps_label_applicability_and_stays_unresolved(analyze) -> None:  # type: ignore[no-untyped-def]
    comparison = analyze("amās", adverb_then_verb)
    assertions = claims(with_caveat=True)
    rows = {a.assertion_id: a for a in resolve(comparison, assertions, COMPLETE, CHECKER).assertions}
    assert [rows[n].result for n in ("source", "target", "rendered", "caveat-0")] == ["pass"] * 3 + ["unresolved"]


@pytest.mark.parametrize("altered", [False, True])
def test_a_displayed_stem_applies_only_its_own_attested_segmentation(analyze, altered) -> None:  # type: ignore[no-untyped-def]
    comparison = analyze("amās", adverb_then_verb)
    stem, segmentation = attested_segmentation("amō", "verb", "amās", PRESENT_2S)
    assert stem is not None and segmentation
    # The altered stem moves the boundary (amās = am + ās): same surface, different displayed claim.
    parts = [{"role": "stem", "text": "am"}, {"role": "personal-ending", "text": "ās"}]
    value = {**stem, "components": parts} if altered else stem
    shown = Assertion(
        id="stem", kind="label", value=canonical(value).decode(), selected_sense=None, alternatives=(), evidence=()
    )
    assertions = (*ASSERTIONS, shown)
    checks = tuple(check(a.id, "pass", *dict.fromkeys((DECK, BENNETT, *segmentation))) for a in assertions)
    resolution = resolve(comparison, assertions, checks, CHECKER)
    rows = {a.assertion_id: (a.result, a.reason) for a in resolution.assertions}
    if altered:
        assert resolution.status == "unresolved"
        assert rows["stem"] == rows["rendered"] == ("unresolved", "no_applicable_reference")
        assert rows["source"][0] == rows["target"][0] == "pass"
    else:
        assert resolution.status == "reference-resolved"
        assert {result for result, _ in rows.values()} == {"pass"}
