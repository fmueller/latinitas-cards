"""Versioned independent rule/reference support for every displayed assertion of one comparison.

Analyzer observations and prepared queries are dependent hypotheses. They never supply, outvote or replace
independent support, and no status enables an automatic policy.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Literal, Self, overload

from pydantic import model_validator

from .acceptance_policy import ScopeCell
from .acceptance_records import Assertion, Binding, Check, Hash, Record, Text, Versions, canonical, decode_json, digest
from .claim_review import Evidence
from .cltk_execution import Combined, ComparisonV2, Interval, mapping_error
from .cltk_library import Comparison
from .form_evidence import attested_segmentation
from .latin_library import ProcessingUnavailable, attested_paradigms, bennett_sections
from .phrase_inputs import Features
from .production_evidence import BASELINE, SOURCE, EvidenceView, applicable, evidence_view, reference_evidence

PINNED_SOURCE = "Charles E. Bennett, New Latin Grammar"
# Analyzer outputs and derived resolutions are never independent references or human-review evidence.
DEPENDENT_SOURCES = frozenset({"bound-cltk-comparison", "cltk-resolution", "cltk-analysis"})
type Status = Literal["reference-resolved", "independently-supported", "unresolved", "unavailable"]
type Code = Literal[
    "reference_resolved", "analyzer_query_only", "isolation_unavailable", "independent_support_unresolved"
]
# Fixed, ordered explanations; recommendations, not acceptance evidence.
GUIDANCE: dict[Code, str] = {
    "reference_resolved": "Complete independent rule and reference support establishes every displayed assertion; "
    "the retained CLTK disagreement stays recorded and is not erased.",
    "analyzer_query_only": "The macron-stripped query is an analyzer-only hypothesis; it does not establish "
    "quantity, word identity or card text.",
    "isolation_unavailable": "Isolation, setup or analysis integrity blocked usable CLTK analysis; this is not a "
    "linguistic judgment, and human review cannot bypass it.",
    "independent_support_unresolved": "Independent linguistic support is missing or conflicting, so automatic "
    "acceptance stays withheld; reviewer assent alone does not supply it.",
}


def pinned(evidence: Sequence[Evidence], view: EvidenceView | None = None) -> tuple[bool, ...]:
    """Match Bennett sections, plus the installed production allowlist only under its explicit bounded view.

    Raises ValueError for a pinned-source item that is altered, unknown or unreadable.
    """
    sections = []
    for item in evidence:
        if item.source == PINNED_SOURCE:
            match = re.fullmatch(r"https://www\.gutenberg\.org/ebooks/15665#sect(\d+)", item.reference)
            if match is None:
                raise ValueError("unknown pinned reference section")
            sections.append(int(match.group(1)))
    try:
        expected = iter(bennett_sections(*sections))
    except (ProcessingUnavailable, ValueError) as error:
        raise ValueError(f"pinned reference unavailable: {error}") from None
    result = []
    production = None
    for item in evidence:
        is_pinned = item.source == PINNED_SOURCE
        if is_pinned and item != next(expected):
            raise ValueError("pinned reference content changed")
        if item.source == SOURCE and view is not None and view.revision != BASELINE:
            try:
                if production is None:
                    production = tuple(reference_evidence().values())
                if item not in production:
                    raise ValueError("unknown or altered production reference")
            except ProcessingUnavailable as error:
                raise ValueError(str(error)) from None
            is_pinned = True
        result.append(is_pinned)
    return tuple(result)


def applicable_references(
    assertions: Sequence[Assertion], view: EvidenceView | None = None
) -> dict[str, tuple[Evidence, ...]]:
    """Pinned references applicable to each displayed assertion, from its own bound values.

    Source, target and rendered labels apply only the attested table containing this lexeme's anchors and exact
    target cell (surface with quantities, features, rule); a displayed stem applies only its attested
    segmentation sections. Sections merely attached to every check, and any other assertion, apply to nothing.
    """
    if view is not None and view.revision != BASELINE:
        production = applicable(assertions, view)
        if production:
            return production
    try:
        values = {a.id: decode_json(a.value) for a in assertions if a.id in ("source", "target", "stem")}
        source, target = values.get("source"), values.get("target")
        if not isinstance(source, dict) or not isinstance(target, dict) or target.get("rule") is None:
            return {}
        features = Features.model_validate(target["features"])
        anchors = tuple(a["text"] for a in source["anchors"])
        paradigm = next(
            (
                p
                for p in attested_paradigms()
                if (p.rule, p.lemma, p.pos) == (target["rule"], source["lemma"], source["pos"])
                and tuple(c.surface for c in p.anchors) == anchors
                and any((c.surface, c.features) == (target["surface"], features) for c in p.cells)
            ),
            None,
        )
        if paradigm is None:
            return {}
        cell = (paradigm.evidence,)
        result: dict[str, tuple[Evidence, ...]] = {"source": cell, "target": cell, "rendered": cell}
        if "stem" in values:
            stem, references = attested_segmentation(paradigm.lemma, paradigm.pos, target["surface"], features)
            del result["rendered"]
            if stem is not None and values["stem"] == decode_json(canonical(stem)):
                result.update(stem=references, rendered=(*cell, *references))
        return result
    except (ProcessingUnavailable, ValueError, TypeError, KeyError):
        return {}


class ReferenceCommitment(Record):
    evidence: Evidence
    sha256: Hash
    assertion_ids: tuple[Text, ...]


class AssertionResolution(Record):
    assertion_id: Text
    assertion_sha256: Hash
    reference_sha256s: tuple[Hash, ...]
    result: Literal["pass", "fail", "unresolved"]
    reason: Text


class ResolutionBase(Record):
    format: Literal["latinitas-cltk-resolution"] = "latinitas-cltk-resolution"
    version: int
    comparison_sha256: Hash
    assertions_sha256: Hash
    checker_sha256: Hash
    reference_commitments: tuple[ReferenceCommitment, ...]
    assertions: tuple[AssertionResolution, ...]
    status: Status

    @model_validator(mode="after")
    def committed(self) -> Self:
        commitments = {c.sha256: c for c in self.reference_commitments}
        ids = {a.assertion_id for a in self.assertions}
        if not ids or len(ids) != len(self.assertions) or len(commitments) != len(self.reference_commitments):
            raise ValueError("resolution needs unique assertions and unique reference commitments")
        if any(c.sha256 != digest(c.evidence) or c.evidence.source in DEPENDENT_SOURCES for c in commitments.values()):
            raise ValueError("reference commitment is not a hashed independent reference")
        view = self.evidence_view if isinstance(self, ResolutionV2) else None
        flags = dict(zip(commitments, pinned(tuple(c.evidence for c in commitments.values()), view), strict=True))
        for sha, commitment in commitments.items():
            linked = tuple(a.assertion_id for a in self.assertions if sha in a.reference_sha256s)
            if not linked or commitment.assertion_ids != linked:
                raise ValueError("reference links must resolve to exactly their retained commitments")
        for assertion in self.assertions:
            if not set(assertion.reference_sha256s) <= set(commitments):
                raise ValueError("reference links must resolve to exactly their retained commitments")
            if assertion.result == "pass" and not any(flags[s] for s in assertion.reference_sha256s):
                raise ValueError("a passing assertion needs a pinned independent reference")
        supported = all(a.result == "pass" for a in self.assertions)
        if self.status != "unavailable" and (self.status == "unresolved") == supported:
            raise ValueError("resolution status does not follow from its assertion results")
        return self

    def follows(self, comparison: ComparisonV2) -> bool:
        """Bound to this comparison, with the status the frozen predicate assigns its raw outcome."""
        return self.comparison_sha256 == digest(comparison) and self.status == _status(
            comparison.outcome, all(a.result == "pass" for a in self.assertions)
        )

    def evidence(self) -> Evidence:
        return Evidence("cltk-resolution", digest(self), str(self.version), canonical(self).decode())


class Resolution(ResolutionBase):
    version: Literal[1] = 1


class ResolutionV2(ResolutionBase):
    version: Literal[2] = 2
    evidence_view: EvidenceView


def reuses_analysis(evidence: Iterable[Evidence], analysis: Iterable[Evidence]) -> bool:
    """Whether reviewer evidence carries retained analyzer output: a dependent source label, or a verbatim
    copy of a retained record's canonical text or digest. Paraphrase is not detectable here."""
    dependent = tuple(e for e in analysis if e.source in DEPENDENT_SOURCES)
    return any(
        item.source in DEPENDENT_SOURCES
        or any(
            marker in field
            for e in dependent
            for marker in (e.text, e.reference)
            for field in (item.text, item.reference)
        )
        for item in evidence
    )


def _status(outcome: Combined, supported: bool) -> Status:
    if outcome == "unavailable":
        return "unavailable"
    if not supported:
        return "unresolved"
    return "reference-resolved" if outcome == "disagreement" else "independently-supported"


@overload
def resolve(
    comparison: ComparisonV2,
    assertions: tuple[Assertion, ...],
    checks: tuple[Check, ...],
    checker_sha256: str,
) -> Resolution: ...


@overload
def resolve(
    comparison: ComparisonV2,
    assertions: tuple[Assertion, ...],
    checks: tuple[Check, ...],
    checker_sha256: str,
    *,
    binding: Binding,
    versions: Versions,
    cells: Sequence[ScopeCell],
    objective: object,
    presentation_config: dict[str, object] | None,
) -> ResolutionV2: ...


def resolve(
    comparison: ComparisonV2,
    assertions: tuple[Assertion, ...],
    checks: tuple[Check, ...],
    checker_sha256: str,
    *,
    binding: Binding | None = None,
    versions: Versions | None = None,
    cells: Sequence[ScopeCell] = (),
    objective: object = None,
    presentation_config: dict[str, object] | None = None,
) -> Resolution | ResolutionV2:
    """Apply the independent-authority predicate to one comparison; CLTK agreement never turns a check into pass."""
    from .pipeline_consumers import FormObjective, PhraseObjective

    view = None
    if binding is not None:
        if versions is None or not isinstance(objective, FormObjective | PhraseObjective):
            raise ValueError("bound resolution needs trusted scope")
        view = evidence_view(binding, versions, assertions, cells, objective, presentation_config)
        if checker_sha256 != versions.checker.split(":", 1)[1]:
            raise ValueError("resolution checker does not match scope")
    independent = {c.id: c for c in checks if c.method == "rule" and c.assertion_ids == (c.id,)}
    if binding is not None:
        from .acceptance import check_envelope

        independent = {
            a.id: check
            for a in assertions
            if (check := independent.get(a.id)) is not None
            and versions is not None
            and check.version == versions.checker
            and check.input_sha256
            == digest(check_envelope(binding, versions, "rule", (a,), reference_constraints=check.evidence))
        }
    proofs = tuple(
        dict.fromkeys(
            e
            for a in assertions
            if a.id in independent
            for e in independent[a.id].evidence
            if e.source not in DEPENDENT_SOURCES
        )
    )
    flags = dict(zip(proofs, pinned(proofs, view), strict=True))
    applicable = applicable_references(assertions, view)
    resolved = []
    for assertion in assertions:
        check = independent.get(assertion.id)
        references = tuple(e for e in check.evidence if e in flags) if check else ()
        result: Literal["pass", "fail", "unresolved"]
        if check is None:
            result, reason = "unresolved", "no_independent_check"
        elif check.result == "fail":
            result, reason = "fail", "independent_check_failed: " + "; ".join(check.objections or ("fail",))
        elif check.result != "pass":
            result, reason = (
                "unresolved",
                "independent_support_unresolved: " + "; ".join(check.objections or (check.result,)),
            )
        elif not any(flags[e] for e in references):
            result, reason = "unresolved", "no_pinned_reference"
        elif not applicable.get(assertion.id) or not set(applicable[assertion.id]) <= set(references):
            result, reason = "unresolved", "no_applicable_reference"
        else:
            result, reason = "pass", "independent_rule_with_pinned_reference"
        resolved.append(
            AssertionResolution(
                assertion_id=assertion.id,
                assertion_sha256=digest(assertion),
                reference_sha256s=tuple(digest(e) for e in references),
                result=result,
                reason=reason,
            )
        )
    linked = {digest(e): e for e in proofs}
    commitments = tuple(
        ReferenceCommitment(
            evidence=evidence,
            sha256=sha,
            assertion_ids=tuple(a.assertion_id for a in resolved if sha in a.reference_sha256s),
        )
        for sha, evidence in linked.items()
        if any(sha in a.reference_sha256s for a in resolved)
    )
    values = dict(
        comparison_sha256=digest(comparison),
        assertions_sha256=digest(assertions),
        checker_sha256=checker_sha256,
        reference_commitments=commitments,
        assertions=tuple(resolved),
        status=_status(comparison.outcome, all(a.result == "pass" for a in resolved)),
    )
    return (
        ResolutionV2.model_validate({**values, "evidence_view": view})
        if view is not None
        else Resolution.model_validate(values)
    )


def bound(evidence: Iterable[Evidence]) -> tuple[tuple[ComparisonV2, Resolution | ResolutionV2], ...]:
    """Pair every retained execution-v2 comparison with exactly one resolution that follows from it.

    Raises ValueError for an orphan, duplicate, missing or inconsistent record.
    """
    items = tuple(dict.fromkeys(evidence))
    comparisons = tuple(
        ComparisonV2.read_json(e.text) for e in items if e.source == "bound-cltk-comparison" and e.version == "2"
    )
    resolutions = tuple(
        (ResolutionV2 if e.version == "2" else Resolution).read_json(e.text)
        for e in items
        if e.source == "cltk-resolution" and e.version in ("1", "2")
    )
    if any(e.source == "cltk-resolution" and e.version not in ("1", "2") for e in items):
        raise ValueError("unsupported resolution version")
    if any(
        e.version == "2" and e != r.evidence()
        for e, r in zip((e for e in items if e.source == "cltk-resolution"), resolutions, strict=True)
    ):
        raise ValueError("resolution evidence commitment mismatch")
    by_comparison = {r.comparison_sha256: r for r in resolutions}
    if len(by_comparison) != len(resolutions) or set(by_comparison) != {digest(c) for c in comparisons}:
        raise ValueError("every comparison needs exactly one resolution")
    pairs = tuple((c, by_comparison[digest(c)]) for c in comparisons)
    if not all(r.follows(c) for c, r in pairs):
        raise ValueError("resolution does not follow from its comparison")
    return pairs


class Variant(Record):
    variant: Literal["exact", "macron-stripped"]
    query: str
    mapping: Literal["complete", "unavailable"]
    outcome: Comparison
    reason: Text


class ResolvedComparison(Record):
    exact: str
    selected: Interval
    comparison_sha256: Hash
    resolution_sha256: Hash
    raw_outcome: Combined
    status: Status
    variants: tuple[Variant, ...]
    reference_sha256s: tuple[Hash, ...]
    reasons: tuple[Text, ...]


class GuidanceItem(Record):
    code: Code
    explanation: Text


class ReportedCommitment(Record):
    sha256: Hash
    source: Text
    reference: Text
    version: Text


class ResolutionReport(Record):
    """Report field; card sides come first in every view and this evidence follows."""

    format: Literal["latinitas-cltk-resolution-report"] = "latinitas-cltk-resolution-report"
    version: Literal[1] = 1
    guidance_version: Literal["cltk-guidance/1"] = "cltk-guidance/1"
    configuration_sha256: Hash
    guidance: tuple[GuidanceItem, ...]
    comparisons: tuple[ResolvedComparison, ...]
    reference_commitments: tuple[ReportedCommitment, ...]

    @model_validator(mode="after")
    def fixed_guidance(self) -> Self:
        committed = {k.sha256 for k in self.reference_commitments}
        if (
            not self.comparisons
            or self.guidance != _guidance(self.comparisons)
            or any(
                c.status != _status(c.raw_outcome, c.status in ("reference-resolved", "independently-supported"))
                or not set(c.reference_sha256s) <= committed
                for c in self.comparisons
            )
        ):
            raise ValueError("cltk_guidance_mismatch")
        return self


def _guidance(comparisons: Sequence[ResolvedComparison]) -> tuple[GuidanceItem, ...]:
    present = {
        "reference_resolved": any(c.status == "reference-resolved" for c in comparisons),
        "analyzer_query_only": any(v.variant == "macron-stripped" for c in comparisons for v in c.variants),
        "isolation_unavailable": any(c.status == "unavailable" for c in comparisons),
        "independent_support_unresolved": any(c.status == "unresolved" for c in comparisons),
    }
    return tuple(GuidanceItem(code=code, explanation=text) for code, text in GUIDANCE.items() if present[code])


def report(
    evidence: Iterable[Evidence],
    *,
    binding: Binding | None = None,
    versions: Versions | None = None,
    assertions: tuple[Assertion, ...] = (),
    checks: tuple[Check, ...] = (),
    cells: Sequence[ScopeCell] = (),
    objective: object = None,
    presentation_config: dict[str, object] | None = None,
) -> ResolutionReport | None:
    """Report retained v1 structurally; rederive v2 scope and affirmative support from trusted current inputs."""
    pairs = bound(evidence)
    if not pairs:
        return None
    if len({c.configuration_sha256 for c, _ in pairs}) != 1:
        raise ValueError("comparisons belong to different configurations")
    for comparison, resolution in pairs:
        if not isinstance(resolution, ResolutionV2):
            continue
        if binding is None or versions is None:
            raise ValueError("v2 resolution report needs trusted scope")
        current = resolve(
            comparison,
            assertions,
            checks,
            resolution.checker_sha256,
            binding=binding,
            versions=versions,
            cells=cells,
            objective=objective,
            presentation_config=presentation_config,
        )
        if (
            resolution.evidence_view != current.evidence_view
            or resolution.assertions_sha256 != current.assertions_sha256
            or tuple((a.assertion_id, a.assertion_sha256) for a in resolution.assertions)
            != tuple((a.assertion_id, a.assertion_sha256) for a in current.assertions)
            or (resolution.status in ("reference-resolved", "independently-supported") and resolution != current)
        ):
            raise ValueError("v2 resolution report has stale scope or incomplete support")
    comparisons = tuple(
        ResolvedComparison(
            exact=c.exact,
            selected=c.selected,
            comparison_sha256=r.comparison_sha256,
            resolution_sha256=digest(r),
            raw_outcome=c.outcome,
            status=r.status,
            variants=tuple(
                Variant(
                    variant=o.query.variant,
                    query=o.query.text,
                    mapping="unavailable" if mapping_error(c.exact, c.selected, o.query) else "complete",
                    outcome=o.outcome,
                    reason=o.reason,
                )
                for o in c.observations
            ),
            reference_sha256s=tuple(dict.fromkeys(s for a in r.assertions for s in a.reference_sha256s)),
            reasons=tuple(dict.fromkeys(f"{a.assertion_id}: {a.reason}" for a in r.assertions if a.result != "pass")),
        )
        for c, r in pairs
    )
    commitments = {
        k.sha256: ReportedCommitment(
            sha256=k.sha256, source=k.evidence.source, reference=k.evidence.reference, version=k.evidence.version
        )
        for _, r in pairs
        for k in r.reference_commitments
    }
    return ResolutionReport(
        configuration_sha256=pairs[0][0].configuration_sha256,
        guidance=_guidance(comparisons),
        comparisons=comparisons,
        reference_commitments=tuple(commitments.values()),
    )
