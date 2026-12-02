---
id: T-279-resolve-cltk-disagreements-with-independent
title: Resolve CLTK disagreements with independent reference evidence
status: completed
priority: high
spec_ref: specs/v0.5.0.md#cltk-input-and-evidence-resolution
dependencies:
    - T-278-prepare-bound-exact-and-vowel-normalized-cltk
updated_at: "2026-12-02T10:18:48Z"
---

# T-279-resolve-cltk-disagreements-with-independent Resolve CLTK disagreements with independent reference evidence

## Description

Resolve non-exhaustive CLTK disagreements with complete independent applicable support,
and expose the distinction through current report/review paths without granting authority.

## Acceptance

- Preserve raw outcomes and all variants. Only the frozen complete independent rule/reference
  predicate can resolve incompatible observations. Check exact displayed source/cue, target,
  required sense/roles, quantity and caveats; independent fail/unresolved cannot become pass
  from model agreement. Preserve attested finite scope, genuine ambiguity and disabled policy.
- Unavailable resources/isolation, attempted communication, missing/corrupt/stale/incomplete
  analysis and unsafe alignment are non-bypassable, including human-review record/read/
  retained/export routes. Linguistic gaps withhold automatic acceptance but retain existing
  whole-card human review requiring fresh independent support for every displayed assertion.
  Resolve multiple source/target and fully mapped segmentation disagreements per comparison.
  Do not confuse raw disagreement with inability to analyze. No vote-counting or model-derived
  independent references; reviewer assent alone cannot repair missing linguistic evidence.
- Version and bind complete resolution/proof/reference commitments, configured observations,
  mappings and resources into cached analysis, whole-card digests, provenance readers and
  export. Exercise altered/removed variant, changed config/isolation/reference, old approvals
  and retained-reader attacks. Preserve historical behavior and current custody restrictions.
- Add fixed, versioned guidance for reference-resolved disagreement, normalized query,
  setup/isolation failure and unresolved linguistic support in report.json, review.md and
  short terminal summaries. Exact card sides stay first; full evidence/digest follows.
  Recommendations are not acceptance evidence; pure JSON, escaping, report pairing and
  legacy readers remain. No approve-all or Anki/learning export/policy enablement.
- Public synthetic controls distinguish complete attested support with a disagreeing
  analyzer from missing/conflicting support, wrong quantities and unavailable analysis.
  Inspect answer-only/supported-details review states; preserve original named probes'
  actual outcomes. T-269 consumes the final candidate for independent real-resource QA.

## Verification Notes

Use implementing-changes red/green behavioral tests, dedicated simplification, independent
high-risk evidence/security review and installed hooks. Focused gates only; T-269 owns
Ruff→mypy→full pytest and exact-head matrix. No real human attestation or qualification.

## Implementation Notes

- Implemented resolution v1 (`cltk_resolution.py`, predicate `independent-complete/1`): each execution-v2
  source/target comparison gets one strict resolution record. A retained disagreement (including a fully mapped
  token split and several per card) is `reference-resolved` only when every displayed assertion has a passing
  independent rule check citing a digest-validated Bennett section; corroboration/unknown with that support is
  `independently-supported`; otherwise `unresolved`; unavailable stays `unavailable`. Analyzer comparisons,
  prepared queries and resolutions are never references or human-review evidence (label, verbatim text or
  digest). Raw observations and outcomes are retained unchanged; no vote, no policy enablement.
- Bindings: `_analyze` stores comparison + resolution evidence (reuse context already binds checker, versions,
  rule evidence and comparison identity); the acceptance reader pairs every comparison with exactly one
  resolution that follows its outcome and binds checker, assertion set/order and committed references to the
  current passing checks. Human decisions may cover `unresolved` linguistic gaps with fresh evidence; unavailable
  analysis is refused on record, retained provenance, preview and export routes; old approvals are invalidated by
  changed analysis/isolation via existing digests.
- Report schema 6 adds `cltk_resolution` (configuration hash, raw/resolved outcomes, query variants and mapping
  status, comparison/resolution digests, reference commitments, reasons) with fixed `cltk-guidance/1` codes in
  contract order; review.md shows exact sides first, then guidance, then evidence/digests; the terminal summary
  counts codes. Schemas 1-5 and execution-v1 behaviour are unchanged.
- Review: dedicated simplifier (2 passes); independent high-risk lanes (authority semantics, persisted
  data/readers, tests/claims/docs) dispatched from the coordinator because nested fan-out was unavailable, then
  an independent disposition verifier. Fixed: terminal guidance order, relabelled analyzer output as review
  evidence, report-row consistency, untested provenance guard and reader clauses, missing split/wrong-quantity/
  changed-isolation controls, docs wording, weak isolation assertion. Two items first deferred were
  corrected after the parent withheld acceptance (see the correction note below). Comment-hygiene skipped: uncomment 3.7.0 not installed.
- Focused gates for the first delivery: Ruff/format, mypy, whitespace and guard suites passed; the broad
  focused pytest run (1476 passed, 1 failed after a mid-run source edit) was not a clean final-bytes gate and is
  superseded by the correction run below. The review candidate snapshot also differed from the delivered diff
  (a later test and docstring edit), so that review covered a near-final, not the exact delivered, delta. Hosted/isolation suites
  were not touched or run. Full Ruff -> mypy -> pytest chain and exact-head matrix pending with T-269/T-275.
- 2026-12-02T09:33:12Z: verification pass
- Correction (parent withheld acceptance): the human route keeps corroboration/unknown review even with a
  failed check, but no longer accepts a raw disagreement when any independent assertion fails; unavailable,
  setup and integrity failures stay refused. Reference applicability is now assertion-specific:
  `applicable_references` maps source/target/rendered to the attested paradigm containing the exact target
  cell and a displayed stem only to its own attested segmentation; shared constraint sections and caveats apply
  to nothing. `resolve` and the acceptance reader both require applicable references within the committed
  ones. Tests: shared-section, caveat and stem applicability units; a human-route matrix (corroboration/unknown
  with fail accepted, disagreement gap accepted, disagreement fail refused on record and by the retained reader
  after a simulated guard-skipping writer; fail cases are monkeypatched branch counterexamples, not real
  wrong-quantity inputs); a forged laudō shared-section resolution withheld. Each guard removal was caught by
  mutation. Simplifier pass plus two independent reviews (authority/applicability; tests/claims) found no
  blocking issue; required stem-branch coverage was added; optional items taken: shorter changelog, caveat note.
- Correction gate on the final correction bytes (diff from 145c945 sha256 2f27c1b2...e40a, no edits during the
  run): Ruff format/check and mypy (275 files) clean; tests/unit + grammar_pipeline, production_presentation,
  pipeline_human_review, pipeline_review, cltk_evidence, corpus_output and e2e at `-n 6`: 1489 passed, 0 failed,
  0 skipped. A later changelog-only edit reran its consuming docs/release tests. Hosted/isolation suites were not
  touched or run; the full Ruff -> mypy -> pytest chain and exact-head matrix remain with T-269/T-275.
- 2026-12-02T10:18:48Z: verification pass
