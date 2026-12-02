---
id: T-278-prepare-bound-exact-and-vowel-normalized-cltk
title: Prepare bound exact and vowel-normalized CLTK input
status: completed
priority: high
spec_ref: specs/v0.5.0.md#cltk-input-and-evidence-resolution
dependencies:
    - T-277-support-ordinary-python-cltk-with-verified-linux
updated_at: "2026-12-02T06:15:32Z"
---

# T-278-prepare-bound-exact-and-vowel-normalized-cltk Prepare bound exact and vowel-normalized CLTK input

## Description

Wire execution-v2 analysis configuration and exact/normalized query provenance
through the existing CLTK adapter, worker and preparation path. No new analyzer framework.

## Acceptance

- Implement the frozen strict config/CLI/execution-v2 path, package selection, complete
  model/dependency preflight and resource/cache identities. Default new v3 preparations
  to v2; retain old execution/profile readers and behavior without silent upgrade or
  incompatible resume.
- Analyze exact input first, always followed by one NFD/macron-removal/NFC variant when different;
  skip an identical second query. Preserve original/source/rendered bytes, all attempted
  outputs and an independently validated exact/query character-span correspondence.
  Unexpected correctness-relevant backend normalization and unmappable outputs remain
  unavailable. Fully covering mapped splits/merges are disagreements for the reference
  resolver. Apply the frozen per-comparison combination rule, retaining all observations.
  No arbitrary repair/case conversion/quantity inference or cherry-picking. Preparation
  produces traceable analyzer evidence, not an independent eligibility or quality claim.
- Cover precomposed/decomposed macrons, repeated words and Unicode offsets; wrong vīās,
  laudānt and changed cue/source cannot be legitimized by query normalization. The adapter
  supplies hypotheses only; complete source/target/quantity support is a separate owner.
- Bind configuration, originals, query variants/mapping, package/resources, isolation and
  implementation versions through permission/config/analysis identities. Changed inputs
  or resources invalidate affected caches and decisions. No stale historical approval or
  custody transfer. Unsupported configuration fails closed, no model/package escalation.
- Preserve single-token production ownership here; T-272 owns contextual production wiring
  and T-275 its real full-phrase proof. Diagnostic sentence runs do not implement or prove
  contextual card acceptance. Every model-visible v4 projection still excludes protected
  references and treats all variants as dependent hypotheses.
- After isolation and configuration are implemented, execute the frozen diagnostic manifest
  once through the ordinary-Python execution-v2 worker, including supported package override.
  Provision at most one alternative CPU Latin package separately before offline execution.
  Bind runtime/isolation/package/resource identities, all inputs/outputs and fixed scores.
  Preserve failures/inconclusive results and default-retaining selection rules; no tuning
  or resetting the twenty-four-analysis budget. Diagnostic sentence runs remain diagnostic;
  T-269 must reconfirm any adopted package through the final public production workflow.

## Verification Notes

Use implementing-changes with focused public preparation/reuse/worker tests and real
configuration smoke proof. Test old/new artifact strictness, mutation/normalization boundaries
and permission refusal. Simplify/review/verify dispositions; final combined acceptance T-269.

## Implementation Notes

- Implemented execution v2 in `cltk_configuration.py` (strict analysis configuration v1, exact-package
  Stanza preflight with automatic MWT and transitive dependencies, isolated worker protocol) and
  `cltk_execution.py` (exact-then-macron-stripped queries, cluster span mapping, retained observations,
  per-comparison combination, strict comparison/observation readers). `pipeline run --analysis-config`
  prepares new profile-v3 runs as execution v2 with `run/analysis-config.json`; v1/v2 profiles refuse it and
  existing execution-v1 records read and behave as before. The configuration hash binds the provider/permission
  config digest, model-task binding, analyzer version (with current resource fingerprint), analysis reuse
  context and required-analysis check. Single-token production only; contextual wiring stays with T-272 and
  resolution/reporting with T-279.
- New v3 preparation now requires `--library-resources` and the pinned CPU annotate extra, as the frozen
  preflight requires; existing v3 tests run through a synthetic resource tree and a fake isolated runner.
- Independent high-tier review (general/Python, isolation/trust, persisted data, claims/tests): blocker fixed —
  re-analysis churned analysis bytes and orphaned human reviews because timing/raw streams fed the reuse context;
  reuse now binds a stable outcome identity while evidence keeps raw records (regression test added). Also fixed:
  cache requires matching worker configuration, docs drift, five missing refusal/precedence controls. Deferred
  low findings: retained-reader resource/model recheck (T-279), empty input crash, reconcile re-read,
  per-card fingerprint cost, stricter Stanza resolver mirror/Span bounds (all fail closed).
- Diagnostic run exposed and fixed a pre-existing shared adapter crash: UD `Mood=Imp` mapped to `imperfect`.
  Remaining hardening (per-key legal values or unavailable on unmappable features) is deferred.
- Frozen diagnostic `cltk-input-diagnostic/1` (manifest sha256 `fd7d116682ad7f92d920eb97b39c3a5b1a4ce45d202dbe90cb97c9bceeb9606c`)
  executed once, 24/24 invocations, pre-dispatch fsynced ledger. Ordinal 8 (default D08) finished but its parent
  derivation crashed; it consumed its slot, was not redispatched or rescored, and the one recorded resume ran the
  remaining 16 under the repaired mapping (default configuration differs only by checker digest). Scores: default
  positive disagreement+unknown 4, corroboration 5, unavailable D08; perseus 2, 7, none; both raw-corroborate
  negatives D07/D08; D12 default corroboration, perseus disagreement. Selected: default retained (D08/default result
  missing). Diagnostic only; no package adoption, policy or contextual acceptance; T-269 reconfirms.
- Focused gates on the final candidate: Ruff/format (677 files), mypy (273), whitespace pass; focused suites
  402 passed, 22 resource skips, 3 parallel-load timing failures in unchanged hosted-agent/T-277 isolation tests
  that pass alone 2/2. Full Ruff -> mypy -> pytest chain and exact-head CI matrix pending with T-269/T-275.
- 2026-12-02T06:15:32Z: verification pass
