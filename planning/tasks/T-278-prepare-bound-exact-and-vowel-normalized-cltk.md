---
id: T-278-prepare-bound-exact-and-vowel-normalized-cltk
title: Prepare bound exact and vowel-normalized CLTK input
status: completed
priority: high
spec_ref: specs/v0.5.0.md#cltk-input-and-evidence-resolution
dependencies:
    - T-277-support-ordinary-python-cltk-with-verified-linux
updated_at: "2026-12-02T08:01:41Z"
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
  cache requires matching worker configuration, docs drift, five missing refusal/precedence controls.
- Diagnostic run exposed and fixed a pre-existing shared adapter crash: UD `Mood=Imp` mapped to `imperfect`.
- Coordinator correction (the earlier "deferred, all fail closed" note was wrong: empty input crashed, and
  forged retained records with mutually equal wrong fingerprints/models could corroborate): empty or
  whitespace-only input and an empty macron-stripped query are unavailable observations with an explicit error
  and no dispatch. Span fields (`MappingUnit.original`, query selections, mapped token spans) are nonempty
  (`start < end`); observation and query selections are bounded by their own text, and within a retained
  comparison every mapping unit and token span is bounded by its text (queries must equal the re-prepared set).
  The acceptance consumer requires every analyzed observation's resource fingerprints and loaded models to equal
  the run's analysis configuration, requires the analyzer version (computed when the analyzer is built) to carry
  the configured resource fingerprint, which it does only when a fresh preflight of the resources reproduces the
  run configuration exactly (so edited models, package or fingerprints fail), and refuses v1 comparison records
  in an execution-v2 run; every provider entry point, including reconciliation, revalidates
  `analysis-config.json`. UD features map per key, so a value of another key stays a raw alternative instead of
  crashing; this also applies to execution-v1 analysis, where such values previously crashed.
  Accepted clarification of frozen section 4 (coordinator, 2026-12-02; recorded in the contract's sections 2
  and 4): retained `exact` may be empty with selection `[0, 0]` or whitespace-only with an ordinary in-bounds
  selection, and `MappingUnit.query` may be `[0, 0]` only where macron removal deletes a whole leading sequence;
  these records are unavailable with an explicit error and that query is never dispatched. Every retained
  observation's query, even with an error, must equal the query prepared from its exact input and selection, and
  every mapping query interval must lie within its query text, so non-derived or out-of-bounds mappings are
  refused at readback. When NFC joins characters across sequences (e.g. Hangul jamo) the stripped mapping is
  retained incomplete and unavailable instead of with out-of-bounds intervals.
  A macron-stripped query that leaves only whitespace (e.g. from exact input `" \u0304"`) is likewise unavailable and never
  dispatched (it previously crashed the worker request).
  Per-analyzer cost: building an analyzer now preflights the configured package (model hashing) in addition to
  the tree fingerprint: 1.4 s versus 0.33 s for the fingerprint alone on the real default resources, per analyzer.
- Correction review (separate Task lanes; dispositions checked by separate verifiers): general, data-integrity
  and test/claims lanes. Fixed: a v1 record standing in for v2 evidence, a consistently edited config/execution
  claiming foreign resources or models (the latter found by a verifier; also open at HEAD), span/explicit-error
  checks that no test could fail, misleading test comments and overstated note wording. Final verifier: all
  four required behaviors hold; coverage limits: package-/checker-only config edits verified by probe only, and
  resource-fingerprint forgery covered at unit level only.
- Correction focused gates: Ruff/format (677 files), mypy (273), whitespace pass; `tests/unit` plus
  cltk_evidence/production_presentation/pipeline_review/grammar_pipeline/corpus_output at `-n 6`: 1427 passed
  in 11m38s; hosted_agent and cltk_isolation serially with real default resources: 169 passed, 0 skipped in
  3m06s (the earlier `-n 6` timing failures do not occur serially). Full chain and exact-head matrix stay with
  T-269/T-275; the 24-run diagnostic budget was not reused.
  These checks establish consistency and provenance of retained records, not authenticity. Remaining limit:
  run directories are not authenticated, so a writer who copies the correct fingerprints and
  models can still fabricate a corroborating record; closing that needs authenticated records, out of scope.
  Scoped support limit: the `resolve_models` mirror reads explicit package MWT and `md5` only; the frozen
  default/perseus resources.json (sha256 `86e3410a…`) conform (explicit MWT, entry keys `md5`/`dependencies`).
  Per-card resource fingerprint cost is unchanged.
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
- 2026-12-02T06:22:05Z: verification fail
- 2026-12-02T07:30:02Z: verification pass
- Follow-up provenance correction after f24eed3 (coordinator acceptance of the section 4 clarification):
  retained observations must carry the prepared query; non-reversible NFC joins keep an empty mapping; Query
  bounds mapping intervals; whitespace-only stripped queries are unavailable. Each change was test-first and
  verified by separate subagents (provenance; mapping bounds with randomized Unicode probes and unchanged Latin
  mappings; whitespace queries); simplifier made no changes. Focused checks on the final src/tests diff
  (sha256 4814e6a0...): Ruff/format (677), mypy (273); cltk_execution/cltk_library unit plus cltk_evidence,
  production_presentation and pipeline_review integration at `-n 4`: 91 passed in 59s. The earlier 1427 + 169
  gates were not rerun for this validator-only change.
- 2026-12-02T08:01:41Z: verification pass
