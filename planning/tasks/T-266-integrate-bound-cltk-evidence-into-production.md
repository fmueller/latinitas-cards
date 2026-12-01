---
id: T-266-integrate-bound-cltk-evidence-into-production
title: Integrate bound CLTK evidence into production checks
status: todo
priority: high
spec_ref: specs/v0.5.0.md#cltk-backed-form-only-production
dependencies:
    - T-265-verify-the-integrated-rules-first-package-and
updated_at: "2026-12-01T00:16:01Z"
---

# T-266-integrate-bound-cltk-evidence-into-production Integrate bound CLTK evidence into production checks

## Description

Required CLTK integration, not a usefulness comparison. Implement the amendment's
finite comparison contract through the existing LatinLibrary protocol and reuse
annotation.analyze_cltk_word. Preserve legacy annotate and deck_evidence corroboration;
do not reuse annotate's first-token-only selection, pseudo-candidates or Ollama path.
Keep this entry task blocked until separate implementation authorization.

## Acceptance

- Analyze exact cue anchors and derived targets, not only objective.form. Bind aligned
  supplied readings, lemma/POS/features, exact and normalized input, CLTK/backend/model
  identifiers and resource/configuration fingerprints. Version strict evidence/analysis
  extensions explicitly; do not silently add fields to legacy readers.
- Use locked CLTK 2.5.1's stock Latin Stanza backend in an isolated CPU worker with
  STANZA_RESOURCES_DIR set before imports. Preflight and fingerprint the complete
  selected local model set, including depparse/dependencies. Deny network access and
  treat attempts as unavailable; no downloads, fallback analyzer or global CLTK patch.
  Record normalized text, withhold correctness-relevant normalization/alignment
  differences, and check fingerprints before/after analysis. Cache keys bind exact
  input and adapter/mapping/model/resource revisions; another resource directory's
  process-wide cache cannot leak into this run. Missing inputs/resources remain
  actionable unresolved outcomes. If the mechanism cannot satisfy these requirements,
  block consumers and propose a reviewed contract revision rather than substituting
  direct Stanza. T-269 owns setup permission and mandatory real-resource proof before
  its integrated acceptance; this task's fake-based focused completion is provisional.
- Implement compatible/unknown/incompatible/unavailable semantics and comparison-only
  normalization from the spec, including attested syncretism and missing features.
  Persist CLTK results in bound metadata and fold them into existing rule checks:
  compatible/unknown retain independently established results; incompatible/unavailable
  become unresolved. Do not add a nonpassing library check for unknown or call it
  agreement. CLTK is neither exhaustive, independent of its Stanza backend nor quantity
  authority. Every v3 LatinLibrary lookup selects this single version-bound adapter;
  v1/v2 retain their existing analyzer and corroboration semantics.
- Preserve exact source/macrons, legacy annotate, v0.4.0 German goldens, strict-format
  compatibility, custody and permissions. Base/default CI must not import CLTK.

## Verification Notes

Use implementing-changes: red/green public library/production tests, focused lint/type/
guards, simplification, independent review and installed hooks. Cover comparison outcomes,
alignment, normalization, stale resources/cache separation, zero offline network/provider
attempts and the real absent-package path. Default CI uses protocol fakes, not CLTK.
T-269 owns real-resource execution, final combined Ruff → mypy → pytest and exact-head CI;
no whole-suite-per-worker or per-task CI wait. No setup downloads/live calls authorized
by this planning task. Record focused candidate and integrated acceptance still pending.

## Implementation Notes

- 2026-11-30T23:31:33Z: Planning-only CLTK package: separate implementation authorization required after independent spec/package acceptance. Do not start product work or resource setup.
- 2026-12-01T00:16:01Z: Maintainer authorized the sequential T-266 through T-275 implementation loop, commit/push to main, and CPU-only CLTK/Stanza setup and Latin model downloads for T-269/T-275 via the approval dialog on 2026-12-01. Paid comparisons, private-card uploads, Anki writes and publication remain excluded.
