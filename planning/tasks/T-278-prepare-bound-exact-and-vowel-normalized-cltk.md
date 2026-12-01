---
id: T-278-prepare-bound-exact-and-vowel-normalized-cltk
title: Prepare bound exact and vowel-normalized CLTK input
status: todo
priority: high
spec_ref: specs/v0.5.0.md#cltk-input-and-evidence-resolution
dependencies:
    - T-277-support-ordinary-python-cltk-with-verified-linux
updated_at: "2026-12-01T04:23:21Z"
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
