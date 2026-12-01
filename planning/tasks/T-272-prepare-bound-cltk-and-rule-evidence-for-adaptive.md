---
id: T-272-prepare-bound-cltk-and-rule-evidence-for-adaptive
title: Prepare bound CLTK and rule evidence for adaptive chains
status: todo
priority: high
spec_ref: specs/v0.5.0.md#cltk-first-adaptive-model-chains
dependencies:
    - T-271-replace-model-facing-stringified-claims-with-typed
updated_at: "2026-12-01T00:01:36Z"
---

# T-272-prepare-bound-cltk-and-rule-evidence-for-adaptive Prepare bound CLTK and rule evidence for adaptive chains

## Description

Prepare immutable original evidence for all v4 model stages. Reuse T-266's required
CLTK adapter and T-269 real-resource baseline; extend contextual wiring rather than
inventing another analyzer. Ownership: preparation, contextual alignment and cache binding.

## Acceptance

- Populate exact source/target/mapping/sense/roles/features, supported quantity/cue
  constraints and original evidence with applicable rules/references and CLTK. Treat
  model-visible analyzer readings as hypotheses/shared dependency, not independent truth.
  Exclude protected expected references from every prepared model-visible projection.
- Implement a versioned contextual-analysis contract alongside single-token LatinLibrary:
  analyze exact full phrase text, align backend words to constituent character spans and
  apply v3 comparison categories to contextual lemma/POS/features. Do not compare isolated
  guesses as contextual evidence. Preserve all supplied readings, unknowns and attested
  syncretism; normalization/splits/merges preventing exact alignment withhold. No fabricated
  exhaustive analyses, new role/quantity authority or productive-class coverage.
- Extend the accepted execution-v2 preparation/mapping to full phrases, preserving exact
  source bytes and all exact/prepared observations. Fully covering mapped segmentation
  disagreements may use the same per-comparison independent reference resolver;
  out-of-span or incomplete mappings remain unavailable. Do not copy isolated-token
  evidence into contextual assertions or duplicate the single-token implementation.
- Every v4 library lookup uses CLTK with exact input, normalization, backend/resources,
  mapping and configuration bindings. Preserve offline local-resource/no-download control,
  fingerprint changes/cache separation and existing legacy analyzer behavior. Missing/
  incompatible resources or unresolved evidence never trigger LLM fallback.
- Apply frozen zero-call/interpretation predicates without using model output to decide
  that a fact was independently established. Zero-call phrase eligibility needs complete
  reference/rule support for every rendered claim, still subject to disabled policy.

## Verification Notes

Use implementing-changes with focused public preparation/alignment/permission tests,
including contextual versus isolated syncretic readings, repeated forms/roles, Unicode
offsets, missing features, hostile/held-out evidence, stale resources and zero denied
communication attempts. Local capability probes remain distinct under execution v2.
Default CI uses protocol fakes, never optional CLTK imports; T-275 owns actual contextual
CLTK execution and final combined gate/CI. Retain simplification/review/hooks. No setup
downloads or model execution authorized by this task's planning.

## Implementation Notes
