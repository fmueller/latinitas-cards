---
id: T-267-version-form-only-production-and-presentation
title: Version form-only production and presentation-bound assertions
status: completed
priority: high
spec_ref: specs/v0.5.0.md#cltk-backed-form-only-production
dependencies:
    - T-266-integrate-bound-cltk-evidence-into-production
updated_at: "2026-12-01T01:47:12Z"
---

# T-267-version-form-only-production-and-presentation Version form-only production and presentation-bound assertions

## Description

Deliver profile v3 presentation and source/target/rendered v2 assertions through existing
opt-in production recipes. Related anchors: shared-evidence-and-automatic-acceptance and
cli-orchestration-and-provider-boundaries. Reuse T-259 typed additions and T-263 Pydantic
AI execution; no duplicate migration, recipe expansion or mandatory prompt chain.

## Acceptance

- Profile v3 defaults production_presentation to answer-only and persists the resolved
  value; supported-details selects only the existing supported Stamm/Basis line. Freeze
  strict keys/defaults/effective serialization before report work. Explicitly discriminate
  ordinary/estimated processing and preserve custody/permission checks. v1/v2 accounting
  and rendering remain byte-identical; no silent conversion/resume or assumed generator.
- Build immutable assertions before eligibility. Use existing label claim kinds with
  versioned value protocols: source v2 binds confirmed field/anchor cue, lemma/POS and
  required morphology; target v2 binds requested features and independent reference
  surface; rendered v2 binds the full prompt/answer/labels. Source rule checking verifies
  field mapping plus attested paradigm lemma/POS/anchor features; target checking verifies
  its independently attested cell/quantity; rendered checking independently re-renders
  cue/target/deck feature terms and checks disclosure. Missing reference is unresolved;
  mismatch fails. No unrendered German gloss or stem claim in answer-only.
- Retain sense/valency checks when meaning selects a target or is taught. Record omitted
  optional objective explanations; never omit required caveats/disclosures to gain
  acceptance. Unsupported displayed details or ambiguous requested distinctions withhold.
  Consume bound CLTK evidence from T-266 using its specified rule-check result mapping;
  unknown needs separate complete rule/reference support, not analyzer agreement.
- Retain attested-lexeme automatic scope: porta/amō/bonus, not productive-class inference.
  Demonstrate positive eligibility only with attested cells in an isolated synthetic
  non-learning policy; ordinary disabled policy still withholds. Other words remain
  candidates needing applicable evidence or human review. Render laudant without an
  asserted lauda-plus-nt split; preserve amās/īnsulās/viās. Use independent reference
  quantity or a quantity-preserving cue anchor to reject vīās; absent that authority,
  remain unresolved, never normalize it into a pass. Reject laudānt/cue substitutions.
- Invalidate affected cache/digests on presentation/assertion/analyzer changes; preserve
  legacy human evidence/readers/receipts, development custody and managed-update rules.
  Rule-only cards make zero LLM calls, including checking/correction. Do not implement
  the later optional LLM-explanation flag or expand default recipe selection.

## Verification Notes

Use implementing-changes and focused public CLI tests for old/new profiles, both
presentations, missing optional versus required evidence, wrong quantities/cues, stale
bindings/reviews/custody, zero network/provider attempts and source preservation. Inspect
both rendered presentations. Keep simplification, independent review and installed hooks.
T-269 owns integrated full gate/CI and real-resource proof. No policy enablement, human
approval, provider calls or Anki writes.

## Implementation Notes

- 2026-12-01T01:47:04Z: verification pass
- 2026-12-01T01:47:12Z: Implemented strict v3 custody/presentation and independently supported source/target/rendered v2 assertions. Verification pass at 2026-12-01T01:47:04Z: focused Ruff/type/format gates, 58 integration/guard tests and 24 form/golden checks passed. Both browser presentations inspected. High-risk independent review and correction verification resolved stale pending/retained human evidence and missing/incomplete CLTK authority. No automatic-policy enablement or Anki operations. Integrated full gate, exact-head CI and real-resource proof remain pending with T-269.
