---
id: T-273-execute-adaptive-model-stages-within-durable
title: Execute adaptive model stages within durable shared bounds
status: todo
priority: high
spec_ref: specs/v0.5.0.md#cli-orchestration-and-provider-boundaries
dependencies:
    - T-272-prepare-bound-cltk-and-rule-evidence-for-adaptive
updated_at: "2026-12-01T00:01:36Z"
---

# T-273-execute-adaptive-model-stages-within-durable Execute adaptive model stages within durable shared bounds

## Description

Execute T-270's frozen recipe graph using T-271 contracts and T-272 preparation.
Related anchor: cltk-first-adaptive-model-chains. Ownership: orchestration, shared
ledger/permission/attempt identities and the existing isolated transport bridge.

## Acceptance

- Rule-only work makes zero calls. Otherwise run proposal plus independent counter-check,
  with an interpretation stage only if the frozen matrix admits it. Do not construct
  unused transfer machinery. Interpretation/proposal use the configured proposal route;
  checker uses counter_check, original evidence/root task and no generated hypotheses,
  proposal text/rationales/objections or model-selected source subset.
- At most three model stages/card. Hosted Agent stages allow initial output plus two
  existing schema corrections; local/custom routes allow one output and zero corrections.
  Preserve existing terminal safety/domain errors, pre-send-only retries and no SDK retries.
  Global maximum is nine sends/27 transport attempts; lower route/card/run/campaign/token/
  dollar/deadline bounds dominate. No fallback/escalation or linguistic answer-shopping.
- Reserve/record each actual dispatch durably before send with root/stage/step/parent
  hashes and shared counters/deadline. Skips do not consume imaginary calls or refund
  prior reservations. Unknowns stop the affected route; failed/interrupted chains cannot
  restart or reset budgets, and reconciliation never dispatches. Reuse only exact valid
  completed stages without charging/re-sending them as new work.
- New bounded graph permission discloses initial exact root body, immutable cross-stage
  constructors/allowed data, scope/routes/settings and worst-case bounds. Hash/persist each
  actual descendant and validate permission/expiry/remaining budget before every attempt.
  Hypothesis transfer, when admitted, is bounded IDs as untrusted data only; original
  checker scope cannot shrink. Corrections contain only their own stage history/feedback.
  Old permissions cannot authorize new graphs. Enforce credential screening, 16,384-byte
  cap, parent-enforced timeouts/cancellation and existing worker transport restrictions.

## Verification Notes

Use implementing-changes: real installed Agent/local receiver tests for stage count,
correction success/exhaustion and route-specific limits; asymmetric blindness/root proof,
parent tampering, expiry, unknown/interruption, cap and cancellation, budget rejection
before send and recorded zero-call skips. Receiver counts and durable records prove
attempt/send bounds, not SDK usage alone. Keep focused checks/simplification/review/hooks;
T-275 owns final full gate/CI. No live providers or permission reuse.

## Implementation Notes
