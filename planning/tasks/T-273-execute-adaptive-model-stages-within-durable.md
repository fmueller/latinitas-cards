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
- T-270 freezes interpretation unused for all recipes: v4 has only proposal and blind
  counter-check, with no dormant interpretation branch. Hosted Agent stages allow initial output plus two
  existing schema corrections; local/custom routes allow one output and zero corrections.
  Preserve existing terminal safety/domain errors, pre-send-only retries and no SDK retries.
  The frozen joint card ceiling is six sends/18 transport attempts for two hosted stages
  and two sends/six attempts for two local/custom stages; mixed-route and lower card/run/campaign/token/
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
- Integrate T-271's schema/mapper helpers with T-272's prepared evidence: apply
  adaptive_versions to v4 card Versions and fold graph_commitments into config_sha256
  with the frozen route, endpoint and analysis-configuration bindings. Extend remaining
  v3-only orchestration/consumer checks to v4 without changing historical semantics.
- Replace T-271's temporary current_cards v4 refusal only when the adaptive runtime is
  bound end to end. Render v4 cards through code-owned assembly in both presentations,
  preserving required caveats, quantities and cues; never dispatch legacy prompts or
  attach legacy Versions to v4 cards. T-271 owns the schemas/helpers, not this wiring.
- Treat a valid Abstained response as an unresolved linguistic outcome through run_chain,
  durable ledger records and reconciliation, not library_rejected_output, malformed
  output or an unknown transport call. Do not reprompt to shop for an answer or refund
  actual dispatches; preserve recorded bounds and charges.

## Verification Notes

Use implementing-changes: real installed Agent/local receiver tests for stage count,
correction success/exhaustion and route-specific limits; asymmetric blindness/root proof,
parent tampering, expiry, unknown/interruption, cap and cancellation, budget rejection
before send and recorded zero-call skips. Receiver counts and durable records prove
attempt/send bounds, not SDK usage alone. Keep focused checks/simplification/review/hooks;
T-275 owns final full gate/CI. No live providers or permission reuse.

## Implementation Notes

- Coordinator handoff after T-271: these acceptance clarifications consume T-270's
  frozen contract and T-271's delivered helpers. They assign the remaining runtime
  integration to T-273; no new recipe, policy authority or model call is authorized.
