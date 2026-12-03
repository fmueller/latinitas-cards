---
id: T-273-execute-adaptive-model-stages-within-durable
title: Execute adaptive model stages within durable shared bounds
status: completed
priority: high
spec_ref: specs/v0.5.0.md#cli-orchestration-and-provider-boundaries
dependencies:
    - T-272-prepare-bound-cltk-and-rule-evidence-for-adaptive
updated_at: "2026-12-03T00:01:53Z"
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

Delivered (consumes the frozen contract docs/v0.5.0-adaptive-model-chains.md, T-271 helpers and
T-272 preparation; no new recipe, policy authority or contract change):

- Runtime: new `adaptive_runtime` (`plan`: zero-call skip, `prepare`, `zero_call`, immutable root
  under `adaptive-tasks/`; `comparison_proof` = `latinitas-adaptive-comparison` v1 verified against
  call v3 records, the graph and, for every non-local stage, a stored permission's disclosed request).
  Profile v4 dispatches only proposal plus blind counter-check (`adaptive-proposal/1`,
  `adaptive-blind/1`); interpretation is unused and has no branch; rule-only cards make zero calls.
- Provider: `stage_graph` (hosted Agent stages two corrections, custom routes none), permission v5/v6
  (`graphs`, `requests`), call v3 `StageCall` with root/stage/step/parent hashes, joint card ceiling
  (6/18 hosted, 2/6 local/custom, lower bounds dominate), pre-send-only retries, abstention as a
  terminal unresolved outcome through chain, ledger and reconciliation. Old permissions never
  authorize graphs. Exact completed stages are reused without charge; a completed stage is never
  re-sent under other bindings (`completed_stage_binding_changed`); `max_output_tokens` is not a
  stage_id input (contract section 6). `--retry-unknown` is refused on v4.
- Orchestration/consumers: the temporary v4 refusal is lifted; v4 needs an execution-v2 record,
  applies `adaptive_versions` and folds `graph_commitments` into `config_sha256`; v1/v3 card, task,
  config (fixed checker digest) and wire bytes verified identical to the base.
- Fixed T-272 defect: `ContextualAnalysis.hypothesis` no longer digests per-dispatch timing, so
  identical preparations bind the same root.

Limits handed to T-274/T-275:
- Phrase alignment (code-owned, `ANSWERED_BY` in semantic_comparison): mapper `translation` answers
  every `translation-N`; `roles` answers `roles-N` only when every model reading gives one table;
  recognition `target-features` (one selected reading) and cloze `target-surface` answer the target
  component of the rule-proven `construction`. Existing source/meaning checks then decide; unreviewed
  wording stays unresolved. `target-contribution`, explanations and `rendered` are displayed prose,
  never model-checked, and keep their rule checks or whole-card human review. Agreement grants no
  acceptance (policy disabled). Several selected recognition readings stay unresolved
  (`unalignable_model_answer`). A recognition/cloze `semantic/construction` result compares only
  the target component the model answered; every other component is the card's own rule-proven value.
- Reference-solved cards would still record the per-recipe two-stage graph/Versions (unreachable
  today: real phrase `zero_call` returns None). The missing-endpoint skip
  (`adaptive_graph_requires_endpoints`) consumes a source-unit slot like `variant_limit`.
- Corrections are authorized by the disclosed root request plus the disclosed append rule, not
  per-correction body hashes. A resume with changed scope/graph reports the prerequisite reader's
  `prerequisite_artifact_invalid`, not the provider's clearer reason; nothing is sent.

Evidence: each fix observed red first (phrase counter-check crash, completed-stage re-send, empty
phrase alignment in the public recognition control);
graph-binding and hosted custom-route proof guards checked against mutants. Simplifier ran twice;
independent high-tier review (eight lane subagents, coordinator verification, four dedicated
verifier subagents, separate disposition verifier) found one blocker and five retained
non-blocking findings, all fixed or disclosed above. Focused tests, Ruff, format and mypy pass;
integrated Ruff → mypy → pytest and exact-head CI pending with T-275.
- 2026-12-02T23:14:41Z: verification pass
- 2026-12-03T00:01:53Z: verification pass
