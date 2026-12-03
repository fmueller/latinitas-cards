---
id: T-274-expose-adaptive-chain-provenance-and-safe-offline
title: Expose adaptive chain provenance and safe offline reuse
status: completed
priority: medium
spec_ref: specs/v0.5.0.md#outcome-reports-and-anki-acceptance-metadata
dependencies:
    - T-273-execute-adaptive-model-stages-within-durable
updated_at: "2026-12-03T01:21:24Z"
---

# T-274-expose-adaptive-chain-provenance-and-safe-offline Expose adaptive chain provenance and safe offline reuse

## Description

Expose v4 chains through existing public pipeline commands, JSON, review.md and terminal
summary. Related anchor: cltk-first-adaptive-model-chains. Reuse T-268 review presentation,
not another UI/report. Ownership: reporting, offline readers, stage reuse and user docs.

## Acceptance

- Show exact card sides, stage purpose/skips, attempts/corrections, evidence/resource/
  prompt/schema versions, reused results and fixed actionable reason text. Distinguish
  format failure, unsupported/wrong Latin, missing resources, budget/permission denial,
  request-byte-limit and not evaluated. No invented confidence or agreement-as-truth.
- Preserve review.md beside JSON, short counts/paths, pure JSON stdout, escaping,
  digest-bound pairing and whole-card review semantics. Version changed strict records;
  legacy profiles/packets remain read-only and independently inspectable. No transferred
  approval, rewritten charge/failure history or fabricated human evidence.
- Resume/reconciliation/inspection/export are zero-network. Changed original evidence,
  contextual resources, prompt/schema/mapper/graph/profile invalidates affected reuse,
  comparison proofs and human digests. Rollback disables new v4 dispatch while preserving
  attempts/charges and old readers; never relabel new output as legacy success.
- Document runnable v4 opt-in/profile examples, all recipe/route coverage, setup/resources,
  actual correction/call limits and why schema validity is not Latin correctness. No
  nonexistent generator command, broadened default recipe or policy/native enablement.

## Verification Notes

Use implementing-changes with focused public CLI JSON/review/inspect/resume tests on
current/legacy fixtures, both presentations, hostile text, stale/broken pairs, resource/
prompt changes and stopped unknown chains. Inspect rendered Markdown and actual sides;
assert zero provider calls in offline operations. Keep simplification/review/hooks;
T-275 owns final combined gate/CI. No approval or destination writes.

## Implementation Notes

Delivered (consumes the frozen docs/v0.5.0-adaptive-model-chains.md and T-273's runtime; no new recipe,
policy authority, generator command or contract change):

- Report schema 7 adds `adaptive_chain` to profile-v4 card rows (null elsewhere; a chain on a v1-v3 record
  or a schema 1-6 report is rejected). New `adaptive_report` derives it offline from the recomputed graph
  (bound by `config_sha256`), the stored root, the call v3 ledger and the card's stage rows: recipe
  contract, mapper, graph/producer/analyzer/analysis-configuration/root/registry/stage-request identities,
  card bounds, registry sources and kinds, zero-call skip and, per stage, purpose, prompt, schema/endpoint/
  route digests, correction/retry limits, state, fixed reason code, reuse, sends, corrections, transport
  attempts and call IDs. One fixed status with pinned explanation/action separates zero_call, agreement,
  latin_contradiction, unresolved (incl. abstention), format_failure, unsupported_latin, missing_resources,
  budget_or_permission_denied, request_byte_limit, unknown_outcome and not_evaluated; authority is always
  `not_acceptance`; no confidence. Preparation prose never reaches the report.
- review.md shows the chain after reason/action for each listed v4 card, untrusted values only in code
  spans; the terminal summary counts statuses. Pairing, pure JSON stdout, whole-card review, eligibility,
  charges and history are unchanged. A later single-stage write restores each card's saved zero-call skip
  from its card-bound stage record; a resumed failed stage keeps its original reason, a refused hosted
  correction keeps its refusal's class.
- Runnable v4 opt-in docs (docs/grammar-pipeline.md): profile construction, execution-v2 resources,
  route/correction table incl. hosted custom routes, bounds, permissions v5/v6, missing_token_bound,
  --retry-unknown refusal, reuse/invalidation, rollback (new v3 run) and why schema validity/agreement are
  not Latin correctness.

Limits handed to T-275: offline reads, resume reuse and changed-graph no-resend are tested publicly;
review-packet/export under a network guard, a committed resource-change invalidation test and a public
`adaptive_graph_requires_endpoints` test are not. Changed resources were probed in scratch only (analysis
unavailable, reviewed_sha256 changed, no sends). Restored skips have null reuse; after a resource change the
chain still shows the old root digests (what was sent). reference_solved_phrase stays unreachable; a
changed scope may report prerequisite_artifact_invalid; v4 refuses --retry-unknown.

Evidence: new public test red on base (missing module/schema 6); new unit status table red on 8 cases
before the review fixes; skip restoration and the hostile-chain test checked against deliberate regressions.
Simplifier ran twice (scoped second pass). Independent high-tier review: coordinator plus seven read-only
lanes dispatched by the main agent (no nested fan-out), coordinator disposition verification twice; ~13
confirmed findings fixed, none blocking open; deferrals above. Focused: Ruff, format, mypy (283 files);
21 unit tests; affected set (adaptive_runtime_test.py, pipeline_review_test.py, schema test, unit) run on
the final tree. One earlier combined run had 6 failures only because a simplifier edited src mid-run (the
checker digest binds config); stable reruns passed. Tests: +1 unit file (21 cases), +1 public test (2
params), assertions extended in 4 tests, none removed. Integrated Ruff -> mypy -> pytest and exact-head CI
pending with T-275.
- 2026-12-03T01:21:24Z: verification pass
