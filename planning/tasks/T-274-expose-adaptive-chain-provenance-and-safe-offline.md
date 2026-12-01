---
id: T-274-expose-adaptive-chain-provenance-and-safe-offline
title: Expose adaptive chain provenance and safe offline reuse
status: todo
priority: medium
spec_ref: specs/v0.5.0.md#outcome-reports-and-anki-acceptance-metadata
dependencies:
    - T-273-execute-adaptive-model-stages-within-durable
updated_at: "2026-12-01T00:01:36Z"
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
