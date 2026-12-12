---
id: T-289-replay-reconciled-offline-exports
title: Replay reconciled offline exports on unchanged resume
status: completed
priority: medium
spec_ref: specs/v0.5.0.md#cli-orchestration-and-provider-boundaries
dependencies: []
updated_at: "2026-12-12T23:10:50Z"
---

# T-289-replay-reconciled-offline-exports Replay reconciled offline exports on unchanged resume

## Description

After a whole-card review changes the selection, a reconciled export succeeds.
Plain offline resume then tries to publish the same cards again. Follow the
[resume contract](../../specs/v0.5.0.md#cli-orchestration-and-provider-boundaries)
without treating a prior receipt as review authority.

## Acceptance

- Unchanged resume reuses the matching reconciled receipt and original CSV.
- A changed card or its supporting evidence loses approval. Changed selections
  still require explicit reconciliation. Never overwrite an existing CSV.
- Exercise synthetic German and Latin annotations and card reviews offline.

## Verification Notes

- Reproduced an output collision on plain resume after `resume --reconcile-receipt`.
- Before the fix, plain resume after a separate reconciled `export` wrote a
  duplicate CSV. An index entry pointing to another valid receipt also passed.
- The offline example reviewed nine synthetic claims over three passages. The
  two corpus exports matched byte for byte. After two whole-card reviews, both
  resume commands reused the same two-row CSV. Editing the answer or replacing
  its supporting translation rejected the stale review and preserved the CSV.
- Ruff, mypy and 12 focused integration cases passed on source/test diff
  `4472dec5fdf6` against `ef8d2526`.
- On `64bb30ee` with the same source/test diff, Ruff and mypy passed. The full
  offline pytest run passed 4,496 tests and skipped 29 annotation/CLTK cases.

## Implementation Notes

Resume checks reconciled receipts against current handoffs before choosing one.
Two valid branches require an explicit receipt. Replaying a validated explicit
reconciliation restores its selection snapshot without publishing another CSV.
- 2026-12-12T23:10:50Z: verification pass
- 2026-12-12T23:10:50Z: Validated two-card replay and changed claims offline. Ambiguous reconciliations require an explicit receipt.
