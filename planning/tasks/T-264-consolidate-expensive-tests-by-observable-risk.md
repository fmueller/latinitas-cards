---
id: T-264-consolidate-expensive-tests-by-observable-risk
title: Consolidate expensive tests by observable risk
status: completed
priority: medium
spec_ref: specs/v0.5.0.md#whole-spec-acceptance-and-final-checks
dependencies:
    - T-260-route-new-claims-and-write-safe-grouped-review
    - T-261-add-explicit-whole-card-human-review-through-the
    - T-263-adopt-the-approved-pydantic-ai-boundary
updated_at: "2026-11-29T20:07:17Z"
---

# T-264-consolidate-expensive-tests-by-observable-risk Consolidate expensive tests by observable risk

## Description

F7 of approved Rules-first card plan revision 8 (base c007067). Task creation is not execution authorization. Own only a measured slow test cohort and justified test/helper moves, not product behavior or acceptance policy. Read-only profiling may occur earlier, but edits wait for F3/F4/F6 and their test-file handoffs. Q18=A: if actual Pydantic AI adoption stalls on a declined/delayed control decision, this task waits; no current-transport pruning detour.

## Acceptance

- Measure the scoped cohort before editing with matched Python/worker configuration; record runner/load limits. Do not treat earlier T240 timing under different load as a matched benchmark. No arbitrary speedup or test-count quota. A negative finding permits no deletion.
- Keep public happy paths and distinct consequential failures: wrong Latin/cues, unsupported/ambiguous evidence, stale/tampered state, source identity, input preservation, permissions/budgets, unknown outcomes and no hidden network sends. Maintain real integration/E2E seam checks.
- Consolidate redundant cross-products and move truly isolated parser/model checks to unit tests. Give keep/remove/move reasons, cases and matched runtime before/after. Use a few discriminating deletion/regression probes showing retained tests reject the consequential wrong implementation, not an exhaustive mutation campaign.
- Retain CI Python 3.13/3.14 and unit → integration → E2E gates. No skip/quarantine, weakened assertions, changed production behavior, branch protection changes or cancellation of unrelated CI to manufacture green. Shared tests have one writer at a time.
- Proposed full-migration amendment: preserve the actual Agent-owned public-path and corrective-chain boundaries introduced by revised T-263. Keep a successful typed correction, exhausted correction budget across restart, terminal safety failure with zero follow-up sends, expired/insufficient authority and 16,384-byte request-limit denial before correction, unknown-stop and blind-history independence. Fast pure validators belong in unit tests; a small set of local-receiver/process tests must still prove actual send counts and durable presend order. Do not replace these seams with mocked Agent success or delete library-retry controls as redundant with application tests.

## Verification Notes

After authorization use implementing-changes with focused cohort and regression probes plus relevant lint/types/guards. Report unmeasured coverage honestly. F8 runs one full final integrated Ruff/mypy/pytest chain and verifies final CI; workers do not each wait for CI or rerun the entire suite.

## Implementation Notes

- 2026-11-29T20:07:17Z: verification pass
