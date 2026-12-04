---
id: T-202-audit-v0-5-0-contract-and-implementation-drift
title: Audit v0.5.0 contract and implementation drift
status: completed
priority: medium
spec_ref: specs/v0.5.0.md#whole-spec-acceptance-and-final-checks
dependencies:
    - T-201-validate-real-pipeline-and-linux-anki-desktop
updated_at: "2026-12-04T19:14:42Z"
---

# T-202-audit-v0-5-0-contract-and-implementation-drift Audit v0.5.0 contract and implementation drift

## Description

Final drift checkpoint after features, held-out and real/native acceptance. Owner
compares code, schemas, CLI registry, docs and evidence to exact accepted spec/design
revisions. Structural coverage is a signal, not semantic acceptance.

## Acceptance

- Audit binding decision/reuse/provider/selection/ownership/curated/Anki contracts and
  exclusions. Inspect strict-reader upgrades, historical human decisions, identities,
  v0.4.0 German goldens and unchanged offline/deck workflows.
- Compare actual limits, hosted permission/data scope, no-network behavior, full-assertion
  and curated gates against agreed contracts, including negative controls and handoffs.
- Record drift with source/evidence revisions, impact and resolution. Explicitly reconcile
  approved design deltas. Unresolved release-impacting drift cannot pass.
- Fix prerequisites of remaining release work there or through tracked spec-anchored
  dependencies, not post-release follow-ups. Re-run affected scenarios after code
  fixes; T-204 owns the named package's final full mandatory chain.

## Verification Notes

For the 2026-12-04 limited release, audit the Bounded German Practical Acceptance
amendment and its finite automatic authority instead of demanding the deferred broad
held-out study. Check exact-cohort restriction and honest disabled/unqualified wider
scope in CLI, docs and policy. Historical study failures remain historical. T-204 is
the named package's final full-gate owner; use affected checks for intermediate fixes.

Run taskrail validate/coverage and inspect active spec; inspect semantic contracts/evidence
separately. Later contract changes require audit refresh before readiness/publication.
Record run timestamps, not committed gitignored artifact paths. Execution-isolation and
final-check rules remain binding.

## Implementation Notes

- 2026-12-04: Independently validated published base 13e7e4507dda5202d4b23b1e158c0404074e0363,
  active v0.5.0 and exact T-202 selector before starting this task. No successor selected.
  Audit candidate is docs/v050-t202-drift-audit.md; it maps binding contracts to source,
  accepted design deltas, T-200/T-201 evidence and explicit limitations.
- Corrected stale current-facing automatic-disabled/native-unexecuted claims in README,
  unreleased changelog and three workflow/handoff guides. No product, reference, spec,
  authority, historical receipt, human decision or golden changes. Recomputed implementation
  96387ec708eb8eb94b2e2e63698209e4ef64069f8a6fef7e741d490dafc3c9f2 and parsed registry
  9822e955a91411d12e6e4ac52f2a14abd8ebd54b561074df7f8e86d9af8a413d match acceptance.
- Focused checks: 168 contract/schema/CLI/legacy-golden cases, 42 provider/hosted/batch/
  sibling/curated/docs controls and 2 historical-profile cases passed with no skips;
  only the upstream anyio pytest deprecation warning. Whitespace and Taskrail validation
  passed. No full-suite run; integrated Ruff/mypy/pytest and release QA remain with T-204.
- Required simplification made no edits. Medium-risk independent conventional review used
  general and prose specialists plus a fresh adversarial verifier. Corrected two report
  wordings (historical omitted output limit; missing withdrawal-byte custody); dispositions
  verified, no findings remain. Review/checkpoint identities are recorded in the audit.
  Coordinator accepted audit artifact revision 1 and exact checkpoint patch SHA256
  b48f4bc1ef4ffeda5a1f9c23d41324751a44927a2a5ef6e72dc84da615ae048a on December 4,
  before verify/complete or delivery. Acceptance permits only this documentation-only
  task's lifecycle and focused main push; T-203/T-204 and blocked T-205 remain separate.
- 2026-12-04T19:14:42Z: verification pass
- 2026-12-04T19:14:42Z: Coordinator accepted exact documentation-only audit checkpoint before verification and delivery; focused checks passed with unchanged executable/authority. Integrated readiness remains with T204; no successor selected or started.
