---
id: T-268-present-actionable-exceptions-in-card-review
title: Present actionable exceptions in card review packets
status: todo
priority: medium
spec_ref: specs/v0.5.0.md#shared-evidence-and-automatic-acceptance
dependencies:
    - T-267-version-form-only-production-and-presentation
updated_at: "2026-11-30T23:31:24Z"
---

# T-268-present-actionable-exceptions-in-card-review Present actionable exceptions in card review packets

## Description

Simplify existing review.md/review packets, not a new format or GUI. Related anchors:
cltk-backed-form-only-production and outcome-reports-and-anki-acceptance-metadata.
Reuse T-260/T-261 reporting and whole-card review ownership.

## Acceptance

- Each exception leads with exact selected-presentation front/back, a fixed reason-code
  explanation and recommended action. No LLM writes recommendations. Put references,
  analyzer provenance, assertions and full reviewed_sha256 below. Distinguish setup,
  linguistic uncertainty, policy-only holds and optional omissions; every withheld card
  stays inspectable. Recommendations are neither decisions nor acceptance evidence.
- Preserve review.md beside report.json, short terminal counts/paths, pure JSON stdout,
  source escaping, digest-bound report pairing and read-only historical report behavior.
  Version changed packet/review presentations and any additive strict-format metadata;
  no silent rewrite of legacy v1 packets. Compare displayed fronts/backs to current CLI
  packets for both v3 presentations and exercise old-version readers.
- Whole-card review applies to the complete current assertion set and digest. Profile,
  analyzer or content changes need fresh packets/checks. Never transfer approval,
  rewrite history, fabricate attestation or add approve-all. Routine automatic acceptance
  still needs separate qualification/enablement. Preserve custody and managed-update
  permissions; do not export accepted learning cards or import into Anki.

## Verification Notes

Use implementing-changes with focused public report/review tests: setup/linguistic/
policy-only exceptions, omissions, hostile escaping, stale/malformed pairs, old JSON and
packet compatibility. Inspect rendered Markdown and exact sides. Retain simplification,
independent review and installed hooks. T-269 owns final full gate/CI; no native writes
or human attestations.

## Implementation Notes
