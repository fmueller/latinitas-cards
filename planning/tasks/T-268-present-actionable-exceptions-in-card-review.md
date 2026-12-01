---
id: T-268-present-actionable-exceptions-in-card-review
title: Present actionable exceptions in card review packets
status: completed
priority: medium
spec_ref: specs/v0.5.0.md#shared-evidence-and-automatic-acceptance
dependencies:
    - T-267-version-form-only-production-and-presentation
updated_at: "2026-12-01T02:42:31Z"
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

- Report schema 5, packet v2 and Markdown presentation 2 lead exceptions with
  exact selected sides and fixed guidance, then captured assertions, binding,
  versions, analyzer comparisons, optional omissions and full review digest.
  Historical schemas 1–4 remain strict/read-only; report pairing is unchanged.
- Diagnostic provenance is independent of human decision checks and validates
  analysis metadata, current context, evidence-envelope and saved-stage
  commitments. Redaction collisions with exact sides or review context refuse
  publication. Acceptance, CLTK freshness, custody and approval writers are unchanged.
- Red/green: new compatible presentation test failed schema 4 versus 5 before
  implementation. Review corrections reproduced setup misclassification and
  tampered diagnostic provenance; deliberately regressed provenance, installed
  sibling and redaction checks also failed before restoration.
- Dedicated simplification and HIGH-risk independent conventional review completed
  with two correction rounds. All five confirmed findings were fixed: retained
  analyzer provenance after human withholding, analyze-only setup guidance,
  installed sibling guidance parity, redaction/digest integrity and diagnostic
  evidence-envelope binding. Independent outcome verification found no blockers.
- Final focused worker checks on 2026-12-01: Ruff and formatting passed; mypy
  passed for 266 files; 29 owner tests passed in 111.55s, 26 report/history/sibling
  tests in 149.00s, and 99 CLI/documentation contract tests in 6.69s. Six new
  parameterized cases were added, existing cases extended, no tests removed.
  An earlier source-changing run invalidated a fingerprint; the stable rerun passed.
- Both presentations were compared to current packet sides in rendered CommonMark.
  Six final synthetic views were inspected at 2x across setup, linguistic/hostile
  content and policy-only holds; no active resource elements or requests appeared.
- Mutation measurement exceeded the calibrated scope/budget; uncomment 3.7.0 was
  unavailable. No tooling/hook changes were made. Full integrated Ruff/mypy/pytest
  and exact-head CI acceptance remain pending with T-269; no policy enablement,
  real human attestation, accepted learning export, Anki operation or publication.
- 2026-12-01T02:42:20Z: verification pass
- 2026-12-01T02:42:31Z: Worker verification passed at 2026-12-01T02:42:20Z; 154 focused tests, Ruff/format/mypy and independent HIGH-risk review passed. Integrated full gate and exact-head CI remain pending T-269.
