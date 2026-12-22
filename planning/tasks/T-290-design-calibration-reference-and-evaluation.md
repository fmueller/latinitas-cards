---
id: T-290-design-calibration-reference-and-evaluation
title: Design calibration reference and evaluation contract
status: todo
priority: medium
spec_ref: specs/v0.5.1.md#evidence-proposals-and-reviewed-calibration
dependencies:
    - T-206-design-deck-workflow-follow-up-contracts
updated_at: "2026-12-22T00:40:00Z"
---

# T-290-design-calibration-reference-and-evaluation Design calibration reference and evaluation contract

## Description

Design FR-2's reference source, calibration rules and evaluation in one document,
`docs/v0.5.1-calibration-plan.md`. Build on T-206's draft contracts and on the reference
limits recorded for v0.5.0. This task does not implement or approve anything.

## Acceptance

- Compare at most five reference candidates, including the Bennett and Wiktionary
  material already bundled, by coverage, citation, licence and redistribution rights.
  Recommend one, or a user-supplied schema, or record "no usable reference".
- Define sample selection, pattern scope, claim classes, held-out cases, pass criteria
  and exclusions in one evaluation design. Say who judges the examples and what makes
  that judgment independent; the maintainer decides whether agent judges qualify.
- Choose how calibrated cards get export receipts: pipeline export, or an adapter for
  `generate --profile`.
- Stop after one design and the candidate limit. "No usable reference" or "not
  evaluable" completes this task with its reasons. List each decision T-291 has to
  make, and record the document's SHA-256 in this task's Implementation Notes.

## Verification Notes

Check quotations, licences and coverage against the sources themselves. No judge run,
acquisition of paid material or private data. T-185 records why v0.5.0's broader study
stopped; do not repeat its open-ended scope. If T-207 later changes a shared contract
this design uses, recheck the affected part.

## Implementation Notes
