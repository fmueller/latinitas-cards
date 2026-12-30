---
id: T-316-skip-needless-assessment-in-pipeline-exports
title: Skip needless assessment in pipeline exports
status: todo
priority: high
spec_ref: specs/v0.5.1.md#delegated-agent-review
dependencies:
    - T-315-inspect-whole-collection-exports
updated_at: "2026-12-30T19:35:56Z"
---

# T-316-skip-needless-assessment-in-pipeline-exports Skip needless assessment in pipeline exports

## Description

Since T-285, pipeline exports are slower also if no delegated review is used. `_agents_accept` in
`pipeline_consumers.py` assesses a card completely to find out whether a delegated decision accepts
it, also if the card has no delegated side. It runs several times for each card, and each
assessment reads and hashes the source files of the package.

`test_full_output_and_receipt_bound_batches` took 244 seconds on `2a0b4b2`. It took 160 seconds in
a copy that returns `None` at once for a card without a delegated side. On `bf11665`, before
T-285, it took about 200 seconds. In a sample, `implementation_digest` used 65% of the time.

## Acceptance

- For a card without a delegated side, `_agents_accept` assesses nothing and returns `None`, as it
  does today after the assessment.
- Accepted cards, receipts, CSV files, reasons and exit codes stay the same with and without
  delegated decisions. No golden changes.
- No assessment is stored and used again after files could have changed: an export must still
  notice a decision, policy or program file that changes while it runs.
- The time of the test above is recorded before and after the change on one machine.

## Verification Notes

Run the pipeline export, receipt and delegated review tests. Leave the full suite to CI. No new test
is needed if the existing ones cover cards with and without a delegated side.

## Implementation Notes

- It runs after T-315 and before T-216. It changes package code, so T-296 and the release QA run
  on the result.
- Not in this task: other repeated assessments, which existed before T-285.
