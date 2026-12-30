---
id: T-316-skip-needless-assessment-in-pipeline-exports
title: Skip needless assessment in pipeline exports
status: completed
priority: high
spec_ref: specs/v0.5.1.md#delegated-agent-review
dependencies:
    - T-315-inspect-whole-collection-exports
updated_at: "2026-12-30T20:20:28Z"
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

### Result

- `_agents_accept` returns `None` at once for a card without a delegated side. A card with one is still assessed at each
  call, and nothing is stored.
- `test_full_output_and_receipt_bound_batches` took 231.10 seconds on `21cb218` and 149.70 seconds with the change: one run
  each on the same 2-core machine, with nothing else running.
- The skipped result was always discarded, so it never reported a changed file. Each caller still assesses the card or
  reads its decisions next to the skipped call, and an export still reads everything again before it publishes.
- One difference remains in theory: an unexpected kind of exception that first appears exactly during the skipped read
  stopped the command before. No real input that causes this was found.

The contract, its examples, the calibration plan, `delegated_rules.py` and the goldens are unchanged.

### Review

Risk tier medium, no findings: a coordinator, an independent general reviewer and a fresh verifier. The simplifier changed
nothing. No comment was added, so comment hygiene did not apply.

- In copies of the base and the changed code, a package file, a decision or the policy registry was changed while an export
  of six automatic cards ran. Both copies refused with the same message and wrote no CSV. Without a change, both CSV files
  were identical. A changed package file was not tried with delegated cards or the `acceptance-1` layout.
- With the guard inverted, 7 of 8 selected existing tests failed. So no test was added, changed or removed.

### Tests

The maintainer's loop replaces the full suite with focused checks. All ran on the final `src/` and `tests/`:

- `uv run ruff check`, the format check and `uv run mypy` passed.
- 17 files passed (698 tests). Integration: `grammar_pipeline_test.py`, `delegated_review_test.py`,
  `acceptance_presentation_test.py`, `pipeline_human_review_test.py`, `pipeline_review_test.py`, `state_files_test.py`,
  `usual_forms_test.py`, `form_additions_test.py`, `production_presentation_test.py`, `adaptive_runtime_test.py`,
  `card_acceptance_test.py`, `interaction_test.py`, `corpus_output_test.py` and `cli_test.py`. Unit:
  `export_receipts_test.py`, `delegated_files_test.py` and `delegated_rules_test.py`.

The full suite is left to CI.
- 2026-12-30T20:20:28Z: verification pass
