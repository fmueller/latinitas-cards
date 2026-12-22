---
id: T-292-report-exhaustive-note-level-skips
title: Report exhaustive note-level skips
status: todo
priority: high
spec_ref: specs/v0.5.1.md#verb-parsing-and-skip-reports
dependencies:
    - T-208-parse-confirmed-verb-variants-and-report
updated_at: "2026-12-22T00:40:00Z"
---

# T-292-report-exhaustive-note-level-skips Report exhaustive note-level skips

## Description

Deliver FR-4's reports after T-208 settles parsing and skip codes. Own the report
model, its JSON, table and CSV output, and the related preview command code, moved out
of cli.py where touched.

## Acceptance

- Expose complete preview --json, readable table and CSV report with note key,
  lemma, primary code/related reasons, fragments and class/scope provenance.
  Deterministically aggregate distinct source notes, not recipe/role counts;
  partially productive notes are not fully skipped. Full modes never truncate.
- JSON, table and CSV totals agree. Productive and fully skipped notes add up to all
  notes in scope, with recovered and residual notes listed.

## Verification Notes

Use redistributable fixtures with partially productive, fully skipped and multiply
skipped notes; compare totals across all three formats. T-296 owns the private-count
check if the snapshot is available.
Run the mandatory ruff → mypy → pytest chain. Follow the spec's compatibility,
evidence and permission requirements.

## Implementation Notes
