---
id: T-319-refuse-missing-parts-column
title: Refuse an export without the principal-parts column
status: todo
priority: medium
spec_ref: specs/v0.5.2.md#missing-principal-parts-column
dependencies:
    - T-317-design-stops-for-missing-state
updated_at: "2027-01-01T10:27:18Z"
---

# T-319-refuse-missing-parts-column Refuse an export without the principal-parts column

## Description

Item 4 of the spec's list. If the principal-parts column is renamed in the source, `generate` writes a
CSV without notes and exits 0. v0.5.0 does the same.

## Acceptance

- The run behaves exactly as approved in T-317 and names the configured column.
- An earlier CSV and all state files stay unchanged when the run is refused.
- A source in which the column exists but some notes have no content there works as before, with
  the same skip report.
- The guide and the changelog match.

## Verification Notes

Reproduce: rename the column in a CSV source with a confirmed profile and run `generate`.

## Implementation Notes
