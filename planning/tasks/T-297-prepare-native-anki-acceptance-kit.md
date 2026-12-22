---
id: T-297-prepare-native-anki-acceptance-kit
title: Prepare native Anki acceptance kit
status: todo
priority: medium
spec_ref: specs/v0.5.1.md#delivery-and-acceptance-plan
dependencies:
    - T-296-accept-offline-workflows-and-linguistic-evidence
updated_at: "2026-12-22T00:40:00Z"
---

# T-297-prepare-native-anki-acceptance-kit Prepare native Anki acceptance kit

## Description

Prepare the fixtures, commands and expected results that T-216 executes, so the task
that judges native behaviour does not also invent its inputs.

## Acceptance

- Extend the procedures in `docs/managed-csv-desktop-verification.md` and
  `docs/native-v050-acceptance.md` in one `docs/native-v051-acceptance.md`.
- Supply disposable collections and expected before/after comparisons for the nominal
  layout, Meaning disclosure, hidden morphology, approved card additions, reference
  setup with old and custom CSS, compound pipes, deponent labels, rename and re-export,
  stale and incompatible refusals, rollback, and delegated-review revocation. Include the import
  of the nine automatic cards that T-298 runs, with its expected result. Include calibration
  withdrawal only if T-293 enabled calibration.
- Name the Anki client, Python/Qt versions, system libraries and display setup. State
  which steps need the Desktop import dialog and which use the backend API.
- Dry-run setup and comparison scripts on this orb type and record what could not run.
  Preparing the kit is not native acceptance.

## Verification Notes

Reuse `scripts/check-managed-anki.py`, `scripts/check-managed-desktop.py` and
`scripts/check-managed-capture.py` before adding a script. No personal profiles or
private collections. Run the mandatory ruff → mypy → pytest chain. Follow the spec's compatibility,
evidence and permission requirements.

## Implementation Notes
