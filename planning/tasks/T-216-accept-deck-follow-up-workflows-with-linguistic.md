---
id: T-216-accept-deck-follow-up-workflows-with-linguistic
title: Accept deck follow-up workflows with linguistic and native evidence
status: todo
priority: medium
spec_ref: specs/v0.5.1.md#delivery-and-acceptance-plan
dependencies:
    - T-296-accept-offline-workflows-and-linguistic-evidence
    - T-297-prepare-native-anki-acceptance-kit
    - T-309-manage-notes-with-html-characters-in-ids
    - T-310-correct-late-refusals-and-misleading-advice
    - T-311-let-review-keys-work-on-the-meaning-control
    - T-312-suggest-meaning-field-and-correct-import-help
    - T-313-keep-rejected-cards-out-when-nominal-state-is
    - T-314-say-when-decisions-of-a-stream-do-not-count
    - T-315-inspect-whole-collection-exports
    - T-316-skip-needless-assessment-in-pipeline-exports
updated_at: "2026-12-22T00:40:00Z"
---

# T-216-accept-deck-follow-up-workflows-with-linguistic Accept deck follow-up workflows with linguistic and native evidence

## Description

Independently accept FR-1 through FR-11 in a disposable Linux Anki Desktop profile, on the
exact candidate accepted offline in T-296, using T-297's kit. Private collection runs
need separate access and permission.

## Acceptance

- Trace every native acceptance clause to an executed scenario, expected result, client
  version, candidate revision and evidence. Failed or unavailable is recorded as such.
- Follow reference setup → native import → rename/re-export → managed update for a mixed
  nominal and verb profile. Nominal templates are added without renumbering verb cards;
  fields, identities, scheduling and history match before and after.
- Exercise old and custom CSS and the explicit migrations, never a production collection.
- Inspect displayed compound pipes, deponent and semi-deponent labels, and default,
  hidden, neutral and mixed morphology in German/English and light/dark, with no front
  leakage. Keep inspected captures.
- FR-9: apply the approved layout/update, inspect the Meaning choices and the keyboard
  disclosure, compare closed pre/post images, and exercise incompatible/stale refusal
  and the documented rollback.
- FR-10: import a delegated card, revoke its mandate and execute the manual handoff. No
  human origin is fabricated, and export eligibility grants no import or edit authority.
- FR-11: add approved PPP cards to a reviewed note with customized CSS/backs. Confirm
  exactly the new rows, unchanged existing cards, history and presentation, and refusal
  of stale and unapproved additions.
- If T-293 enabled calibration: install a calibration-accepted card, withdraw the
  calibration, regenerate and execute the handoff and resolution. History survives and
  the old acceptance is not asserted. If calibration is disabled, record this scenario
  as not applicable.

## Verification Notes

Synthetic fixtures cannot prove the reported collection's yield; record that limit.
A code fix invalidates affected evidence from T-296 and this task, so rerun it.
Run the mandatory ruff → mypy → pytest chain. Follow the spec's compatibility,
evidence and permission requirements.

## Implementation Notes
