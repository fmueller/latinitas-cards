---
id: T-296-accept-offline-workflows-and-linguistic-evidence
title: Accept offline workflows and linguistic evidence
status: todo
priority: medium
spec_ref: specs/v0.5.1.md#delivery-and-acceptance-plan
dependencies:
    - T-215-persist-setup-terminology-and-warn-on-misleading
    - T-292-report-exhaustive-note-level-skips
    - T-293-accept-claims-through-reviewed-calibration
    - T-295-bridge-authored-cards-into-delegated-review
    - T-287-enable-disabled-card-slots
    - T-301-build-the-usual-forms-of-meus-filia-and-dea
    - T-304-fix-setup-line-breaks-and-phrases-overwrite
    - T-306-read-newer-anki-packages-and-refuse-damaged
    - T-307-keep-deck-decisions-when-rows-move
    - T-308-protect-state-files-from-every-output
updated_at: "2026-12-22T00:40:00Z"
---

# T-296-accept-offline-workflows-and-linguistic-evidence Accept offline workflows and linguistic evidence

## Description

Independently accept FR-1 through FR-11 offline, from source to CSV, on one exact
candidate, including the linguistic judgments. T-216 owns native Anki acceptance.

## Acceptance

- Trace every offline acceptance clause to an executed scenario, expected result,
  source/config/candidate revision and evidence. Unavailable evidence is recorded as
  not evaluable, never as a pass.
- Run one mixed journey: source → setup → review → preview → generate → rename and
  re-export. Exactly 10 accepts and 2 rejects leave other rows open; PPP, supine,
  missing and future-participle controls hold. Valid reviews survive the rename while
  changed evidence invalidates only affected decisions.
- Require cards for all eight FR-4 cases from the spec's reconstructed rows, with
  recorded review and no source edits. Check exclusions, deponent and semi-deponent
  labels, displayed pipes and unchanged source checksums. A skip reason does not pass.
- Compare JSON, table and CSV skip reports. If the private snapshot is available, check
  its v0.4.0 counts (115 productive, 100 skipped; 65/24/2/6/2/1) with the released
  v0.4.0 package and account for all 215 notes on this candidate. Otherwise record the
  count check as not evaluable.
- Upgrade a v0.5.0 profile with recorded decisions and a checkpoint, enable each new
  setting and confirm that unrelated claim decisions, eligibility and the checkpoint
  survive. Confirm that unused new settings leave pipeline bindings unchanged.
- Verify T-293's result, whether calibration is enabled or recorded as disabled.
- Exercise FR-10 for pipeline and authored cards: a batch with an unresolved objection,
  blind review, correction and recheck, extension, expiry, revocation and curated refusal.
  Two-versus-one agreement cannot resolve an objection.
- Check terminology persistence, the suffix warning and all four Meaning combinations,
  including nominal cards if the contract covers them.

## Verification Notes

Use someone other than the implementing worker, and independently judged linguistic
fixtures. Report defects to the owning task and rerun affected scenarios after fixes.
Run the mandatory ruff → mypy → pytest chain. Follow the spec's compatibility,
evidence and permission requirements.

## Implementation Notes
