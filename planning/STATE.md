---
schema_version: 1
updated_at: "2026-12-04T13:10:21Z"
active_spec_version: v0.5.0
active_spec_path: specs/v0.5.0.md
current_task: T-200-evaluate-held-out-automatic-acceptance-against
current_task_title: Evaluate held-out automatic acceptance against independent judgments
status_summary: in_progress
blockers:
    - 'T-205-publish-v0-5-0-through-the-maintainer-release-gate: maintainer release gate: readiness acceptance and separate publication permission required'
    - 'T-207-approve-deck-workflow-contract-and-calibration: maintainer-only contract approval: accept exact follow-up schemas, source-stream authority and independently judged calibration revisions before consumers'
    - 'T-201-validate-real-pipeline-and-linux-anki-desktop: Bounded-reference latch reconciled: T-282 independently accepted corrected c39b85d64ffcdf5d940a3146abad5aba145dea70, receipt on main 70716b2f7d23815ff7db4871c72aaa8fcd7446bc, supported subset E01-E08 only; E09 unchanged, E10 excluded. Retain T-250/T-263/T-265/T-269/T-275 prerequisites and exact-candidate evidence; hard T-200 remains blocked and must qualify final checker/support identities. Preserve qualification, custody, native, readiness and maintainer-only publication gates. No task execution or policy enablement authorized.'
next_action: Implement T-200-evaluate-held-out-automatic-acceptance-against and run targeted tests
last_verification_result: pass for T-282-verify-bounded-reference-coverage at 2026-12-04T05:24:36Z
relevant_artifacts: []
continuation_notes:
    - Retrofitted onto an existing repo before its first release; specs/v0.1.0.md is the active spec and records both the pipeline built so far and the work left to cut 0.1.0.
---

# STATE

## Active Spec

- `specs/v0.5.0.md`

## Current Focus

- Task: `T-200-evaluate-held-out-automatic-acceptance-against`
- Title: Evaluate held-out automatic acceptance against independent judgments

## Status

- in_progress

## Blockers

- T-205-publish-v0-5-0-through-the-maintainer-release-gate: maintainer release gate: readiness acceptance and separate publication permission required
- T-207-approve-deck-workflow-contract-and-calibration: maintainer-only contract approval: accept exact follow-up schemas, source-stream authority and independently judged calibration revisions before consumers
- T-201-validate-real-pipeline-and-linux-anki-desktop: Bounded-reference latch reconciled: T-282 independently accepted corrected c39b85d64ffcdf5d940a3146abad5aba145dea70, receipt on main 70716b2f7d23815ff7db4871c72aaa8fcd7446bc, supported subset E01-E08 only; E09 unchanged, E10 excluded. Retain T-250/T-263/T-265/T-269/T-275 prerequisites and exact-candidate evidence; hard T-200 remains blocked and must qualify final checker/support identities. Preserve qualification, custody, native, readiness and maintainer-only publication gates. No task execution or policy enablement authorized.

## Last Verification

- pass for T-282-verify-bounded-reference-coverage at 2026-12-04T05:24:36Z

## Next Action

- Implement T-200-evaluate-held-out-automatic-acceptance-against and run targeted tests

## Relevant Artifacts

- None

## Notes

- Retrofitted onto an existing repo before its first release; specs/v0.1.0.md is the active spec and records both the pipeline built so far and the work left to cut 0.1.0.

## Task Counts

- todo: 17
- in_progress: 1
- completed: 261
- blocked: 3
- cancelled: 0
