---
id: T-217-audit-deck-follow-up-compatibility-and-release
title: Audit deck follow-up compatibility and release readiness
status: in_progress
priority: medium
spec_ref: specs/v0.5.1.md#delivery-and-acceptance-plan
dependencies:
    - T-298-requalify-bounded-automatic-acceptance
    - T-204-check-v0-5-0-release-readiness-without-publication
updated_at: "2026-12-31T22:39:02Z"
---

# T-217-audit-deck-follow-up-compatibility-and-release Audit deck follow-up compatibility and release readiness

## Description

Independently audit drift, coverage, docs and readiness after whole-spec acceptance.
This task grants no publication authority.

## Acceptance

- Compare public contracts to approved revisions and all requests; maintain
  bidirectional clause → task → scenario → result/evidence mapping. Resolve semantic
  gaps instead of treating structural coverage as acceptance.
- Verify unchanged v0.4.0 profiles/German goldens, stable identities/verb ordinals,
  fail-closed drift, migration/recovery and native scheduling evidence. Reject stale/
  absent evidence and rerun affected checks after fixes.
- Supply runnable docs for all requested workflows and limitations, accurate
  checkpoint semantics and documented unsupported input-specific outcomes.
- Own top-level documentation for every visible addition in FR-1 through FR-11: README,
  the AGENTS.md command list, `docs/agent-cli-contract.md`, `CHANGELOG.md` and the
  workflow guides. Cover nominal setup, review sheets, skip reports, checkpoints,
  reference setup, presentation, card additions, human attestation, delegated review
  and automatic authority. Audit those
  documents against actual release behavior; drift is a finding, not a passing count.
  Do not expose private source material or internal sample counts in public notes.
- Set the version to 0.5.1 in `pyproject.toml`, `uv.lock` and the release tests before
  building artifacts. This does not change the implementation digest.
- Require v0.5.0 readiness, exact-candidate linguistic/native acceptance, findings
  closed, T-298's result on the same code and maintainer readiness acceptance. State a
  disabled calibration or withheld automatic acceptance as a release limitation. State
  that human pipeline reviews are needed again after the upgrade, and the `-` change. Build/install/check artifacts and record
  hashes and mandatory-chain results on the same candidate.
- Document whether v0.5.0 can read a profile saved by v0.5.1, with and without new
  settings, and how to go back. Test it with the released v0.5.0 package; its profile
  models reject unknown settings.
- Do not publish/tag/push/trigger releases or unblock maintainer gates. Publication
  requires a separate authorized release task/procedure after readiness.

## Verification Notes

Read-only drift/gap audit first. Collect all package code fixes before applying them,
because any such fix invalidates affected T-296 and T-216 evidence and T-298, which then
needs a new maintainer authorization. T-298's registry change alone does not. Finish
with a digest check and one fresh ordinary export.
Unavailable native/reference evidence blocks readiness; report failed/not-evaluable.

## Implementation Notes
