---
id: T-320-correct-three-misleading-messages
title: Correct advice on old policies, skipped decisions and development backs
status: todo
priority: medium
spec_ref: specs/v0.5.2.md#misleading-messages
dependencies:
    - T-217-audit-deck-follow-up-compatibility-and-release
updated_at: "2027-01-01T10:27:18Z"
---

# T-320-correct-three-misleading-messages Correct advice on old policies, skipped decisions and development backs

## Description

Items 2, 5 and 6 of the spec's list: three messages that mislead. None changes which cards are made.

## Acceptance

- `pipeline report` for a profile with a policy of an earlier version names that cause and the steps in
  the upgrade guide. Other causes of `stale_evidence` keep fitting advice.
- `claims list`, as text and with `--json`, names the decisions on a note that `--usage-notes` makes
  skipped and says that they do not count for now. The stored decisions stay unchanged.
- `inspect` recommends replacing card backs of development versions, and still tells users to keep
  backs that they changed themselves.
- Card output and exit codes stay the same. The upgrade guide no longer corrects these messages for
  the new version.

## Verification Notes

Reproduce: `pipeline report` with a `v050-bounded-...` policy; reject `iubeō` in
`iubēre, iubeō, iussī, iussum + Akk. foo`, turn `--usage-notes` on and run `claims list --json`;
`inspect` on a package with development backs. The advice is in `pipeline_reporting.py`, the hint in
`reference_comparison.py`.

## Implementation Notes
