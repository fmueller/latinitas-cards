---
id: T-317-design-stops-for-missing-state
title: Design how missing and misplaced state stops a run
status: todo
priority: high
spec_ref: specs/v0.5.2.md#delivery-and-acceptance-plan
dependencies:
    - T-217-audit-deck-follow-up-compatibility-and-release
updated_at: "2027-01-01T10:26:56Z"
---

# T-317-design-stops-for-missing-state Design how missing and misplaced state stops a run

## Description

Items 1, 3 and 4 of the spec's list stop runs that succeed today. Write down their exact behavior
and ask the maintainer, before T-318 and T-319 build it.

- **Lost decision file:** nothing records today that a deck without a source stream had decisions.
  Say where that is recorded, and what happens for decks from v0.5.1 and earlier, which have no record.
- **Misplaced decision file:** `generate` does not look at the place of the nominal checkpoint in a
  deck without noun and adjective cards.
- **Missing principal-parts column:** today each note is reported as `missing_principal_parts_field`.

## Acceptance

- For each of the three cases: when the run stops, the exact message, the exit code, which files stay
  unchanged, and how a user goes on, also one who deleted the decision file on purpose.
- The cases that must not stop are listed, such as a first export, a deck that never had a decision,
  and a source in which only some notes lack the column's content.
- It says whether `preview`, `claims` and managed updates behave the same, and what v0.5.1 does with
  any new record.
- The maintainer's answer is recorded with date and words. Without it, T-318 and T-319 stay blocked.

## Verification Notes

Reproduce each case on the base commit first. No package code changes in this task.

## Implementation Notes
