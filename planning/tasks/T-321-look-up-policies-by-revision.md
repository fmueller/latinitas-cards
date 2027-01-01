---
id: T-321-look-up-policies-by-revision
title: Look up policies by the revision a profile names
status: todo
priority: low
spec_ref: specs/v0.5.2.md#policy-revision-lookup
dependencies:
    - T-217-audit-deck-follow-up-compatibility-and-release
updated_at: "2027-01-01T10:27:18Z"
---

# T-321-look-up-policies-by-revision Look up policies by the revision a profile names

## Description

Item 7 of the spec's list. `deck_evidence.py` validates the installed policy with the fixed revision
`"1"` in two places. A policy with another revision therefore fails with `unknown_policy` in runs with
phrase recipes. Every installed policy has revision `1`, so nobody is affected today.

## Acceptance

- Both places use the revision that the pipeline profile names.
- A test policy with revision `2` works in a run with phrase recipes. An unknown revision is still refused.
- Runs with revision `1` give the same results. No policy is installed or enabled by this task.

## Verification Notes

Found in T-298. Use a test-only policy record.

## Implementation Notes
