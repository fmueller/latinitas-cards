---
id: T-322-accept-fixes-and-renew-policies
title: Accept the v0.5.2 fixes and renew automatic acceptance
status: todo
priority: high
spec_ref: specs/v0.5.2.md#delivery-and-acceptance-plan
dependencies:
    - T-318-stop-when-decisions-are-missing
    - T-319-refuse-missing-parts-column
    - T-320-correct-three-misleading-messages
    - T-321-look-up-policies-by-revision
updated_at: "2027-01-01T10:49:10Z"
---

# T-322-accept-fixes-and-renew-policies Accept the v0.5.2 fixes and renew automatic acceptance

## Description

Accept the seven fixes together on one candidate, after the last package code change, and renew automatic
acceptance for it. The fixes change the implementation digest, so the three policies of v0.5.1 no longer match.

## Acceptance

- Each of the seven cases gives the approved result through the real commands, and a control deck that none
  of them affects gives the same CSV and state files as v0.5.1.
- New policy records cover exactly the cards of the v0.5.1 policies. The maintainer authorizes their exact
  digests before they are installed. Earlier records stay as they are.
- A fresh ordinary export gives the recorded cards. Changed evidence and the old policies are refused.
- Any use of private inputs, and reopening the thread that holds them, has the maintainer's permission
  first. Private text is committed nowhere.
- Without inputs or authorization, the cards stay withheld, and T-323 gets that as a release limit.

## Verification Notes

T-298 and its note describe the procedure. Native Anki checks are needed only where a fix changes what Anki receives.

## Implementation Notes
