---
id: T-323-check-v052-readiness
title: Check v0.5.2 release readiness
status: todo
priority: medium
spec_ref: specs/v0.5.2.md#delivery-and-acceptance-plan
dependencies:
    - T-322-accept-fixes-and-renew-policies
updated_at: "2027-01-01T10:49:10Z"
---

# T-323-check-v052-readiness Check v0.5.2 release readiness

## Description

Check the accepted candidate for release. This task grants no publication authority.

## Acceptance

- README, guides, CLI contract and changelog describe the seven fixes. Workarounds that the fixes replace
  are gone for v0.5.2 and stay named for v0.5.1.
- The notes say that human reviews of pipeline cards are needed again, and what profiles with an older
  automatic policy need. They do not mention the internal acceptance test behind the policies.
- The version is 0.5.2, and wheel and source archive are built, installed, checked and hashed.
- Upgrade from v0.5.1 and going back are tried with the released v0.5.1 package. Every rejected card stays away.
- The full build of the candidate is green, and the maintainer accepts readiness.

## Verification Notes

Requires that v0.5.1 is released first, or compare with its accepted package and say so.

## Implementation Notes
