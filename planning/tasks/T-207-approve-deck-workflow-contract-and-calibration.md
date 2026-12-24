---
id: T-207-approve-deck-workflow-contract-and-calibration
title: Approve deck workflow contract and calibration revisions
status: completed
priority: high
spec_ref: specs/v0.5.1.md#delivery-and-acceptance-plan
dependencies:
    - T-206-design-deck-workflow-follow-up-contracts
updated_at: "2026-12-24T07:42:16Z"
---

# T-207-approve-deck-workflow-contract-and-calibration Approve deck workflow contract and calibration revisions

## Description

Maintainer-only exact-revision approval gate. Remain blocked until the maintainer
decides; completing contract drafting is not approval. The blocker text recorded
below predates the calibration split; this section defines the gate.

## Acceptance

- Record explicit maintainer acceptance of the exact shared contract revision from
  T-206, including source-stream authority and review-state migration. Calibration,
  reference rights and evaluation evidence are decided separately in T-291 and do
  not hold up this gate.
- Resolve consequential choices before consumers and preserve T-186/T-205 authority.
  Planning-package approval does not approve these future design artifacts.
- Record schemas/upgrades, ownership and compatibility/native evidence requirements.
  Activation and publication are separate permissions. Do not self-unblock.

## Verification Notes

Inspect the maintainer decision and exact referenced revisions. A task status,
agent recommendation or draft completion is not a reviewer decision.

## Implementation Notes

- 2026-11-05T22:11:32Z: maintainer-only contract approval: accept exact follow-up schemas, source-stream authority and independently judged calibration revisions before consumers
- 2026-12-24T07:41:02Z: Maintainer approved the exact shared contracts at f0216bfc3e499bbde2037cd982804dcf6712306a with all recommendations on 2026-12-24

### Maintainer decision

On 2026-12-24 the maintainer, Felix Müller, answered the approval request in the
[loop thread](https://ampcode.com/threads/T-01a2a44a-a72c-759d-9d58-ce95d886744a):

> Approve f0216bf with all recommendations, record it with the follow-ups, and continue
> with T-284

An agent recorded this decision; it did not make it.

### What is approved

- `docs/v0.5.1-contract-proposal.md` at commit
  `f0216bfc3e499bbde2037cd982804dcf6712306a`, SHA-256
  `cd27f17f6128e188891cee4d5ef541e4fee5d67e330c26a66a2b71f8a0123c6b`, with its 14
  example payloads. The T-206 note lists every hash, and all 15 match that commit.
- Decisions D1 to D33 in section 1, each as recommended. Source-stream authority is D13
  and D32, and review-state migration is section 11.

The proposal still calls itself a draft that is not approved. This record supersedes that
wording. The approved bytes stay unchanged, and a change to them needs a new maintainer
decision. Schemas and upgrades are in sections 3 to 15, module ownership in section 15.
Nothing in the contract is implemented yet, and T-216 owns the native Anki evidence.

### Changes made with the approval

- `specs/v0.5.1.md` has the amendment from section 4 of the contract, and T-284 has the
  matching exception (D2, D8, D24, D30).
- D19 adds three dependencies: T-209 on T-292, T-211 on T-213 and T-293 on T-295.
- Five non-blocking findings of the last independent review are now acceptance points:
  four in T-285 and one in T-213. They add to section 14.

### Not approved here

Calibration, reference rights and evaluation evidence stay with T-291. T-298 still needs
the maintainer's authorization of exact policy digests. Publication, release, provider
calls and spending are not authorized. Approvals from T-186 and T-205 are unchanged.
- 2026-12-24T07:42:16Z: verification pass
- 2026-12-24T07:42:16Z: Recorded the maintainer's approval of f0216bf with all recommendations. T-291 stays blocked.
