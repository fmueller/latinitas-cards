---
id: T-298-requalify-bounded-automatic-acceptance
title: Requalify bounded automatic acceptance
status: todo
priority: medium
spec_ref: specs/v0.5.1.md#delivery-and-acceptance-plan
dependencies:
    - T-216-accept-deck-follow-up-workflows-with-linguistic
updated_at: "2026-12-22T00:40:00Z"
---

# T-298-requalify-bounded-automatic-acceptance Requalify bounded automatic acceptance

## Description

Restore v0.5.0's bounded German automatic acceptance on the final v0.5.1 code. Its three
enabled policies name the v0.5.0 package digest, so every later code change withholds
those cards by design. Keep the same nine cards, recipes and scope; this is not a wider
qualification. Recompute the member commitments, which include the package digest, and
show that only their code-derived parts changed.

## Acceptance

- Start only after T-216 accepts the final code. Repeat the affected checks that
  `specs/v0.5.0.md#bounded-german-practical-acceptance` requires after an executable
  change: contract review, green exact-head CI, exact binding, and independent ordinary
  export and refusal checks.
- Obtain the maintainer's explicit authorization for the exact new implementation digest
  and policy digests. The 2026-12-22 decision to requalify is not that authorization.
  Block this task until the maintainer answers.
- Change only `acceptance_registry.py` in the package. Add new policy revisions with
  `supersedes: null` and keep the existing records unchanged; the validator accepts
  `supersedes` only for the same policy digest. Do not rewrite old hashes.
- The nine previously eligible cards export again in a fresh ordinary run, and E10 stays
  refused. Unrelated decisions and output are unchanged. Import them once natively with
  T-297's kit, because they were withheld while T-216 ran.
- Tell users that saved profiles naming the old policy revision need the new one.
- If evidence, private inputs or library resources are unavailable, or authorization is
  refused, leave the cards withheld, record why and give T-217 the limitation text. That
  result completes this task. A defect introduced by v0.5.1 does not: return it to the
  owning task and rerun T-296, T-216 and this task as affected.

## Verification Notes

Follow `docs/v0.5.0-bounded-acceptance.md`. Use disposable installed copies for
withdrawal and invalidation probes. Any later code change makes this evidence stale.
Run the mandatory ruff → mypy → pytest chain. Follow the spec's compatibility,
evidence and permission requirements.

## Implementation Notes
