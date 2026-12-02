---
id: T-269-verify-the-integrated-cltk-form-only-workflow-and
title: Verify the integrated CLTK form-only workflow and qualification handoff
status: completed
priority: high
spec_ref: specs/v0.5.0.md#whole-spec-acceptance-and-final-checks
dependencies:
    - T-266-integrate-bound-cltk-evidence-into-production
    - T-267-version-form-only-production-and-presentation
    - T-268-present-actionable-exceptions-in-card-review
    - T-279-resolve-cltk-disagreements-with-independent
updated_at: "2026-12-02T17:51:49Z"
---

# T-269-verify-the-integrated-cltk-form-only-workflow-and Verify the integrated CLTK form-only workflow and qualification handoff

## Description

Integration/evidence owner for T-266 → T-267 → T-268 → T-269. Related anchors:
cltk-backed-form-only-production, shared-evidence-and-automatic-acceptance and
domain-specific-confidence-calibration. Implementation acceptance is not automatic
policy qualification, ten-card approval, native acceptance or release permission.

## Acceptance

- Run final combined uv run ruff check → uv run mypy → uv run pytest -v and exact-head
  Python 3.13/3.14 CI. Own package-caused failures, diagnose with focused checks then
  restart the full chain after executable fixes. Workers use focused implementing-changes
  tests, simplification/review and hooks, no per-task CI waits. Preserve v0.4.0 goldens.
- After explicit setup authorization, provision the CLTK/Stanza CPU extra and complete
  fingerprinted Latin model set. Execute real stock CLTK in the supplied-resource offline
  worker, including amās/bonam controls and laudant/viās candidates, without asserting
  all become eligible. Capture actual inputs, normalized outputs, versions/resources and
  zero network/provider attempts, cache separation and changed-resource invalidation.
  Missing resources or offline contract failure blocks acceptance, never a fake pass or
  a usefulness comparison. T-266 fake-based completion alone is not adapter validation.
- After the CLTK input/resolution prerequisites, execute the revised v3 production
  workflow on ordinary Linux Python 3.13/3.14 using execution v2, not a custom no-IPv6
  interpreter. Record actual OS isolation and prevented TCP/UDP/DNS/HTTP/native/child
  egress with positive local capability probes. Unsupported CI skips cannot replace
  this evidence. Preserve original stock/custom receipts as historical partial results;
  T-269 cannot complete against the superseded execution-v1 acceptance alone.
- Demonstrate exact/prepared input and Unicode span mapping, per-comparison observation
  precedence, fully mapped segmentation/reference resolution and multiple source/target
  disagreements. Cover one genuinely supported public positive cell, all named probes'
  actual outcomes, unsafe mapping, wrong quantities and missing/conflicting references.
  Run both presentations under the appropriate enabled synthetic authority for positive
  and negative eligibility claims; ordinary disabled-policy runs prove only ordinary
  withholding. Preserve applicable syncretism. No requirement that every named probe pass.
- Execute the public complete-reference unknown-retention journey and full v2 campaign
  compatibility/custody path, not merely adapter unknown or custody refusal. Exercise
  public review templates and stale/mismatched whole-card record rejection without
  fabricating genuine human evidence. If a human-positive journey needs unattainable
  independent evidence, record that exact limitation rather than substituting assent.
- Public CLI integration covers v1/v2 compatibility, v3 answer-only/supported-details,
  every source/target/rendered check owner, required caveats, optional omissions, CLTK
  compatible/unknown/incompatible/unavailable/misaligned/normalization outcomes, attested
  syncretism and unresolved ambiguity. Preserve exact cue/quantity/source bytes and prove
  candidate eligibility only with attested cells and isolated synthetic non-learning
  policy. Ordinary disabled-policy withholding and human-review provenance must remain.
- Supply exact post-amendment implementation/analyzer/presentation/support revisions and
  affected strata to T-200 before its candidate freeze. Require accepted T-269 evidence
  in T-201's coordinator-controlled reason latch in addition to T-250/T-263/T-265 and
  hard T-200 dependency. Preserve independent reference/custody/qualification, native,
  empirical and maintainer publication gates; older policy approval does not transfer.
- Document runnable v3 profiles, explicit CLTK setup/offline resources, exception review,
  limited attested automatic scope, old-version behavior, invalidation/managed updates
  and deferred optional explanations. No wider grammar/provider comparison, inference,
  native import/video or release work.

## Verification Notes

Record exact tested candidate and actual versus blocked scenarios. This task owns real
resources, public cross-task journeys, final full chain and CI; T-266 owns analyzer/result
contracts, T-267 presentation/assertions and T-268 user review. Setup/resource permission
is an external prerequisite, not an assumption of availability. Private ten-card replay
is a separate follow-up, not this task's acceptance or T-201 prerequisite; unavailable
private inputs do not block this package. Do not reuse stale model outputs or perform
inference under this package to regenerate that batch. No private data commits, fabricated
human decisions, custody relabeling, accepted learning export or Anki operations.
No start/verify/complete during planning; planning checks are Taskrail validation, diff
whitespace and affected documentation/spec contract tests only.

## Gap And Scope Ledger

The pre-change gap query emitted six historical clustering anomalies (T-179/T-259,
T-195/T-243/T-261, T-193) and deliberate T-200 custody blocking. These are not new
unowned implementation gaps; do not rewrite history/unblock T-200 to silence them.
New semantic coverage is owned by the four tasks above, including actual production
wiring, finite comparison, strict profile/assertion versioning, old/new compatibility,
clear review, real-resource proof and qualification/native sequencing.

Added: required CLTK, answer-only cards and exception-first review. Removed: CLTK
usefulness comparison. Refined: existing LatinLibrary reuse, v3-only analyzer changes,
rendered-claim selection with semantic prerequisites, unknown-result mapping, exact
resource/normalization control and post-amendment qualification. Deferred: productive
class/general lexical expansion, universal quantity repair, optional LLM explanations
and their flag/chain, new providers and the private-ten-card replay. T-259/T-263 are reused,
not reimplemented. Gate 2 removed the untraced private-replay acceptance criterion to
avoid blocking integration/native acceptance on private inputs or unauthorized inference.

## Implementation Notes

- Planning review on base ef1f626ee6f999c24cb0ff595bc635739c6fed53: initial Gate 1
  and two targeted rechecks corrected assertion ownership/result mapping, CLTK offline
  feasibility, analyzer selection and quantity authority. Gate 1 passed spec SHA256
  de64a05f9faae4de874dff289f592888ba1e57f9164d3747f4b9a4c47c01418a.
  Initial Gate 2 accepted the materialized graph/ownership/permission gates but found
  G2-1, the untraced private-replay acceptance criterion above; it has been removed.
  The default review allocation is consumed. The maintainer explicitly requested
  re-review until the reviewer is satisfied; one additional targeted G2-1 closure
  check is allocated, without resetting the ledger or widening the plan.
- Final independent Opus 5.5 medium review closed G2-1 on task SHA256
  a3f225a93c23736bb13624f36a3bb1b3304b787e7b013e789ddea409bf888d3d;
  Gate 1 remains passed on the spec hash above and Gate 2 passes the materialized
  package. This receipt adds no acceptance changes. Total: two initial gate passes,
  two default targeted rechecks and one explicitly recorded closure extension.
  Planning checks: Taskrail state valid, git diff --check clean and installation/docs
  contract tests 3 passed. No product code, task execution, real CLTK analysis, provider
  calls, native acceptance, policy enablement or publication was performed.
- 2026-12-01T04:18:08Z: verification fail
- 2026-12-01T04:18:18Z: Real CLTK acceptance unmet on e249f243: ordinary CPython retains one denied import-time IPv6 probe; no-IPv6 execution still fails named amās/bonam eligibility. Independent QA is partial: enabled-authority negatives answer-only, supported-details enabled negatives and public unknown/v2 custody journeys incomplete. Both final local chains pass (4175 passed/7 skipped each); exact-head product matrix acceptance remains required after repair. See docs/v0.5.0-cltk-integration.md and failed verification at 2026-12-01T04:18:08Z. Preserve T-200/T-201 and disabled policy; no successor advancement.
- The original owner released the serialized writer window after evidence delivery
  d4353fc9861b79d5f5a8553556bac873a6a3aa0e. Preserve that failed/partial history.
  The reviewed amendment inserts T-276–T-279 before this checkpoint. After their
  accepted delivery, the coordinator may use supported Taskrail unblock to schedule
  a fresh T-269 cycle under the revised contract; unblocking is not acceptance.
  No repair prerequisite depends on this task and no historical result completes it.
- 2026-12-02T10:24:06Z: Accepted T-276–T-279 repair deliveries; fresh revised-contract integration cycle, no historical acceptance reused
- 2026-12-02T17:51:49Z: verification pass
- Fresh cycle accepted by the coordinator as an integration checkpoint on delivered
  head 11e2b69 (src/tests diff c251528b) with Build 46932572271 green for Python
  3.13/3.14; see docs/v0.5.0-cltk-integration.md and the pass verification at
  2026-12-02T17:51:49Z. Limits: E11 NOT-ATTAINABLE (maintainer-approved), no genuine
  human-positive review, P6 deleted-stages boundary. Not T-200/T-201, automatic
  policy or release approval; the historical failed receipt above stays intact.
