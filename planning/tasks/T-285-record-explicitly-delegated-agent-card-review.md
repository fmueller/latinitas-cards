---
id: T-285-record-explicitly-delegated-agent-card-review
title: Record explicitly delegated agent card review
status: completed
priority: high
spec_ref: specs/v0.5.1.md#delegated-agent-review
dependencies:
    - T-207-approve-deck-workflow-contract-and-calibration
    - T-294-disclose-meaning-on-the-answer-side
updated_at: "2026-12-25T02:47:17Z"
---

# T-285-record-explicitly-delegated-agent-card-review Record explicitly delegated agent card review

## Description

Deliver FR-10 for pipeline cards through the approved shared decision adapters,
acceptance readers and pipeline public review/preview/export/report commands. T-295
owns the bridge for externally authored cards. Reuse the existing store.
T-206 encodes FR-10's confirmed mandate, independent-check and input-path policy in
versioned schemas/commands/adapters; T-207 approves those exact technical revisions.
Do not invent policy in this consumer.
Runs second because the spec makes it the must-have after FR-9. Stop when a pipeline
card passes review, export, refusal and revocation.

## Acceptance

- Record explicit scope-bound mandates, exact content/source/render/evidence bindings,
  named agents/model/config versions and independent individual judgments/reasons.
  Use distinct agent-delegated origin and approved export policy, never human origin
  or --attest-human-review; document self-asserted identity limits.
- Execute the complete authorized-card preparation → independent check → decision →
  preview → eligible CSV path under the approved contract, with visible provenance.
  Test real positive fixtures, not only refusal of unapproved records.
- Withhold missing/expired/revoked/out-of-scope mandates, changed bindings, incomplete
  checks, conflict/inconclusive results and unknown origins. Restored unchanged valid
  inputs regain eligibility after reversible controls; revoked authority requires
  a new explicit valid mandate. Agreement never supplies missing linguistic evidence.
- Enforce project/source/kind scope without routine per-card human signoff. Use an
  author plus one initially blind separate-session reviewer; model diversity is
  optional. Escalate objections to a second reviewer and source-based resolution,
  never majority approval. Corrected content receives fresh independent review.
- Retain source justification and CLTK disagreements. Test partial batch progress,
  same-session review refusal, unresolved two-versus-one disagreement, explicit expiry,
  no artificial expiry for unchanged mandates and affected-only policy/reference drift.
- After a mandate extension, refuse old bindings that lack current scope validation.
  Refuse `curated/1` cards even under a mandate for all recipes.
- Store the reviewer's exact input or match its digest to a regenerable verdict-free
  packet, and refuse input that contains the author's verdict. State that session
  identity is self-asserted.
- An unrelated package code change keeps decisions valid; a changed checking rule
  invalidates affected ones without a manual version change.
- Reuse and revocation emit receipt/manual handoff obligations without claiming an
  installed Anki change. Existing automatic/human records and historical readers
  remain compatible or explicitly refuse unsupported versions, never relabel them.
- Reject unscoped kinds/versions, including authored input until T-295. No new
  dispatch/spending/import/destination-edit grant follows from review.
- Follow-ups from the contract review, approved with T-207. They add to §14 of
  `docs/v0.5.1-contract-proposal.md`:
  - Export also refuses on `mandate_conflict` and writes no receipt, for example after
    two delegation directories that extended the same mandate were merged.
  - The run report (`build_report`) and `human_review.packet` use the same `undetermined`
    list as `pipeline handoff`. Damage never produces a manual action there.
  - If several records qualify, the decision named in the newest receipt keeps supplying
    the decision ID while it still qualifies; otherwise the oldest one does.
  - The refusal message and the documentation say that a person's acceptance of the card
    lifts a refusal caused only by a damaged delegated decision file. If an earlier receipt
    names that decision, the note then leaves the run for good.

## Verification Notes

Use public commands and persisted records/receipts for the positive and negative
matrix in FR-10; preserve historical reader and human/automatic compatibility tests.
Read FR-10, the approved T-206 delegation contract, acceptance.py, shared decision
adapters and pipeline command seams. One review-to-export slice stops at offline
handoff; T-216 owns integrated native qualification. Context fit is unverified
because executor capacity is unknown. No actual provider/network or private data
required. Run the mandatory ruff → mypy → pytest chain.

## Implementation Notes

Implemented as §14 of `docs/v0.5.1-contract-proposal.md` prescribes. The contract, its
examples and the spec are unchanged. `docs/delegated-review.md` is the user guide and has
the whole command sequence from mandate to CSV.

### Modules

- `delegated_rules.py` holds every rule that decides acceptance. It imports only the
  standard library and record types; a test enforces this. Its digest is part of every
  policy, so any edit invalidates all delegated decisions. T-295 and T-213 should need none.
- `delegation_records.py` has the record types and `delegation_store.py` the files and locks.
  `delegated_export.py` decides when a run may publish. `delegated_pipeline.py` connects
  these to pipeline runs. `delegated_policies/` has one policy per recipe.
- Export receipts have a version 2, written from the first export with a delegated card on.

### Choices the contract left open

- `mapping_sha256` is not compared for a stored CLTK analysis. §4 says that delegated
  decisions do not bind it; the wording of §14 alone could be read otherwise.
- `record-delegated` creates an empty file `delegated-review` in the run directory. §14
  covers a run with a delegated file "readable or not", and without this file a run whose
  only delegated record is in an unreadable folder looks like a run without any. Runs
  without delegated review never get the file. It does not help if someone deletes it.
- If the `decisions` folder of such a run cannot be listed, the whole export refuses with
  `digest_mismatch`, because any card might have a record there. Preview and handoff
  still run and name the folder.
- A damaged export receipt also refuses the export; preview calls it
  `export_receipt_unreadable`. Reviews, objections and refusals can still be recorded.
- `note_waits_for_repair` is the report reason for an accepted card whose note waits
  because of a sibling's damaged file.
- If one card of a submission cannot be written, the others are stored, the card is listed
  as `not_stored` and the command ends with status 1.
- The report schema stays 7. The new hold `delegated_review` occurs only in runs with
  delegated review.

### Left to later owners

- T-295: authored input is refused with `unsupported_input`. It supplies the namespace,
  paths, item tags and a projection callback in `SourceFacts` and `Card`, and policies for
  the authored kinds. An accepted item that later changes to an unsupported language must
  give `projection_changed`, although `Projection.language` allows only `de` and `en`, so
  the callback cannot build a projection for it.
- T-213: supplies `stream_id` in `card_facts`. Until then stream mandates give
  `mandate_scope`.
- T-216: installed Anki behaviour was not checked.
- T-217: `docs/agent-cli-contract.md` and its acceptance row still name only version 1 of
  the export receipt.

### Follow-up after the maintainer's second check

- A human decision gets a time later than every stored human decision of its card. If one of
  them is damaged, the times of its file, its folder and the stage files stand in for it.
  This cannot help if a copy of the run lost all file times.
- A card folder replaced by a file and a dangling `decisions` link count as damage.
- Every recipe's policy has the sections of the bundled Bennett grammar that its cards need.
  A policy belongs to a recipe, so packets hold the union: 12 to 77 kB for one sample card
  of each recipe. `docs/delegated-review.md` lists what still needs a source field.
- The new texts change every policy digest. Decisions made with the first version of this
  task become `policy_changed`.
- Reports list the objections that a valid delegated decision closes as closed. If a person
  accepts the same card too, they stay closed; an objection no such decision answers stays
  open.
- Not fixed, because it is older behaviour of `derive_form`: it builds *fīliīs* and *deīs*,
  where Bennett (section 21) says *-ābus* is usual, and the vocative *mee* instead of *mī*
  (section 86). The sections are in the policies, so a reviewer can object.

Checks on the final code of this follow-up, on Python 3.14 unless named otherwise; the full
suite did not run locally and is left to CI:

- `ruff check` and `mypy` passed.
- 887 tests passed in 26 files: the changed test files, the tests of the edited modules and
  of their direct users, and the tests that scan the source.
- The three changed test files and `interaction_test.py` also passed with terminal colours
  on and on Python 3.13 (207 tests each).
- The comparison of runs without delegated review, described below, gave the same result.
- Ten test cases were added and none was removed.

Two independent reviewers checked the follow-up, one for the code and one for the Latin
coverage, and both checked the answers to their findings. The last changes are the
coordinator's tested patch for the file times and wording from the reviewers in the guide;
these had no further review.

### Tests

These results are for the first commit of this task.

The maintainer replaced the full local pytest run with the tests this change can affect.
The full suite did not run locally and is left to CI on the pushed commit.

All results are for the committed code, on Python 3.14 unless named otherwise:

- `ruff check` and `mypy` passed.
- 1,062 tests passed: the new and changed test files and the tests of the edited modules
  and of their direct users.
- The four new or changed test files also passed with terminal colours on, as in GitHub
  Actions, and on Python 3.13 (230 tests each).
- Two runs without delegated review, one in `grammar-v1` and one in `acceptance-1`, gave the
  same 381 files and the same command output as the base commit, once run IDs, times and
  digests were masked.
- 179 tests were added in three files and none was removed. They take about two and a half
  minutes.

### Review

Risk tier high: a coordinator, eight specialists and one independent verifier. All
confirmed defects were fixed. Two points were declined: `mapping_sha256` and the report
schema, both explained above. The coordinator checked the fixes in three rounds and
found further defects in each, which were fixed too. The last fix, for a `decisions` folder that cannot be
listed, follows its tested patch. Only the order of refusal codes was changed afterwards, to
the contract's; that has a test and no second reviewer. The comment-hygiene check did not
run because its tool is not installed.
- 2026-12-25T00:45:03Z: verification pass
- 2026-12-25T00:45:03Z: Implemented contract section 14 for pipeline cards; full suite left to CI.
- 2026-12-25T02:47:17Z: verification pass
