---
id: T-295-bridge-authored-cards-into-delegated-review
title: Bridge authored cards into delegated review
status: completed
priority: medium
spec_ref: specs/v0.5.1.md#delegated-agent-review
dependencies:
    - T-285-record-explicitly-delegated-agent-card-review
updated_at: "2026-12-27T11:36:31Z"
---

# T-295-bridge-authored-cards-into-delegated-review Bridge authored cards into delegated review

## Description

Extend T-285's delegated review to externally authored cards in the current `authored`
format, through the bridge approved in T-207. Reuse its decisions, mandate checks and
reports; add no second store.

## Acceptance

- Bind exact authored content, render, provenance and delegated decisions. An eligible
  authored card passes review, preview and learning CSV with its delegated origin shown.
- Refuse changed content, changed provenance, unsupported input versions, card kinds
  outside the mandate and `curated/1` cards.
- Structural `authored export` stays separate from delegated eligibility, and structural
  validity never grants acceptance.
- Delegated authored exports write receipts with their own origin. Revocation or changed
  content produces the manual handoff without claiming an installed Anki change.
- Existing authored imports, note identities and historical receipt readers keep their
  behaviour or refuse unsupported versions explicitly.

## Verification Notes

Exercise public commands for the positive journey and each refusal. Read FR-10, the
approved bridge contract, authored_import.py, authored_export.py and export_receipts.py.
Context fit is unverified.
Run the mandatory ruff → mypy → pytest chain. Follow the spec's compatibility,
evidence and permission requirements.

## Implementation Notes

Implemented as §14 and §15 of `docs/v0.5.1-contract-proposal.md` prescribe. The contract,
its examples, the spec and `delegated_rules.py` are unchanged, so no pipeline decision
becomes `policy_changed`. `docs/delegated-authored-review.md` is the user guide, from the
mandate to the CSV of one card, and a test runs its commands.

### Modules

- `delegated_authored.py` has everything that is special to authored files: requests,
  records, preview, export and receipts in `<input>.latinitas-review/`.
- `delegated_pipeline.py` keeps the parts that both inputs share. There is no second store
  and no changed stored format. An authored receipt is the existing version 2 with its own
  `run_id`.
- `delegated_policies/authored-{vocab,form,qa}.json` name 92, 119 and 118 sections of the
  bundled Bennett grammar (92, 124 and 92 kB).

### Conflict in the contract, resolved

§14 said that `authored preview` also prints each card key. The task requires that the plain
command keeps its exact output, so the key is printed only with `--delegated`. The maintainer
approved this on 2026-12-27, and §14 now says `authored preview --delegated`.

### Choices the contract left open

- An item with `status: skip` is `human_refused` whatever happened to it before, because
  §14 calls `skip` the learner's refusal and ranks that code before `projection_changed`.
  Only the codes for damage and reserved tags come first. The preview lists skipped cards.
- `reauthorize` handles the cards it can read if the `decisions` folder cannot be listed,
  names the folder as `not_stored` and ends with status 1. This also applies to pipeline
  runs, where the command ended with status 0 and did not mention the other cards.
- Another schema version or an unknown kind refuses the whole file. An absolute path in an
  authored scope is refused, because a copied delegation directory would still reach the
  old file.
- An export replaces a CSV only if an earlier receipt of the same run lists its bytes. The
  receipt is written before the CSV files, and an unchanged repeat adds none.
- A damaged receipt or two newest receipts refuse the export. §14 has no code for this;
  preview calls them `export_receipt_unreadable` and `export_receipt_conflict`.
- The qa policy covers cases, prepositions and main clauses, not subordinate clauses. The
  guide says what an excerpt must show. A later edit of a policy makes every decision of
  that kind `policy_changed`.

### Known limits and left to later owners

- Plain `authored` commands still end with an uncaught `RecursionError` on extremely nested
  JSON, as before this task. The delegated commands refuse such a file, and
  `record-delegated` still stores objections.
- Through some chains of links, an export can put a CSV beside review files. It replaces
  nothing, and readers ignore the file.
- A link whose target is missing and has no reviews is refused by `record-delegated`, also if
  the link took the place of the reviewed file. Reviews beside the link can be older ones, so
  storing there could hide the objection. The message says how to record it.
- `pipeline export` does not check whether its output is among mandates. Only the authored
  export does. Two reasons of `pipeline handoff`, `current_eligibility_unavailable` and
  `legacy_receipt_missing_acceptance_commitments`, are explained in no guide.
- If a missing review directory is restored while an export reads it, that one report can
  be outdated. Nothing is written, and the next command shows the true state.
- T-216: installed Anki behaviour was not checked.

### Review

Independent `conventional-review` at the high risk tier: a coordinator, five specialists,
four verifiers and an overall check, then two reviews of the fixes. No unauthorised
acceptance was found. Fixed: the export report left out open objections; a revocation gave
no manual action if the record was damaged and the card was not in the loaded file; the
reason for skipped items; a success report without files if the review directory appeared
during an export; an escalation request refused without need for pipeline runs; and a lost
objection after a `RecursionError`. The comment-hygiene pass was skipped because
`uncomment` is not installed. The repository's mutation adapter covers only the research
reader, so the reviewers used single hand-made mutants.

### Checks

All on the final code, Python 3.14. The full suite did not run locally, as the maintainer
decided for this loop; it is left to CI, also for Python 3.13.

- `uv run ruff check` and `uv run mypy` pass.
- 1,041 cases in 31 test files passed: delegated, authored, receipt and policy tests, the
  pipeline review, grammar pipeline, presentation and source stream tests, the CLI contract
  tests, `interaction_test.py`, `corpus_output_test.py`, the CLI happy paths and the golden
  replays. They ran in three groups.
- `delegated_authored_test.py`, `delegated_review_test.py` and `delegated_files_test.py`
  also passed with terminal colours on (148 cases).
- Every command of the guide ran in a terminal as printed. Front and back of the delegated
  German card were rendered from the CSV and inspected.
- 2026-12-27T11:36:31Z: verification pass

### Corrections after the acceptance check, 2026-12-27

- `record-delegated` stores an objection also if the input cannot be read or a directory took
  its place. Before, the check of the argument ended the command.
- The authored policies gained the sections that the guide's table promised. `vocab`: 18, 27,
  78, 81, 92, 118, 144. `form`: the same and 19, 67, 74, 75. `qa`: 144, 233, 235, 255, 258,
  265. The table names what is left out on purpose: 55 and 58, and for `vocab` also 57 and 59.
  Earlier authored decisions become `policy_changed`; pipeline decisions do not.
- Preview and export report `manual_actions_incomplete` with the files if receipts are
  damaged, missing or from another directory, or if the review directory is a file.
- A delegated export refuses the default delegation directory also with `--delegation`, that
  of any other file, and linked folders of mandates, revocations, decisions and receipts.
- `docs/delegated-review.md` has a table of the codes with the next step for each.
- `cli_test.py` lists the two new `authored` commands. Its missing update made the build of
  f69030c red; the local runs had left this file out.

Review at the medium tier: a code reviewer, a reviewer for guides and policies, then two
passes over the corrections. They found two wrong next steps in the table and a first version
of the link handling that could hide an objection. All are fixed. No blocking finding is open.

Checks on the final code, Python 3.14; the full suite is left to CI:

- `uv run ruff check` and `uv run mypy` pass.
- Passed: 579 cases of the delegated, authored, receipt, policy, CLI, interaction and corpus
  output tests; 212 of the CLI contract matrix, source stream and pipeline review tests; 14
  E2E cases with the golden replays.
- `grammar_pipeline_test.py` was stopped after 49 of 149 cases, because it needs about a
  minute for each and uses neither authored cards nor mandates. The interrupt failed two of
  them; both passed alone.
- With terminal colours on, 205 cases passed in the changed test files, the guide test and the
  policy test. This run used the final text of the guides; the others ran before two last
  changes of wording in `docs/delegated-review.md`.
- All commands of the authored guide ran in a terminal as printed.
