---
id: T-210-round-trip-individually-attested-claim-review
title: Round trip individually attested claim review sheets
status: completed
priority: high
spec_ref: specs/v0.5.1.md#individual-review-round-trip
dependencies:
    - T-209-generate-reviewed-nominal-completion-and
    - T-187-implement-versioned-automatic-decisions-and-reuse
updated_at: "2026-12-26T09:09:03Z"
---

# T-210-round-trip-individually-attested-claim-review Round trip individually attested claim review sheets

## Description

Deliver FR-3 claims export-review/import-review through existing shared decisions
and the approved CSV contract. Own interchange before calibration consumers.

## Acceptance

- Export lemma/form/proposed role or value/evidence/fingerprint with empty verdict,
  reviewer/reason cells. Import only explicit accept/reject plus reviewer; blank
  rows stay open, no approve-all. Use internal mapping/default audit reasons.
- Mark 10 accept, 2 reject, rest blank: exactly 12 individual decisions. Identical
  reimport is idempotent. Untrusted/formula cells cannot alter canonical bindings.
- Stale/unknown fingerprints, edited bound evidence, duplicate/conflicting decisions,
  invalid verdicts or missing reviewers fail atomically with row diagnostics.
- Mark claims without a supported proposal as not acceptable in the sheet. Until
  T-211 supplies proposals, the ten accepted fixture rows are role labels.
- Import and `claims record` succeed while unrelated stored entries are stale. An
  explicit command archives stale entries and keeps their history.
- Accepted genuine PPP labels unlock eligible PPP cards; supine-only, missing and
  future-participle forms never become PPP. Preserve legitimate supine cards and
  fail-closed source/calibration drift checks.

## Verification Notes

Exercise public CLI positive/negative round trips and inspect unchanged blank rows
and store invariants. Run mandatory ruff → mypy → pytest chain; follow the full
spec compatibility, evidence and permission requirements.

## Implementation Notes

### Maintainer decision

On 2026-12-26 the maintainer, Felix Müller, was asked in
https://ampcode.com/threads/T-01a2a44a-a72c-759d-9d58-ce95d886744a: "May a reviewer explicitly accept
a form like `futūrus` as a perfect passive participle?" He answered "Yes to 1 and 3 as recommended";
this was point 1. An agent recorded the decision here.

- A named reviewer may accept such a form explicitly, which makes its two PPP cards. `claims record`
  already allowed that in v0.5.0.
- The import never proposes or accepts it by itself. A test covers this. The exported sheet shows the
  role of the position, as section 9 of the contract and the frozen sheet require.
- "Never become PPP" in the acceptance above therefore means never without such an acceptance. A
  supine in a PPP position behaves the same. The guide tells reviewers to reject both.

### What it does

- `claims export-review` writes the open claims of a deck as `latinitas-claim-review/1`, with
  `--all` every claim. `claims import-review` checks every row while it holds the lock of the
  decision file, then writes once or not at all. The fingerprint alone names the claim; the
  other exported cells except `status` are only compared.
- The contract sheet gives 10 accepted, 2 rejected and 10 untouched claims. A second import
  changes neither the bytes nor the modification time.
- Stale entries no longer block `claims record`, `import-review`, `phrases select` or
  `phrases generate`. They are still reported.
- `claims archive-stale` lists stale and duplicate entries. `--all` moves stale acceptances;
  rejections and duplicates need `--entry`. The old file is copied before version 3 replaces it.
- Before it calls an entry stale, it reads every note as a verb, as a noun and as an adjective,
  without the source-tag filter and also if nominal cards are off. It undoes no other setting:
  `--all` also archives an acceptance that would count again if an earlier parsing setting,
  language, note type or note returned, as section 9 says. It refuses while a note or a row identity cannot be read, and if
  the deck, the profile or the identity file changes before it writes.

### Decisions where the contract is silent

- `--out` must be a new file. Rows without a decision are counted as `blank`.
- `rejected_before_separation` is exported as open. Empty rows are skipped, and outer spaces of
  the reviewer and the reason are removed.
- With `--json`, the list goes to standard error before the write and is repeated in the report.
- Corpus files still refuse new decisions while they hold stale ones; the contract does not
  mention them.

### Module ownership

Section 15 does not list T-210 for `review_adapters.py` and `preview_export.py`. The loop, not the
maintainer, allowed these edits because no other task was active. They are limited to the archive
and the reporting of stale entries. `commands/principal_parts.py` changes one message.
`phrase_inputs.py` and `commands/phrases.py` have no owner in the table; D11 ("block nothing")
required the change there. The contract is unchanged.

### Tests

The maintainer replaced the full local pytest run with the tests this change can affect. The full
suite is left to CI on the pushed commit and has not passed locally.

- All results are for the final code of the pushed commit. `ruff check` and `mypy` (307 files) passed.
- 84 affected test files passed (2950 tests, 2 skipped): the changed files, tests of the edited
  modules and their users, the scans of the source tree, all unit tests and the golden replays.
- The nine changed or added test files passed with terminal colours on, as in GitHub Actions
  (435 tests).
- A scratch run of 12 parallel imports recorded all 12 decisions, and 40 imports killed at random
  left no decision file or a complete one.
- `comment-hygiene` did not run, because `uncomment` is not installed.

### Review

Risk tier high: a coordinator, five specialists, four independent challenges and two re-reviews of
the fixes. Blocking findings, all fixed: a test with the old command list, stale entries that still
stopped phrase selection, and a crash of `archive-stale` on packages with a second note type. The
crash came from a fix during the review; its own fix was tested but not reviewed again, as agreed.
Also fixed: `--all` archived decisions that a bad tag, a missing ID, a word class, nominal
cards being off or a change during the run only hid; conflicts hidden by another problem of the row; the missing count
of stale rejections; cells over 131,072 characters; misleading notes and guide sentences; and
behaviour that no test covered.

### Follow-up after the independent check

The check of the first commit found no lost, changed or misassigned decision, and its build passed.
Two defects were fixed:

- The `lemma` cell showed card HTML, such as `dare<br>(veraltet)`. It is now plain text. Noun and
  adjective lemmas were escaped too, visible in `īnsul'a`, so both kinds are decoded once. A sheet
  exported by the first commit with such a lemma fails with `bound_cell_changed`; export it again.
- The texts of `archive-stale` said that an entry hidden by a setting stays in place. Only the tag
  filter, a word class and nominal cards being off keep it. The behaviour is unchanged.

The loop, not the maintainer, also accepted the edits in `phrase_inputs.py`, `commands/phrases.py`
and `commands/principal_parts.py`.

On the final code of this follow-up, `ruff check` and `mypy` passed, and so did 15 test files (698
tests): the changed one, the users of the two edited modules and the scans of the source tree. The
changed file also passed with terminal colours on (41 tests). The new test failed before the fix.
The full suite was left to CI. It passed on bc05478 with Python 3.13 and 3.14:
https://github.com/fmueller/latinitas-cards/actions/runs/51901258512. The loop then checked and
accepted that commit. Only this note and the Taskrail state changed afterwards.

### Left open

- T-212: the setup warning about a stale rejection names its position, not its digest.
- Later: if syncing the directory fails after a write, the command reports an error although the
  file has changed. List the entries again before you repeat `--entry`.
- Later: `archive-stale` reads the deck three times, partly while it holds the lock, so it takes
  seconds on large decks.
- Later: the note on two stored acceptances of `-` says that one can count; neither can.
- 2026-12-26T09:09:03Z: verification pass
