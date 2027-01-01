---
id: T-217-audit-deck-follow-up-compatibility-and-release
title: Audit deck follow-up compatibility and release readiness
status: completed
priority: medium
spec_ref: specs/v0.5.1.md#delivery-and-acceptance-plan
dependencies:
    - T-298-requalify-bounded-automatic-acceptance
    - T-204-check-v0-5-0-release-readiness-without-publication
updated_at: "2027-01-01T11:32:45Z"
---

# T-217-audit-deck-follow-up-compatibility-and-release Audit deck follow-up compatibility and release readiness

## Description

Independently audit drift, coverage, docs and readiness after whole-spec acceptance.
This task grants no publication authority.

## Acceptance

- Compare public contracts to approved revisions and all requests; maintain
  bidirectional clause → task → scenario → result/evidence mapping. Resolve semantic
  gaps instead of treating structural coverage as acceptance.
- Verify unchanged v0.4.0 profiles/German goldens, stable identities/verb ordinals,
  fail-closed drift, migration/recovery and native scheduling evidence. Reject stale/
  absent evidence and rerun affected checks after fixes.
- Supply runnable docs for all requested workflows and limitations, accurate
  checkpoint semantics and documented unsupported input-specific outcomes.
- Own top-level documentation for every visible addition in FR-1 through FR-11: README,
  the AGENTS.md command list, `docs/agent-cli-contract.md`, `CHANGELOG.md` and the
  workflow guides. Cover nominal setup, review sheets, skip reports, checkpoints,
  reference setup, presentation, card additions, human attestation, delegated review
  and automatic authority. Audit those
  documents against actual release behavior; drift is a finding, not a passing count.
  Do not expose private source material or internal sample counts in public notes.
- Set the version to 0.5.1 in `pyproject.toml`, `uv.lock` and the release tests before
  building artifacts. This does not change the implementation digest.
- Require v0.5.0 readiness, exact-candidate linguistic/native acceptance, findings
  closed, T-298's result on the same code and maintainer readiness acceptance. State a
  disabled calibration or withheld automatic acceptance as a release limitation. State
  that human pipeline reviews are needed again after the upgrade, and the `-` change. Build/install/check artifacts and record
  hashes and mandatory-chain results on the same candidate.
- Document whether v0.5.0 can read a profile saved by v0.5.1, with and without new
  settings, and how to go back. Test it with the released v0.5.0 package; its profile
  models reject unknown settings.
- Do not publish/tag/push/trigger releases or unblock maintainer gates. Publication
  requires a separate authorized release task/procedure after readiness.

## Verification Notes

Read-only drift/gap audit first. Collect all package code fixes before applying them,
because any such fix invalidates affected T-296 and T-216 evidence and T-298, which then
needs a new maintainer authorization. T-298's registry change alone does not. Finish
with a digest check and one fresh ordinary export.
Unavailable native/reference evidence blocks readiness; report failed/not-evaluable.

## Implementation Notes

**The maintainer accepted v0.5.1 as ready on 2027-01-01.** The audit found no blocking defect in the program. The
build of the last text commit is green, so the task is complete. Readiness permits no merge, tag or publication.

### Readiness decision

On 2027-01-01T10:26:05Z Felix answered the three open questions: "Yes to all three, and plan all seven fixes". The
coordinator passed on his answer. It means:

1. The contract wordings in `368ae69` and `0ee43a2` are approved.
2. The changelog and the release record may say that saved profiles with an automatic approval from v0.5.0 need the new one.
3. v0.5.1 is accepted as ready, with the known limits and the package findings below. Fixes for all seven findings are
   planned in tasks of their own, outside this task.

The coordinator reported the evidence for the last conditions:

- The final independent recheck of `c6445b5` found nothing that must be fixed. Commit `482c9f3`
  makes two steps for going back clearer, as the coordinator asked.
- The [build of `c6445b5`](https://github.com/fmueller/latinitas-cards/actions/runs/53071823027) is green in every job.
- The [build of `092e54a`](https://github.com/fmueller/latinitas-cards/actions/runs/53127521147), the last text commit, is green
  in all 13 jobs on the first attempt. It ran the full test suite. Later commits of this task change only this note and
  `planning/STATE.md`.
- The final export with private inputs was accepted on the wheel `545d056c…`. It holds for `d32e4a86…`, because all 428
  package files are equal. SHA-256 of its public log archive:
  `933f05fba2378860102349a729afc8af46b1bd9d260d3b0fcaf6c7b36bbc9101`.

### Candidate and files

- Version 0.5.1, built from the clean commit `10f699e98b3440d5d9d22491b56fb07c300d4fa9` with `scripts/check-dist.sh`. Later
  commits of this task change only this note, `docs/upgrade-v0.5.1.md`, `docs/release-v0.5.1.md` and `CHANGELOG.md`. No
  package contains the changelog or a file from `docs/` or `planning/`, so the files below stay valid.
- An earlier build from `6ca6dd84efb5d07898af5bd0e5ac13d2ea90c629` has older guides and an older README. All 428 files under
  `latinitas_cards/` are equal byte for byte in both wheels and in both source archives; only the README, the metadata that
  contains it and the list of checksums differ. Results of the earlier wheel therefore hold for the new one.
- Implementation digest `0ab98ed6c576f1ec7765615ea6cce5be36c9793d953732f7cc5d56e159c76cea`, computed in the checkout and in
  both installed wheels. All 428 installed package files equal the checkout.
- Since `04f8ea6`, the candidate of T-296 and T-216, `src/` differs only by the 43 lines of T-298 in
  `acceptance_registry.py`.

| File | SHA-256 |
| --- | --- |
| `latinitas_cards-0.5.1-py3-none-any.whl` | `d32e4a86b1c666b3de28ae5c5419c039c6d4c9ff3cac995a07e7b5ca2aa29c52` |
| `latinitas_cards-0.5.1.tar.gz` | `503239f0c31c4fc06db5a82cae2ceb7ed18d9910b88027cb7f8366f637897390` |
| Earlier wheel, `6ca6dd8` | `545d056c0a7660f75f88951a4925669845826d50cee6f25fa2d1d004591cc1b3` |
| Earlier source archive, `6ca6dd8` | `03d62b0b4470258675119bce4e0f5f6034964aa1cab898101debfed5ca86c255` |

The wheel has 435 files and the source archive 440: the package, its public references, the licenses and the metadata. A search
for private paths, keys and thread links found only the approval text in the policy records, which v0.5.0 has in the
same form. A second build gives other hashes, so files that a release workflow builds need their own check.

Both files of each build install in fresh Python 3.13.5 and 3.14.7 environments outside the checkout. With the earlier
wheel, the scripts for the deck, spreadsheet, stream, pipeline and delegation guides and for upgrade and going back ran in both. Their
results agree with each other and with the checkout, apart from random IDs, digests and times.

### Clauses, tasks and evidence

"T-296" and "T-216" mean the clause tables in those notes, both for `04f8ea6`. Every task named here is completed, but
the evidence is what the last two columns name.

| Clause | Tasks | Offline evidence | Native evidence, or why there is none |
| --- | --- | --- | --- |
| Rules for every feature (Planning Boundary) | T-206, T-284, T-213, T-209, T-298 | T-296 "Upgrade": five v0.5.0 decisions and the checkpoint survive each new setting, and pipeline bindings stay unchanged. "Contract D3": a changed setting ends the decisions it binds. T-298: one requalification. This note: human reviews are needed again; verb card slots and golden CSVs are unchanged | T-216 J3, J4: verb cards keep their ID and number |
| The seven output changes | 1: T-208; 2: T-284; 3: T-210, T-307; 4: T-299; 5: T-301; 6: T-302, T-303; 7: T-307 | T-296, text below its table: all seven occur as described, no eighth was found; 1,860 random decks differ only by changes 1 and 6. Change 1 was repeated here: with `-` accepted and `esse` and `fuī` rejected, v0.5.0 exports completion and recognition cards of `sum` and `-`, v0.5.1 only the recognition card of `sum` | None needed |
| Shared contracts | T-206, T-207 | Payloads compared with approved commit `f0216bf`; later changes below | None needed |
| FR-1 nouns and adjectives | T-209, T-305 | T-296 FR-1 | T-216 J1–J7 |
| FR-2 suggestions | T-211 | T-296 FR-2 suggestions | Not rendered on cards until accepted |
| FR-2 calibration | T-290, T-291, T-293 | Not evaluable; stays off. A limit of the release | Not applicable |
| FR-2 withheld analysis | T-212 | T-296 | T-216 D1, D2, W1, W2 |
| FR-3 review sheet | T-210 | T-296 FR-3 | T-216 own journey |
| FR-4 parsing and skip reports | T-208, T-292, T-302, T-303 | T-296 FR-4 | T-216 D1, D2 |
| FR-4 private counts | T-296 | **Not evaluable**: the private snapshot is not available | None |
| FR-5 checkpoints and streams | T-213, T-307, T-310, T-313, T-314 | T-296 FR-5 | T-216 own journey; T-313 and T-314 offline only |
| FR-6 reference setup, styling, packages | T-214, T-306, T-315 | T-296 FR-6 | T-216 J1–J7, C1–C4 |
| FR-7, FR-8 setup clarity | T-215, T-304, T-312 | T-296 FR-7, FR-8 and setup | None needed; no card changes |
| FR-9 meaning | T-284, T-294, T-311 | T-296 FR-9 | T-216 D3, M1–M9 and the key checks |
| FR-10 delegated review | T-285, T-295, T-316 | T-296 FR-10 and D3 | T-216 A1–A4, P1–P5 |
| FR-11 added cards | T-287, T-309 | T-296 FR-11 and T-309 | T-216 S1–S5 |
| Older defects | T-299, T-300, T-301 | T-296, each compared with v0.5.0 | None needed |
| State files safe from every output | T-308 | T-296: 128 refused pairs, files unchanged, without a comparison with v0.5.0. The T-308 note compares v0.5.0 only for `split`, with three kinds of state file | None needed |
| Automatic acceptance on the final code | T-298 | T-298 on `f4178ed`: fresh export and refusals | T-298, native import |
| Offline, native, readiness | T-296, T-297, T-216, T-217 | Those notes and this one | As above |
| Exclusions | All | No new command writes to Anki, downloads a dictionary or accepts everything at once | None needed |

Read backwards, each delivery row of the spec and each task from T-206 to T-217, T-284, T-285, T-287 and T-290 to T-316
appears above. `taskrail coverage` reports 11 of 11 areas; that is structure, not acceptance. Builds
[52832456764](https://github.com/fmueller/latinitas-cards/actions/runs/52832456764) for `04f8ea6` and
[53044311048](https://github.com/fmueller/latinitas-cards/actions/runs/53044311048) for `f4178ed` are green.

Gaps in the evidence:

- The private counts and calibration, as in the table.
- The repository has no record of the last release QA round. Only the coordinator reported it.
- The contract changed after `f0216bf`. Commits or notes record the maintainer's approval for T-213, T-295, T-305, T-306,
  T-307 and T-311. The wording in `368ae69` (T-305) and `0ee43a2` (Shift keys, T-311) had no separate approval until
  the readiness decision above.
- An agent, not a human expert, judged the Latin.
- Automatic acceptance could not be repeated here, because it needs private inputs and CLTK. The other thread's export
  covers it.

### What stayed the same

- `schema` values, option names and commands agree with the contract and its examples.
- The ten verb card slots, their ordinals and the registry digest `b1e7709e…` are equal in v0.4.0, v0.5.0 and both wheels.
- No golden CSV changed since v0.5.0. Since v0.4.0 only the two phrase CSVs did, in T-218 for v0.5.0. The printed goldens
  gained the notices of FR-6, FR-7, FR-9 and FR-4.
- One v0.4.0 deck with a decision and a checkpoint, copied to v0.5.0 and v0.5.1, gives byte-equal CSV files and
  checkpoints. Against v0.4.0 itself both drop `velle`, `nōlle`, `mālle` and `posse`, which is a change of v0.5.0.
- The golden, identity, template and transition tests, which include drift refusal, pass (67).

### Upgrade and going back

Tried with v0.5.0 from PyPI and the wheel, on synthetic data. A refused file is never changed. The user's version is
`docs/upgrade-v0.5.1.md`.

| File | Result |
| --- | --- |
| v0.5.0 profile, decisions, checkpoint in v0.5.1 | Work; CSV bytes equal; the files stay as they are |
| The same files back in v0.5.0, no new decision | Work; CSV bytes equal |
| Decision file after a new decision (version 4) or an archived entry (version 3), in v0.5.0 | `preview` and `generate` exit 2, `claims` exits 1: `unsupported_version: deck claims require version 1` |
| The copy from before the upgrade put back | CSV bytes equal the old export; newer decisions are missing |
| The refused file deleted instead | Exit 0 without a message; **decisions are lost and rejected cards return** |
| Profile saved by v0.5.1 without new settings, or with `--terminology user` or `--meaning-front show` | Works in v0.5.0 |
| Profile with a new setting | Exit 2: `Profile validation failed: KEY: Extra inputs are not permitted`; `KEY` is `presentation`, `principal_parts.usage_notes`, `principal_parts.compound_pipes`, `principal_parts.deponent_layouts` or `nominal` |
| The same profile with the settings turned off in v0.5.1 | Bytes equal the v0.5.0 profile |
| Source stream or nominal checkpoint in v0.5.0 | Ignored without a message; rejections stored only in the stream return |
| v0.5.0 pipeline run in v0.5.1 | Human reviews are withheld with `binding_mismatch`; reading changes nothing, and v0.5.0 accepts them again |
| Run that v0.5.1 resumed or started, in v0.5.0 | `binding_mismatch` |
| Run with a delegated receipt, in v0.5.0 | `export` and `handoff` exit 1: `validation errors for ExportReceipt` |
| Profile with a v0.5.0 policy in v0.5.1 | Loads; cards withheld with `stale_evidence` |
| Profile with a `v051-` policy in v0.5.0 | Exit 1: `unknown_policy: requested policy tuple is not installed` |
| Managed state in v0.5.0 | Works for the published look and a CSV; own CSS or backs: `unknown schema/template/style layout`; package source: `missing text evidence` |

The managed row was tried with the checkout, whose package files equal the wheel. Managed updates of nominal notes and a
state with added cards were not tried in v0.5.0.

**Going back, followed literally.** A script reads every command and the transfer script from the guide and runs them, with
v0.5.1 until step 6 and v0.5.0 from step 8. Each deck also has a run without step 8 as control, in which the rejected cards
come back.

| Case | Rejected cards that came back |
| --- | --- |
| Decisions beside the source, with a copy from before the upgrade | None |
| Source stream with a renamed CSV export | None |
| No decision file before the upgrade | None |
| Stream with a renamed package; package without a stream; the copied profile instead of the settings | None |
| Rows moved since the upgrade, so that the copy no longer fits (`stale`), for decisions made with v0.5.1 | None |
| A copy that contradicts a newer decision (`conflict`) | None of those that counted. The case tells the stream to ignore the decision file beside the source, so the two rejections in that file did not count in v0.5.1 either |
| A card rejected with v0.5.0, then a row inserted above it. `stale_rejections` is 2, and v0.5.1 exports the card again with exit 0. The card is rejected again, or the rows are put back | None |
| `iussī + AcI` rejected, `--usage-notes` turned on, `iussī` accepted | None; the acceptance is printed |
| `ab\|sūmptum` accepted with `--compound-pipes`, `laudāvī` rejected. An acceptance that v0.5.0 cannot take would stop the whole batch with `invalid` | None; the acceptance is printed |
| A rejected note that v0.5.1 skips for its missing word class; the same with a row inserted above it | None, if the rows are put back or the card is rejected again in step 5. Without that, both cards return, so step 5 now asks for it |
| A rejection on a note that v0.5.1 skips in step 1 and that is stale for another reason in step 5: `iussī` with `--usage-notes`, `ab\|sūmptum` with `--compound-pipes` (twice), a corrected note (rejected with v0.5.1 and with v0.5.0) | None, if the card is rejected again in step 5. Neither list has this rejection. Without step 5 the cards return in three cases; in the two with `ab\|sūmptum` only the rejection is lost, because that form has no card |
| `amāvī` rejected with v0.5.0 in `amāre;<b>amō</b>; amāvī; amātum` with the separator `; `, then `amātum` changed to `amatum`. v0.5.1 has no claim for a note with cut markup, so step 8 has nothing to record and reports no `stale` | None, if the copy is renamed in step 8 all the same and the card is rejected with v0.5.0, as step 5 now says; an older rejection of `audiō` is kept too. With the steps of `482c9f3` the Perfect card returns |
| A card rejected with v0.5.1, then the ID of its note changed | None, if the card is rejected again, as steps 1 and 5 ask. Without that, it returns |

The deck of most cases also has nouns and adjectives. The transfer script also ran on 14,904 combinations of the three lists
for one claim and on 20,000 random pairs of notes: every rejection is recorded or printed, and every recorded acceptance
has its own value, sense, evidence and reason. That test does not show what v0.5.0 takes; the cases above do.

Accepted suggestions, an own translation and an acceptance in place of an older rejection are kept with their text and
evidence. Not kept, but printed by the script: decisions on nouns and adjectives; decisions on deponents if the profile has
four roles (with three roles v0.5.0 makes these cards, and a rejection of `loquor` was kept); decisions on notes that v0.5.0
skips because of usage text or `|`; an acceptance whose form v0.5.0 reads differently or not at all, or that the other list
contradicts. Only the renamed file has the names of earlier reviewers and the reasons for rejected claims without a suggestion.
If the copy had to be renamed, decisions on notes with cut markup must be made again.

**Pipeline cards, with six exported cards.** In the old run a new review in v0.5.1 gives `accepted` for all six, but `handoff`
lists all six as `acceptance_or_rendering_changed`, and `export --reconcile-receipt` writes none. A new run with new reviews
writes all six, with the same `LatinitasID` and equal rows. `current_eligibility_unavailable` goes away when the recipe is
back, unless an export ran without it; then it stays.

### Findings in package code

The code was left alone. None is a new defect that blocks the release.

| Finding | Shortest reproduction | v0.5.0 | For users |
| --- | --- | --- | --- |
| The advice for `stale_evidence` is to resume or rerun, which does not help after the upgrade | `pipeline report` for a profile with a `v050-bounded-…` policy | Same text, but the case is new | Medium; the upgrade guide has the steps |
| `inspect` tells owners of the backs of development versions that they may keep them | `inspect` on a package with such backs | No such check | Low; those backs were never released, and the guide corrects it |
| A lost `<source>.claims.json` goes unnoticed without a stream | Reject a card, delete the file, `generate`: exit 0, the card returns | Same | Medium; documented with the advice to back up |
| A decision file at the place of the nominal checkpoint goes unnoticed in a deck without nominal cards | Rename `d.csv.claims.json` to `d.csv.latinitas-nominal-cards.json`, `generate`: exit 0, the rejected card returns | Same; it has no such place | Low; no guide promises otherwise |
| A renamed principal-parts column gives an empty CSV and exit 0 | Rename the column in the source, `generate` | Same, byte for byte | Low; each note is reported as `missing_principal_parts_field`, and the cards return with the old name |
| If `--usage-notes` makes a note skipped, `claims list` neither shows its decisions nor reports them as stale | Reject `iubeō` in `iubēre, iubeō, iussī, iussum + Akk. foo`, turn `--usage-notes` on, `claims list --json`: no decision, no diagnostic | No such setting | Low; the note makes no cards then, and the decision counts again when the setting is off. It matters for going back, and the guide has a second list for it |
| Runs with phrase recipes look policies up only at revision 1 | From the T-298 note | Same | None now; every installed policy has revision 1 |

### Documents

- The upgrade guide and the release record are new. README, the command list in AGENTS.md, the CLI contract, the changelog
  and the workflow guides now name every visible addition.
- Statements that automatic acceptance is off, or that named only v0.5.0 policies, are corrected. The two unexplained
  handoff reasons, the `Source Location` entry in later plans and the backup of the decision file are documented.
- The changelog stays under `[Unreleased]`, as `docs/releasing.md` asks, because there is no date.
- All guide commands ran on synthetic data except the phrase `select`, `recipes` and `export` walkthrough, the curated review
  and export walkthrough and the stages that need a hosted provider.

### Checks and limits

- Ruff, mypy, `taskrail validate`, `git diff --check` and the tests that read a changed file passed, with the release tests
  and `tests/integration/cli_test.py`. The full suite was not run here; the build of the final commit is its evidence.
- An independent reviewer read the document changes six times. Its findings are corrected. The coordinator's independent
  checks of `ff045ff` and `73d15d3` found errors in the guides, the second one rarer cases of going back; each was
  reproduced and corrected.
- Failed first attempts came from the audit scripts, not the program: an empty policy digest, a source copy without Git, a
  missing confirmation option, missing example files, separate deck scopes in one comparison and a time limit that was too short.
- Native evidence covers one Linux client with synthetic decks. AnkiMobile, AnkiDroid, sync, Windows and macOS were not tried.
- 2027-01-01T11:32:45Z: verification pass
