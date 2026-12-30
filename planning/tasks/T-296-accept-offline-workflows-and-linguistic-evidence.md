---
id: T-296-accept-offline-workflows-and-linguistic-evidence
title: Accept offline workflows and linguistic evidence
status: completed
priority: medium
spec_ref: specs/v0.5.1.md#delivery-and-acceptance-plan
dependencies:
    - T-215-persist-setup-terminology-and-warn-on-misleading
    - T-292-report-exhaustive-note-level-skips
    - T-293-accept-claims-through-reviewed-calibration
    - T-295-bridge-authored-cards-into-delegated-review
    - T-287-enable-disabled-card-slots
    - T-301-build-the-usual-forms-of-meus-filia-and-dea
    - T-304-fix-setup-line-breaks-and-phrases-overwrite
    - T-306-read-newer-anki-packages-and-refuse-damaged
    - T-307-keep-deck-decisions-when-rows-move
    - T-308-protect-state-files-from-every-output
updated_at: "2026-12-30T02:53:18Z"
---

# T-296-accept-offline-workflows-and-linguistic-evidence Accept offline workflows and linguistic evidence

## Description

Independently accept FR-1 through FR-11 offline, from source to CSV, on one exact
candidate, including the linguistic judgments. T-216 owns native Anki acceptance.

## Acceptance

- Trace every offline acceptance clause to an executed scenario, expected result,
  source/config/candidate revision and evidence. Unavailable evidence is recorded as
  not evaluable, never as a pass.
- Run one mixed journey: source → setup → review → preview → generate → rename and
  re-export. Exactly 10 accepts and 2 rejects leave other rows open; PPP, supine,
  missing and future-participle controls hold. Valid reviews survive the rename while
  changed evidence invalidates only affected decisions.
- Require cards for all eight FR-4 cases from the spec's reconstructed rows, with
  recorded review and no source edits. Check exclusions, deponent and semi-deponent
  labels, displayed pipes and unchanged source checksums. A skip reason does not pass.
- Compare JSON, table and CSV skip reports. If the private snapshot is available, check
  its v0.4.0 counts (115 productive, 100 skipped; 65/24/2/6/2/1) with the released
  v0.4.0 package and account for all 215 notes on this candidate. Otherwise record the
  count check as not evaluable.
- Upgrade a v0.5.0 profile with recorded decisions and a checkpoint, enable each new
  setting and confirm that unrelated claim decisions, eligibility and the checkpoint
  survive. Confirm that unused new settings leave pipeline bindings unchanged.
- Verify T-293's result, whether calibration is enabled or recorded as disabled.
- Exercise FR-10 for pipeline and authored cards: a batch with an unresolved objection,
  blind review, correction and recheck, extension, expiry, revocation and curated refusal.
  Two-versus-one agreement cannot resolve an objection.
- Check terminology persistence, the suffix warning and all four Meaning combinations,
  including nominal cards if the contract covers them.

## Verification Notes

Use someone other than the implementing worker, and independently judged linguistic
fixtures. Report defects to the owning task and rerun affected scenarios after fixes.
Run the mandatory ruff → mypy → pytest chain. Follow the spec's compatibility,
evidence and permission requirements.

## Implementation Notes

Accepted offline on candidate `dced413993b233424f1e820ded0ab995d2d475cc` on 2026-12-30. An agent that implemented
none of these features ran the checks. It changed no program code and committed no scripts, tests or fixtures.

### History

The first run, on `7653eeeab5d92d1e6c40b03724d39bbe7da65152`, found one defect that broke FR-5: without a source
stream, the error about a missing or unusable verb checkpoint named no file. T-213 fixed it, and the set passed on
`a1456d35786eae81ca075642ea4c8ad410d9c860` with 598 checks. T-309 to T-312 then changed package code, which makes that
evidence invalid under the spec. The whole set ran again on the candidate above, with new scenarios for these tasks.

### How it was checked

- Real commands of the checked-out candidate, v0.4.0 and v0.5.0 from PyPI, and synthetic decks as CSV and as `.apkg`
  and `.colpkg` in both formats, exported with `anki` 26.9.3. Expected results come from the spec and the contract.
- 821 checks; the last run of each passes, and no defect was found. The 598 earlier checks passed at once and no
  expected value changed. Only the parser of the printed commands changed: they now start with `latinitas-cards`.
- Of the 223 new checks, 21 failed at first because of the check scripts, not the program. Four of these had a wrong
  expected value. Two expected `inspect` to name the set of backs, but contract section 12 asks for `current`. One took
  a column as not recognized that `setup` recognizes. One expected the verb checkpoint in the advice although it was
  still in its place; two other checks now cover the clause.
- FR-11, managed updates of Meaning and pipeline inputs use the synthetic captures and fixtures of `tests/`. T-309 uses
  collections that Anki's library wrote and imported into.
- Cards were rendered in Chromium with the reviewer stylesheets of Anki 26.9.3, not in Anki.
- `uv run ruff check` and `uv run mypy` passed. Evidence for pytest is the green build of the candidate,
  <https://github.com/fmueller/latinitas-cards/actions/runs/52655910685>, as the maintainer's loop asked; the suite
  was not run again here.

### Clauses

| Clause | Scenario | Result |
| --- | --- | --- |
| Mixed journey | One run over 44 notes: setup, 10 accepts and 2 rejects, preview, generate, renamed and changed export. 30 productive and 14 skipped notes; PPP, supine, missing and future-participle controls hold; only the changed `dīcere` loses its decision; sources unchanged | Pass |
| FR-1, T-305 | 54 noun and 35 adjective entries; labels and genders in three languages; missing or conflicting word class; separate nominal checkpoint; nominal and verb coverage counted apart | Pass offline |
| FR-2 suggestions | 11 verbs, two with a suggestion and nine without; table cut, removed and edited; a suggestion is not an acceptance | Pass |
| FR-2 calibration, T-293 | The records of T-291 and T-293 say "not evaluable" and disabled | Disabled state confirmed; calibrated cards not evaluable |
| FR-2 withheld analysis | Placeholders, neutral and hidden, rendered on verb and nominal cards with accepted and withheld roles; German and English, light and dark; managed update to both new modes | Pass in Chromium, managed update with synthetic captures |
| FR-3 | Sheet format, nine refusal codes, no partial import, repeated import, archive, fixed text for an empty reason | Pass |
| FR-4 cases | All eight rows make cards from CSV and four package formats; pipes shown; sources unchanged | Pass |
| FR-4 controls | 27 accepted entries, also both inline forms, with forms, separated text and cards; 37 refused entries with code and fragment; exclusions; deponent and semi-deponent labels in three languages | Pass |
| FR-4 reports | JSON and CSV rows equal; the table shows every lemma; totals agree with the rows; the short preview says what it leaves out | Pass |
| FR-4 private counts | 115/100 and 65/24/2/6/2/1, and the 215 notes | Not evaluable: the snapshot is not available |
| FR-5 | Rename, foreign collection, conflicts, lost and damaged state, moved profile, kills during a write | Pass |
| FR-5 errors | Every error about a missing, damaged or foreign checkpoint names the file. The printed steps were followed literally for restored, copied and renamed CSV files and packages: same IDs, and recorded rejections still count | Pass |
| FR-5 advice and refusals, T-310 | The printed steps for a wrong or misplaced checkpoint, `--approve-scope`, a missing identity file and an unconfirmed stream were followed literally for CSV files. The ways back to an earlier export return its IDs and the rejection. The approval for a checkpoint stops before any write if decisions, managed state, a mandate or an identity file lie at its place. Unknown recipes are refused in new scopes; a stored mandate with one still counts | Pass |
| FR-6 | Markdown, JSON and docs agree; six CSS cases; `preview` and `inspect` of a CSV report the comparison as unavailable, with the reason and the next step | Pass offline |
| FR-7, FR-8 | Saved terminology equals the override; suffix warning before writing | Pass |
| Setup, help and identity file, T-312 | Terminal sessions for a CSV and a package: Enter keeps the recognized meaning field and gives the same profile as `--non-interactive`, `-` saves none. The identity file of another CSV is refused by six kinds of path with no file changed, and the printed copy step works. Eight other cases write the same files as `a1456d3`. A hard link is not refused, but only the link is replaced and the other CSV's file stays as it was | Pass |
| FR-9 presentation | Four Meaning combinations on verb and nominal cards; preview equals CSV. Rendered in German and English, light and dark: fronts with Meaning shown and hidden, backs inline and as disclosure. A hidden Meaning is neither in the markup nor in the accessibility tree. Enter and Space toggle the disclosure and do not reach the page | Pass in Chromium |
| FR-9 review keys, T-311 | Verb and nominal cards, two languages, light and dark: `1` to `4` reach the page with one press, with the focus by Tab or click and the control open or closed. Other keys, also Shift or Ctrl alone, release the focus. A held key toggles once; Tab and Shift+Tab pass the control; text, paste and drop are refused. Fronts, inline backs, CSS and the text of the acceptance panel are unchanged. Earlier development backs are reported as different or `custom`; after the change by hand they are recognized | Pass in Chromium and with Anki's library |
| FR-9 updates | Hiding Meaning through `managed` with synthetic captures: seven incompatible destinations refused at planning and at emission, six stale approvals refused before writing, each with the next step; switch to the disclosure backs and back | Pass offline; the update in Anki belongs to T-216 |
| Managed updates for every source ID, T-309 | IDs and a scope with `&`, `<`, `>` and quotes, verb and nominal notes, CSV and package, in collections written by Anki's library: capture, adopt, plan, approve, emit, import, observe and reconcile, with added cards. `a&amp;b` in place of `a&b` is refused. Stored files of `a1456d3` stay valid | Pass through Anki's library |
| FR-10 pipeline | Objection, blind review, two against one, extension, expiry, revocation, reauthorization; another source inventory; missing and damaged mandate; unknown origin; changed criteria; human refusal | Pass |
| FR-10 authored | Correction and recheck, revocation | Pass |
| FR-10 curated refusal | An authored batch with a synthetic `curated/1` item: refused with `human_approval_required`, although the mandate names it; the ordinary card of the batch is accepted. The same item in a pipeline batch is withheld as `projection_changed`, because a pipeline run has no such card | Pass |
| Contract D3 | Each of seven deck settings turned on: human and automatic decisions on the profile's pipeline cards end, delegated ones stay; turned off, they count again. A changed note mapping ends delegated ones too. Automatic decisions used a synthetic policy | Pass |
| FR-11 | Two PPP cards added; 17 wrong results not confirmed; 11 unsafe additions and 7 stale inputs refused | Pass offline |
| Upgrade | Five v0.5.0 decisions and the checkpoint survive each new setting and all together; pipeline bindings unchanged | Pass |
| T-299 to T-304, T-306, T-307 | Each case compared with v0.5.0 | Pass |
| T-308 | 128 pairs of a command and a state file refused, files unchanged; the same commands write a fresh file | Pass |

All seven named output changes occur as described, and no eighth one was found. The lost completion card of `sum`,
which the previous run reported, is now part of change 1 in the spec.

In 1,860 random decks the exit codes equal those of v0.5.0, and each of the 746 differing notes falls under change 1
(492) or change 6 (254). Authored, split, form-parsing, phrase and pipeline samples were equal too. The independent check
compared 360 further decks: exit codes and CSV bytes equal those of `a1456d3`, and against v0.5.0 a comparison of every
field found only changes 1 and 6.

The text `preview` names no file for a missing verb checkpoint of a CSV. This does not break FR-5: it is a notice of
a read-only command that exits 0, the v0.4.0 goldens fix it, and `generate` and the report forms name the file.

### Independent check

A second agent checked this run on 2026-12-30 with its own scripts. It accepted the program and found no defect.

- The 21 first-time failures came from the check scripts. For some, the cause is inferred from the failed rows, because
  the first versions of the scripts are gone. Two more new checks than named above changed their expected value:
  `S36-csv-nominal-plan` and `S39-recipe-extend`. Neither value was taken from the output under test.
- It ran points that had no asserted check here: the native kit with `--special-guid` through Anki's Python API, stored
  managed files of v0.5.0, `claims inspect` with old and new disclosure backs, "changed meanwhile" through a real command,
  and the way for an earlier export that is in no stream. All passed.
- It broke the program on purpose in ten ways, and the checks noticed eight. They missed a removed early refusal in
  `annotations segment`, which it saw working in the real program, and a wrong sentence about `managed reconcile`: S36
  runs the right step but does not compare the whole sentence.
- Some steps counted as "followed literally" are written into the scripts instead of read from the message. The main
  ones were followed again as printed.

### Latin

An agent judged the Latin from references. This is not a review by a human expert.

| Group | Source | Judgment |
| --- | --- | --- |
| Principal parts of the verbs | Lewis and Short, entry of each verb | Correct |
| `loquī`; `audēre`, `gaudēre` | Lewis and Short; Bennett §114 | Labels correct |
| Nouns and genders; common gender | Lewis and Short; Bennett §15 | Correct |
| Adjectives | Lewis and Short | Correct |
| `fīliābus`, `deābus`; `mī` | Bennett §21.2.e; §86.2 | Correct as the usual forms |
| Splits and explanations of regular verbs | Bennett §97, §118, §119 | Correct |
| The 1,185 rows of the bundled verb table | Lewis and Short | Each has `āvi, ātum` and a transitive use |

Doubtful, but not blocking:

- Lewis and Short does not mark the length of the stem vowel in `iussī`, `lēctum` and `absūmpsī`.
- `coepī` and `coeptum` under `in|cipere` follow the source, but belong to another verb than `incēpī` and `inceptum`.
- `ventum` is a passive participle only in impersonal use.
- `fīliīs` and `deīs` are possible too; Lewis and Short has `diis` for `dea`. `meus` occurs as a vocative in Vergil.
- `tue` as the vocative of `tuus` is built as in v0.5.0. No source was found that confirms it.

No code that builds or explains Latin forms has changed since `a1456d3`, so these judgments were not repeated.

### Not evaluable here

- The private v0.4.0 counts and cards accepted through calibration, as in the table.
- Automatic acceptance on the final code. T-298 decides it.
- Grading and the other shortcuts of the reviewer in Anki, its import dialog, and display and scheduling there. T-216
  owns them, also the update of Meaning and layout for FR-9 and the added cards for FR-11. The browser shows only that
  a key reaches the page.

### Limits

- Not every alternative that a message prints was followed. For an unconfirmed CSV, the way for an earlier export that is
  in no stream was only read.
- "The stream changed meanwhile" was checked at the function that raises it. No command was made to hit the race.
- Text from an input method was simulated by inserting text without a key event.
- Another letter case of the identity file's name was not tried, because this disk distinguishes case.
- 2026-12-29T07:25:47Z: verification pass
- 2026-12-30T02:53:18Z: verification pass
