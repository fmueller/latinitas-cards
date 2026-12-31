---
id: T-216-accept-deck-follow-up-workflows-with-linguistic
title: Accept deck follow-up workflows with linguistic and native evidence
status: completed
priority: medium
spec_ref: specs/v0.5.1.md#delivery-and-acceptance-plan
dependencies:
    - T-296-accept-offline-workflows-and-linguistic-evidence
    - T-297-prepare-native-anki-acceptance-kit
    - T-309-manage-notes-with-html-characters-in-ids
    - T-310-correct-late-refusals-and-misleading-advice
    - T-311-let-review-keys-work-on-the-meaning-control
    - T-312-suggest-meaning-field-and-correct-import-help
    - T-313-keep-rejected-cards-out-when-nominal-state-is
    - T-314-say-when-decisions-of-a-stream-do-not-count
    - T-315-inspect-whole-collection-exports
    - T-316-skip-needless-assessment-in-pipeline-exports
updated_at: "2026-12-31T01:48:22Z"
---

# T-216-accept-deck-follow-up-workflows-with-linguistic Accept deck follow-up workflows with linguistic and native evidence

## Description

Independently accept FR-1 through FR-11 in a disposable Linux Anki Desktop profile, on the
exact candidate accepted offline in T-296, using T-297's kit. Private collection runs
need separate access and permission.

## Acceptance

- Trace every native acceptance clause to an executed scenario, expected result, client
  version, candidate revision and evidence. Failed or unavailable is recorded as such.
- Follow reference setup → native import → rename/re-export → managed update for a mixed
  nominal and verb profile. Nominal templates are added without renumbering verb cards;
  fields, identities, scheduling and history match before and after.
- Exercise old and custom CSS and the explicit migrations, never a production collection.
- Inspect displayed compound pipes, deponent and semi-deponent labels, and default,
  hidden, neutral and mixed morphology in German/English and light/dark, with no front
  leakage. Keep inspected captures.
- FR-9: apply the approved layout/update, inspect the Meaning choices and the keyboard
  disclosure, compare closed pre/post images, and exercise incompatible/stale refusal
  and the documented rollback.
- FR-10: import a delegated card, revoke its mandate and execute the manual handoff. No
  human origin is fabricated, and export eligibility grants no import or edit authority.
- FR-11: add approved PPP cards to a reviewed note with customized CSS/backs. Confirm
  exactly the new rows, unchanged existing cards, history and presentation, and refusal
  of stale and unapproved additions.
- If T-293 enabled calibration: install a calibration-accepted card, withdraw the
  calibration, regenerate and execute the handoff and resolution. History survives and
  the old acceptance is not asserted. If calibration is disabled, record this scenario
  as not applicable.

## Verification Notes

Synthetic fixtures cannot prove the reported collection's yield; record that limit.
A code fix invalidates affected evidence from T-296 and this task, so rerun it.
Run the mandatory ruff → mypy → pytest chain. Follow the spec's compatibility,
evidence and permission requirements.

## Implementation Notes

Accepted in Anki Desktop on 2026-12-31. No defect of the program was found. An agent that implemented none of these
features ran the steps. It changed no program code, script, test or fixture.

### What was tested

- Candidate `04f8ea6bbfcef30432bdf18b2fdcc5d05f2cc06f`, the one that T-296 accepted. `src/`, `tests/` and `scripts/` of the
  checkout equal it. Its implementation digest is `0ab98ed6c576f1ec7765615ea6cce5be36c9793d953732f7cc5d56e159c76cea`.
- Client for every row below: Anki Desktop 26.09.3 (`anki` and `aqt` 26.9.3), PyQt6 6.12.2, Qt 6.12.1, QtWebEngine 6.140.1,
  Python 3.14.7, Debian with glibc 2.41, X11 through Xwayland, in an orb.
- The kit of T-297 with `--special-guid`, only synthetic data and disposable profiles. Expected results come from the
  spec, the contract and the handwritten tables of `docs/native-v051-acceptance.md`.
- Layouts in Anki: *Latinitas Principal Parts* with 43 fields and 10 card types, *Latinitas Nominal Forms* with 71 fields
  and 19, CSS version 4, backs `inline-1` and `disclosure-de-1` (German) or `disclosure-en-1` (English). C starts with CSS
  versions 2 and 3 and with own CSS; S has own CSS and own backs. A uses *Latinitas Authored Vocabulary* (14 fields, one card
  type), P *Synthetic grammar-v1* (77 fields, 21 card types).
- The full suite of the candidate passed in <https://github.com/fmueller/latinitas-cards/actions/runs/52832456764>. It was
  not run again here, as the maintainer's loop asked.

### Clauses

The evidence is the logs, pictures and collections with the name of the step, in the archive described below.

| Clause | Steps | Expected | Observed | Result |
| --- | --- | --- | --- | --- |
| Task: trace every native clause | This table | A scenario, expected result, client, candidate and evidence for each | Below, with what was not run under Limits | Pass |
| Task, FR-1, FR-6: reference setup, native import, rename and new export, managed update, verbs and nominals | J1–J7 | Note types equal the printed setup; 13 notes with 90 cards, then 7 with 35; only `dīcere`, then only `īnsula` changes | As expected; 10 and 6 operations, all observed. Opening Browse in J5 also let Anki's editor rewrite hidden markup in `ab\|sūmere`; its text is the same | Pass |
| FR-1: nominal templates and cards are added, verb cards keep ID and number | J3, J4 | All 90 verb cards keep ID and card type | As expected | Pass |
| Task: fields, identities, schedules and history match before and after | Every check; J5–J7 with real reviews | Only what the step names changes | As expected in every step | Pass |
| Task, FR-6: old and custom CSS, explicit migration | C1–C4 for `css-v2`, `css-v3`, `css-custom` | `recognized_old` 2 and 3, `custom_or_unknown`; an update keeps the CSS byte for byte; after the change by hand `current` | As expected, on packages from File > Export | Pass |
| Task: compound pipes, deponent and semi-deponent labels | D1, D2 | Exact texts; pictures readable | 125 cards in each of 12 runs; pictures below | Pass |
| Task, FR-2: default, hidden, neutral and mixed morphology, German and English, light and dark, no leakage on fronts | D1, D2, W1, W2 | Fronts hold exactly the asked lines; the update to `neutral` and `hide` changes no front | As expected; 116 and 103 operations on answers, Profile and, in W1, Principal Parts | Pass |
| Task, FR-9: approved layout and update, Meaning choices, closed copies before and after | M1–M4, M7 | Fronts lose the Meaning, backs get the closed control, `gaudēre` without Meaning gets none; IDs, tags, schedules and history stay | As expected; 97, 42 and 9 operations | Pass |
| Task, FR-9: keyboard disclosure | D3 with `show-2` in light and `show-5` in dark, on video | Enter and Space open and close it; `3` grades without Escape, after Tab and after a click; two reviews | As expected | Pass |
| FR-9, T-311: review keys on the control | Own scripts, `show-2` and `show-5` | One press of `1` to `4` stores one review with that grade | 64 of 64: Tab or click, open or closed, verb and nominal, German and English | Pass, with the known limit below |
| T-311: other keys on the control | The same | One press works; a held Enter or Space toggles once; Tab moves the focus as before; the control takes no text | In both languages: undo, edit, bury and suspend for card and note, flag, mark, card info, due date, options, auto advance, statistics, browse, decks and keypad 3. Shift+Tab leaves the control; typed letters and a paste do not change it. German only: `u` for undo; one toggle for a key held 1.5 s; Tab comes back to the control after 8 presses, by way of Anki's buttons, whether or not a key had released the focus | Pass, with the known limit below |
| Task, FR-9: incompatible and stale refusal | M5, M6, M8 | Refused with the next step; nothing written | As expected; in M8 the changed front was typed in Anki | Pass |
| Task, FR-9: rollback | M6, M7, M9 | Old backs and a later update work; the backup equals the state before | As expected | Pass |
| Task, FR-10: import a delegated card, revoke, manual handoff | A1–A4, P1–P5 | One card with the origin `agent-delegated`; revocation withholds it and names one manual action; the handoff changes one field and the tag | As expected for the authored and the pipeline card. No text claims a human review | Pass |
| FR-10: eligibility gives no right to import or edit | A3, P3, P4 | The revocation says that nothing was applied; a file without the card changes nothing | As expected; Anki says "The file you selected is empty." | Pass |
| Task, FR-11: PPP cards on a reviewed note with own CSS and backs | S4, S5 | Exactly two new cards; other cards, the suspended one, history, CSS and backs stay | As expected; both show the learner's layout | Pass |
| Task, FR-11: refusal of stale and unapproved additions | S1–S3 | No card without approval; the stale approval is refused, no file | As expected | Pass |
| T-309: managed updates for IDs with HTML characters, on one verb note | M1, W1, W2, S2 and S4 with `--special-guid` | The note made from the source note with the GUID `kit&<>"` is updated like the others | As expected; in S4 it gets the two cards. In J6, M7 and C2 it was captured and planned, and stayed unchanged | Pass |
| FR-3, FR-5, T-315: decisions, streams and `.colpkg` through Anki | Own journey, below | The rejected card stays away; IDs, schedules and history stay | As expected in three rounds | Pass |
| Older checks | `check-managed-capture.py`, `check-managed-desktop.py` | The capture check passes; six cases `observed`, `tag-unmapped` `skipped; unresolved` | As expected | Pass |
| The kit can fail | Copies of a finished case with one change each | `FAIL` with the difference | A changed interval, a changed due date, a deleted card, a deleted review and a lifted suspension each gave `FAIL`; the unchanged copy gave `PASS` | Pass |
| Task: calibration withdrawal | None | | T-291 found calibration not evaluable and T-293 kept it disabled | Not applicable |
| T-298: the nine automatic cards | N1–N4 | | Belongs to T-298 | Not run |

### By hand and by script

Real pointer and key events, sent by `xdotool`, did the import in J2, the study and edits in J5, the front in M8, the
styling of `css-v2` in C4, the handoffs A4 and P5, the empty file in P4, every File > Export, and all studying. `drive`
and `layout` worked the dialogs in the other steps. Nobody typed on a physical keyboard.

### Pictures that were looked at

- D2: front and back of all nine named cards, in all six cases and both themes.
- D3: every state in both cases, among them the open control in light and dark, and frames of both videos.
- `dīcere`, `gaudēre` and `īnsula` in M4; `dīcere` and `pars` in C3 for all three cases; both new cards in S5; the studied
  cards in A2 and P2.

Text and borders were readable, long labels wrapped and nothing overlapped.

### Own journey

A collection with the 22 source notes was exported in Anki as a legacy `.colpkg`, inspected and confirmed as a new stream.
A review sheet accepted five claims and rejected the gender of `īnsula`.

1. The first import added 20 notes and 118 cards. `īnsula` got four cards and no gender card.
2. After 17 reviews and one suspension the collection was exported under a new name and the stream continued. No approval
   option was needed, and the CSVs equalled the first ones. Anki skipped all 20 notes, and no row changed.
3. That import wrote nothing, so a third round changed the meanings of `dūcere` and `īnsula` in the source notes. The
   import updated both, and Principal Parts of `ab|sūmere`, whose markup Anki's editor had rewritten. All 140 cards and
   17 reviews stayed the same, and `īnsula` still had no gender card.

`claims inspect` with source and profile showed exactly the 118 cards in Anki. `--check` exits 1 for such a package, with
one message for each of the 22 source notes. T-315 describes this; the exported CSVs pass.

### Attempts that failed first

All but the lost `@` and `!` came from the procedure; those are the known limit below. Each has its own log, and the
step was repeated with a new copy or a new kit.

- D3 `show-2`: a script clicked beside *Study Now*, so a third card was graded. Repeated in a second kit.
- `check-managed-desktop.py`: port 9223 belongs to Amp in this orb. Repeated in a new directory on port 9333.
- Shortcuts of T-311: `@` and `!` did nothing when Shift and the digit came without a gap. They worked with 60 ms between them.
- Other keys of T-311: the script gave up after four presses of Tab, so 6 of 16 keys came without the focus. Repeated with a
  click where one Tab did not reach the control.
- Grades of T-311: the pointer missed the control, then the daily limit showed verbs only. For the nominal half the verb
  cards of the copy were suspended before Anki opened it.
- The control of the own journey first passed, because the added card was still in SQLite's write-ahead file.

### Limits

- Synthetic decks cannot show how many cards a real collection yields.
- W1 and W2 update verbs only. The own journey loses no state, so it does not show T-313 and T-314; T-296 and the release
  QA cover them.
- Keys typed with Shift can be lost on the Meaning control if the digit follows at once, and the control then has no focus.
  The lost key stored no review. In the first attempt the script then pressed Enter, which graded `re|ferre` with 3.
  `docs/reference-note-type.md` describes both.
- Among T-311's checks not repeated here are dropped text, text from an input method, the backs of earlier development
  versions and the panel *Warum diese Antwort?*.
- One client on Linux was tested. AnkiMobile, AnkiDroid, sync, Windows, macOS and other Anki versions were not.
- Most starting schedules are written into the database by the kit. J5, D3, A2, P2 and the own journey have reviews made in Anki.

One independent reviewer compared this note with the evidence. It raised four blocking and two smaller points, and two
more on the corrections; the note was corrected, and the other keys of T-311 were run. The guide needed no correction.
The kit has no step for all review keys of T-311; the scripts for it are in the archive.

### Independent check

A second agent accepted this result on 2026-12-31 without a required fix. It judged the 28 kept steps again; 27 passed,
and the failed first attempt of D3 failed again. In Anki it repeated `css-custom`, P1 to P3 and P5, D3 with `show-2`,
S1 to S4 and M3 with kits of its own, and a third graded card made the kit print `FAIL`. It also updated nominal notes
whose IDs contain `&amp;`, `'`, `"`, `<` and `>`, and updated nominal notes to `neutral`; both worked. It corrected the
two rows on T-309 and on streams, and the limit on W1 and W2. In C4 the kit reports a false `FAIL` if the styling is
pasted without its last line break.

### Evidence

The kit directories, one log per attempt, pictures, videos and `INDEX.md` are in the folder `t216` and its archive
`t216.tar.gz`, in the backup folder of the orb that ran this task. They are not committed. A script compared the index
with every log and found no difference.
- 2026-12-31T01:48:22Z: verification pass
