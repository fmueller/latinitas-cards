# Native Anki acceptance kit for v0.5.1

**This kit prepares T-216 and the import in T-298. Nothing here is native acceptance.**
[`scripts/native-v051-kit.py`](../scripts/native-v051-kit.py) builds disposable collections from the
candidate you name, and compares each closed collection with the one before the step. The expected
results come from [the spec](../specs/v0.5.1.md) and [the contract](v0.5.1-contract-proposal.md); the
script holds them as handwritten tables and never derives them from the program's output.

Every input is synthetic. Do not use a personal profile or a private collection. The kit therefore
cannot show how many cards a real collection yields; record that limit.

The dry run found two problems. T-311 fixed the one that made D3 fail; the other changes what you see in J6 and J7.
Read [Known problems](#known-problems) before you start.

## Set up

You need a Linux desktop session and a checkout with this kit whose `src/` equals that of the candidate.
In an orb, `amp orb desktop ensure` starts the display `:0`.

| Part | Version of the dry run |
| --- | --- |
| Anki Desktop | 26.09.3 (`anki==26.9.3`, `aqt==26.9.3`) |
| Python | 3.14.7 |
| Qt | PyQt6 6.12.2, Qt 6.12.1, QtWebEngine 6.140.1 |
| System | Debian 13, glibc 2.41, x86-64, X11 through Xwayland |
| Browser control | `agent-browser`, only for `drive` |

Use Anki 26.09.3: the scripts read its collection format and operate its dialogs. `prepare` writes the versions
that you really used to `kit.json`.

```bash
git checkout loop/v0.5.1               # or another commit that contains this kit
git diff --stat CANDIDATE -- src       # CANDIDATE: the revision that T-296 accepted; must print nothing
sudo apt-get install -y libxkbcommon-x11-0 libxcb-cursor0 libxcb-util1 libxcb-image0 \
  libxcb-keysyms1 libxcb-render-util0 libxcb-xkb1
uv venv --python 3.14 "$HOME/kit-venv"
uv pip install --python "$HOME/kit-venv/bin/python" aqt==26.9.3 anki==26.9.3 pytest -e .

export PATH="$HOME/kit-venv/bin:$PATH" DISPLAY=:0
export QTWEBENGINE_DISABLE_SANDBOX=1   # only for this disposable setup, never for a real profile
export ANKI_SINGLE_INSTANCE_KEY=kit    # otherwise a second Anki only wakes up the first one
export KIT="$HOME/native-v051"         # must not exist yet
kit() { python scripts/native-v051-kit.py "$@"; }
kit prepare "$KIT" --candidate CANDIDATE --special-guid
```

With `--special-guid` the note `dūcere` has the GUID `kit&<>"`. Anki's own GUIDs can contain `&`, `<` and `>`. The
export escapes these characters, and every managed update of the verbs includes this note. A candidate without the
fix of T-309 refuses these updates; only for such a candidate, leave the option out.

`pytest` is needed because one fixture comes from the candidate's own tests. `prepare` takes about two
minutes. It stops if `src/` differs from the candidate, if this Python uses another copy of the package, or
if a command changes a source package. After any change to the package, start again with a new directory.

Then run the older checks once. They cover the import settings, tag-only changes and a wrong mapping that
this kit does not repeat:

```bash
python scripts/check-managed-capture.py --output-dir "$HOME/native-capture"
python scripts/check-managed-desktop.py --output-dir "$HOME/native-desktop" --prepare
```

The first one needs `uv` and fetches its own `anki==26.9.3`. The second one also runs
`check-managed-anki.py`. Continue with its seven dialog cases as
[its guide](managed-csv-desktop-verification.md#reproduction-and-evidence-binding) says. Expected:
`observed` for six cases and `skipped; unresolved` for `tag-unmapped`.

## How each step works

A case is a directory with its own Anki base and the single profile `Kit`. Every step runs once and in
the order given; for a second attempt, prepare a new kit.

| Action | How |
| --- | --- |
| **Open** a case | `anki -b "$KIT/CASE/base" -p Kit -l en_US` |
| **Close** Anki | Close every other Anki window, then File > Exit. A check refuses a collection that is still open. |
| **Import** a file | Open the case, choose File > Import and select the file. Set *Existing notes* to **Update** and *Match scope* to **Note Type**. Each field must be mapped to the column of the same name, `Personal Notes` to `(Nothing)` and Tags to `Tags`. Press Import, then close Anki. |
| **Update** `CASE STEP` | `kit plan "$KIT" CASE STEP`, import the file `$KIT/CASE/STEP-plan/updates.csv`, `kit after "$KIT" CASE STEP` |
| **Layout** `CASE STEP` | Change the note type as described, close Anki, `kit after "$KIT" CASE STEP` |
| **Check** `CASE STEP` | `kit after "$KIT" CASE STEP` |
| **Look** at cards of `CASE` | With Anki closed: `rm -rf "$HOME/look" && cp -r "$KIT/CASE/base" "$HOME/look"`, then `anki -b "$HOME/look" -p Kit -l en_US`. In Browse select a card and press Preview (Ctrl+Shift+P); the right arrow key turns the card. Close Anki. Use the copy, because Browse opens the note in the editor, which rewrites its markup (see [Known problems](#known-problems)), and because most cards are not due for years |

Two commands can work the dialogs for you:

- `kit drive "$KIT" CASE FILE` operates the import dialog. Start Anki with the file, so that the dialog is
  open: `QTWEBENGINE_REMOTE_DEBUGGING=9333 anki -b "$KIT/CASE/base" -p Kit -l en_US FILE`. It compares every
  setting and mapping first, keeps a picture, and imports nothing if one differs.
- `kit layout "$KIT" CASE STEP` starts Anki and enters the printed texts in Manage Note Types, Fields and
  Cards. It presses the buttons of these dialogs, but uses no real pointer.

**Desktop or backend.** Every import, note type change, review and edit under test happens in Anki Desktop.
Only `prepare` and `nine-start` use Anki's Python API: they create the starting collections, and give them
unequal schedules, reviews, suspended cards, Personal Notes and a tag. `render` opens cards in the real
reviewer, but picks them itself instead of studying the queue. The `check-managed-anki.py` and
`check-managed-capture.py` checks use only the API.

**What a check compares.** `after` prints `PASS` or `FAIL` with each difference. It compares every column of
every note, card and review, all note types, decks and deck options. Only what the step names may
change, together with the change time of the notes concerned. New cards must be new and in the deck that the
file names. After a first import it also compares every front, answer, form list and Meaning with handwritten
tables, so an error that is both in the file and in Anki is found. After studying, only the reviewed
cards may have a new schedule, and the older reviews must be unchanged. After a managed update it also runs
`managed capture` and `managed observe`, and expects every approved operation to be confirmed. If one of these
commands refuses, `after` prints `FAIL` with its message, below the differences that it found itself.

**Evidence to keep.** Keep the whole `$KIT` directory: `kit.json`, the collection copies `*.anki2`, each
`*-report.json` with hashes, `commands.jsonl` with every command and its output, and the pictures. Record a
step that failed or could not run as such. Do not repair a collection to get a pass.

## Which step covers which point

| Point of T-216 or T-298 | Steps |
| --- | --- |
| Reference setup, native import, rename and re-export, managed update with verbs and nominals | J1–J7 |
| Nominal templates are added without renumbering verb cards | J3, J4 |
| IDs, fields, schedules and history match before and after | every `after`; J6 and J7 with real reviews |
| Old and custom CSS, explicit migration | C1–C4 |
| Compound pipes, deponent and semi-deponent labels | D1, D2 |
| Default, hidden, neutral and mixed morphology; German and English; light and dark; no front leakage | D1, D2; W1 and W2 as updates |
| FR-9: approved update and layout, Meaning choices, closed copies before and after | M1–M4, M7 |
| FR-9: keyboard disclosure | D3 |
| FR-9: incompatible and stale refusal | M5, M6, M8 |
| FR-9: rollback | M6 by the old backs, with an update after it in M7; M9 by the backup |
| FR-10: import, revoke, manual handoff; no invented human origin; no import or edit authority | A1–A4, P1–P5 |
| FR-11: PPP cards on a reviewed note with own CSS and backs; refusal of stale and unapproved additions | S1–S5 |
| Calibration withdrawal | not applicable, see [Limits](#limits) |
| T-298: native import of the nine automatic cards | N1–N4 |

## J: from setup to a managed update

The source has 22 entries: 13 verbs, 7 nominal entries and two that must give no cards, `rosa` without a
word class and `amīca` with two. `collection-B.colpkg` is a renamed later export with two
changed meanings.

| Step | Do | Expected |
| --- | --- | --- |
| J1 | **Layout** `journey verb-type`. Tools > Manage Note Types > Add > *Add: Basic*, name `Latinitas Principal Parts`. Enter fields, card types and styling from `$KIT/setup/verb-inline.md` | The note type equals the printed setup character by character |
| J2 | **Import** `exports/verbs-only.csv` into `journey`, **check** `import-verbs` | 13 new notes and 90 new cards, no nominal note; every column is on its note; Personal Notes are empty; the deck `Latein::Kit` exists. Fronts, answers, Principal Parts and Meaning have exactly the expected texts |
| J3 | **Layout** `journey nominal-type` with the name `Latinitas Nominal Forms` and `$KIT/setup/nominal-inline.md` | As J1; the verb note type, notes and cards are unchanged |
| J4 | **Import** `exports/A.nominal.csv`, **check** `import-nominal` | 7 new notes and 35 new cards with exactly the expected texts, Dictionary Form included; all 90 verb cards keep ID and card type |
| J5 | Open. Study the deck and grade exactly three cards. Suspend the next one without grading it (`@`). Edit the note `dīcere` in Browse: write a text into Personal Notes and add the tag `privat`. Close Browse, then Anki. **Check** `journey studied` | Three new reviews. Only the three graded cards have a new schedule, one other card is suspended, and only `dīcere` has the text and the tag |
| J6 | **Update** `journey renamed-verbs` | 9 operations, or 10 if the editor in J5 rewrote the markup of Principal Parts (see [Known problems](#known-problems)). Only `dīcere` changes: Meaning becomes `sagen, sprechen`, also on its eight fronts. Principal Parts keep their content. Personal text, tags, schedules and reviews stay |
| J7 | **Update** `journey renamed-nominal` | 6 operations, or 7 with Dictionary Form if the editor opened `īnsula` in J5. Only `īnsula` changes: Meaning becomes `die Insel`, also on its five fronts |

## M: Meaning on front and back

The collection holds all 20 notes and 125 cards with unequal schedules.

| Step | Do | Expected |
| --- | --- | --- |
| M1 | **Update** `meaning front-verbs` | Every verb front loses its meaning. `gaudēre` has none, and keeps its fronts. The field Meaning stays |
| M2 | **Update** `meaning front-nominal` | The same for the seven nominal notes |
| M3 | **Layout** `meaning backs-verbs`: under Cards, replace the ten backs with those of `$KIT/setup/verb-disclosure.md` | Only the ten backs differ. No card is added, moved or rescheduled |
| M4 | **Layout** `meaning backs-nominal` with `$KIT/setup/nominal-disclosure.md`. **Look** at `dīcere` and `gaudēre` | Only the 19 backs differ. `dīcere` has a closed control *Bedeutung* on the back, `gaudēre` has none |
| M5 | `kit plan "$KIT" meaning old-plan` | 9 operations are approved for the disclosure backs, nothing is written for import |
| M6 | **Layout** `meaning backs-return` with the backs of `$KIT/setup/verb-inline.md`, then `kit refuse "$KIT" meaning old-plan` | Only the backs return. The plan from M5 is refused at planning and at emission. The message names both sets of backs and the next step |
| M7 | **Update** `meaning front-return` | 9 operations. Updates work again with the old backs and the journal from M1: the eight fronts of `dīcere` show `sagen` again and its Profile changes, nothing else |
| M8 | Open Cards of `Latinitas Principal Parts`, add `<p>Eigener Zusatz</p>` to the front of the first card type, save, close (or `kit layout "$KIT" meaning front-changed`). `kit refuse "$KIT" meaning front-changed` | `managed capture` refuses the incompatible note type and says what to do. Nothing is written |
| M9 | With Anki closed: `cp "$KIT/meaning/start.anki2" "$KIT/meaning/base/Kit/collection.anki2"`. Open, close, **check** `meaning restored` | The collection equals the backup taken before M1 in every compared row |

## W: withheld analysis

| Step | Do | Expected |
| --- | --- | --- |
| W1 | **Update** `withheld neutral` | Each verb answer loses its placeholders and has one line *Analyse zurückgehalten; einzelne Belege prüfen.* The unreviewed `ductum` leaves Principal Parts. Fronts, Meaning and cards stay |
| W2 | **Update** `withheld hide` | The same answers without that line; Principal Parts stay as after W1 |

## C: old and custom CSS

Run C1 to C4 for `css-v2`, `css-v3` and `css-custom`. The inspected file comes from Anki: open the case, choose
File > Export, *Anki Collection Package*, without media.

| Step | Do | Expected |
| --- | --- | --- |
| C1 | Export to `$KIT/CASE/before.colpkg`, close, `latinitas-cards inspect --input "$KIT/CASE/before.colpkg" > "$KIT/CASE/before.txt"`. Keep both files | For both note types: `recognized_old`, version 2 or 3, current is 4; for `css-custom`: `custom_or_unknown` |
| C2 | **Update** `CASE import` | 9 operations; only `dīcere` changes, as in J6. The CSS in Anki stays byte for byte |
| C3 | **Look** at the answers of `dīcere` and `pars` | Text is readable, no markup is visible |
| C4 | **Layout** `CASE styled`: paste the styling of `$KIT/setup/verb-inline.md` into both note types. Export to `after.colpkg` and inspect it as in C1, into `after.txt`. Keep both files | Only the CSS differs; the last line break of the styling may be missing. `inspect` says `current` for both |

For `css-custom`, C4 is a deliberate replacement of the learner's styling. No command does it.

## S: added PPP cards

`dūcere` was imported without an accepted PPP. Its six cards have reviews and one is suspended. The note type
has its own CSS and an extra line on every back.

| Step | Do | Expected |
| --- | --- | --- |
| S1 | `kit plan "$KIT" slots stale` | The two additions are approved, nothing is written for import |
| S2 | **Update** `slots content` | 10 operations. The text of `dūcere` changes. The two additions were not approved: no new card, both PPP slots stay empty |
| S3 | `kit refuse "$KIT" slots stale` | The approval from S1 is refused as stale before emission; no file, journal unchanged |
| S4 | **Update** `slots added` | Exactly two new cards on `dūcere`, *Completion PPP* (`ductum` as answer) and *Recognition PPP*, new and without reviews. Everything else stays, also the suspended card, CSS and backs |
| S5 | **Look** at both new cards of `dūcere`. Copy `$KIT/slots/start.anki2` over `$KIT/slots/base/Kit/collection.anki2`, open, close, **check** `slots restored` | Both cards show the learner's own layout. After the restore the collection equals the start |

## D: display and keyboard

| Case | Language | Withheld analysis | Meaning on the front | Meaning on the back |
| --- | --- | --- | --- | --- |
| `show-1` | German | `placeholders` (default) | shown | inline |
| `show-2` | German | `neutral` | hidden | disclosure |
| `show-3` | German | `hide` | shown | disclosure |
| `show-4` | English | `placeholders` (default) | hidden | inline |
| `show-5` | English | `neutral` | shown | disclosure |
| `show-6` | English | `hide` | hidden | disclosure |

D1. For each case run `kit render "$KIT" CASE` and `kit render "$KIT" CASE --dark`. Unlike the other steps you may
repeat it; the pictures then go to `light-2` and so on. Expected: `PASS` with 125
cards. The command checks on every card:

- the front has exactly the expected lines in the order of the source: the asked role and the other forms, or the form and its lemma, then the
  meaning if it is shown. It has no other markup, so neither the answer nor a hidden meaning can be in it;
- the answer starts with the right form or role. Its analysis and its comparison have exactly the expected texts,
  pipes included. Their order is not checked, because the contract gives none;
- below the comparison stand exactly the lemma, the Principal Parts or the Dictionary Form, and the meaning or
  the closed control;
- with `neutral` and `hide` the blocked forms `ductum` and `ācris` are on no back;
- deponent and semi-deponent roles, the accepted analysis of `laudāre`, the placeholders or
  the neutral line are as the contract says;
- the control is closed at first, and a card without a meaning has none.

D2. Look at the pictures in `$KIT/CASE/light` and `dark`, at least at front and back of `absūmere-Principal-0`,
`absūmere-Principal-5`, `loquī-Principal-0`, `audēre-Principal-2`, `dūcere-Principal-0`, `laudāre-Principal-1`
(accepted beside withheld analysis), `gaudēre-Principal-0`, `castra-Nominal-3` and `ācer-Nominal-5`. Expected:
text and borders are readable in both themes, long labels wrap, nothing overlaps. Keep the pictures you looked at.

D3. Use `show-2` and `show-5` after D1. Open, select the deck, study.

1. First card: show the answer. Press Tab until the control *Bedeutung* or *Meaning* is outlined.
   Press Enter, Enter, Space, Space. Expected: it opens, closes, opens, closes, and the card stays.
2. Press `3`. Expected: the card is graded and the next front appears. If nothing happens, record a failure, press
   Escape and then `3`, and continue.
3. Second card: show the answer and click the control. Expected: it opens. Take a picture now, because the pictures of
   D1 show the control closed only: `show-2` in the light theme, `show-5` in the dark theme (Tools > Preferences >
   Appearance, before you study). Expected: the meaning is readable and nothing overlaps. Then press `3`. Expected:
   the card is graded. If not, record a failure and use Escape and `3` again.
4. Close. **Check** `CASE studied`. Expected: exactly two new reviews.

Record a short video of this step.

## A and P: delegated review

The decisions come from synthetic agents under a synthetic mandate. They prove no Latin.
Use `authored` for A and `pipeline` for P.

| Step | Do | Expected |
| --- | --- | --- |
| A1, P1 | **Import** `authored/csv/vocab.csv` or `pipeline/cards.csv`, **check** `CASE import` | One note and one new card. Its only origin tag is `latinitas::acceptance::agent-delegated`; front and back have exactly the expected texts, and no field or card type claims a human review |
| A2, P2 | Open, grade the card once, close, **check** `CASE studied` | One review, and only this card's schedule changes |
| A3, P3 | `kit revoke "$KIT" CASE` | The card is withheld with `mandate_revoked`, is not exported again. No preview shows it as human or automatic; `pipeline` may still name the stored origin `agent-delegated`. One manual action names the card and says that nothing was applied |
| P4 | Open `pipeline` and import `pipeline/after.csv`, which has no rows. Close, **check** `pipeline omitted` | Anki says that the file is empty. The installed card is unchanged: leaving out a card does not withdraw it. The authored export writes no file |
| A4, P5 | Open Browse and select the note. In `authored` replace the text of *Meaning*, in `pipeline` the text of *Grammar17Answer*, with `Zurückgezogen: bitte neu prüfen`. Remove the tag `latinitas::acceptance::agent-delegated`. Close, **check** `CASE handoff` | Only this field and the tag change. The review and the schedule stay, and nothing claims the old acceptance |

## N: the nine automatic cards of T-298

T-298 runs this after the maintainer has authorized the exact digests; this kit changes neither the
registry nor a policy. While T-216 runs, these cards are withheld. Prepare a new kit with the commit of
T-298 as the candidate, because `acceptance_registry.py` belongs to `src/`. `FILES` are the CSV files of the
fresh ordinary run, one or several; do not copy private inputs into the repository.

| Step | Do | Expected |
| --- | --- | --- |
| N1 | `kit nine-start "$KIT" FILES` | An empty collection. Its note type has the printed `acceptance-1` fields, card types and CSS, and the name and deck that the files give |
| N2 | **Import** each file into `nine` | Anki adds each note once and updates none |
| N3 | `kit nine "$KIT" FILES` | Nine notes with one new card each: `īnsulās`, `dominās`, `amīcās`, `viās`, `silvās`, `puellās` as noun forms, `amās`, `laudant` as verb forms and `bonam` as an adjective form. Each front asks for the cue and features in the table below, and each answer is only the form. No front contains its answer. Each answer says *Automatisch geprüft*, no front does. `latinitas::acceptance::automatic` is the only tag for the origin in any letter case, Acceptance Data names one automatic card, and nothing claims a human review. The note type is the same as in N1. `magnīs` (E10) is absent |
| N4 | **Look** at front and back of all nine cards in the light and the dark theme (Tools > Preferences > Appearance) | No answer and no acceptance panel on a front: read each front before you turn the card. On the back the panel is closed; a click on *Warum diese Antwort?* opens it. Compare cue, features and answer of every card with the table below, not with the CSV, and record that you did |

| Cue after *Bilde die lateinische Form:* | Features on the front | Answer |
| --- | --- | --- |
| `īnsula`, `domina`, `amīca`, `via`, `silva`, `puella` | Kasus: Akkusativ; Numerus: Plural; Genus: Femininum | `īnsulās`, `dominās`, `amīcās`, `viās`, `silvās`, `puellās` |
| `amāre` | Numerus: Singular; Person: 2. Person; Tempus: Präsens; Modus: Indikativ; Genus verbi: Aktiv | `amās` |
| `laudāre` | Numerus: Plural; Person: 3. Person; Tempus: Präsens; Modus: Indikativ; Genus verbi: Aktiv | `laudant` |
| `bonus` | Kasus: Akkusativ; Numerus: Singular; Genus: Femininum | `bonam` |

To try the commands without the real files, use `$KIT/nine/stand-in.csv`. Its nine rows have these texts, but the ID
and the text under *Warum diese Antwort?* say `STAND-IN`; they are no evidence for T-298.
This uses up the case: delete `$KIT/nine/base` and `$KIT/nine/start.anki2` before you repeat N1 with the real files.

## Known problems

The dry run found the problem with the note editor at `0837411`; if the candidate contains a fix, expect the steps to
pass without the exception named here. The one with *Warum diese Antwort?* is a limit that the maintainer accepted.

| Problem | Effect on this kit |
| --- | --- |
| Anki's note editor rewrites hidden markup in Principal Parts and Dictionary Form as soon as it opens the note: `&quot;` becomes `"`, `hidden` becomes `hidden=""`. The text stays the same | In J6 and J7 the update writes the field back, as one more operation. If a learner opens the note after its first managed update, the next plan reports this field as `unresolved conflict`. So open Browse only in J5, A4 and P5, and otherwise in a copy. **A learner gets out of it with `managed reconcile`**: close Anki, copy and capture the collection, run `managed reconcile` with a review that states the owner of every tag, and plan again ([steps](managed-capture-and-adoption.md#after-studying-or-editing)). It accepts the current notes as they are and gives up pending updates, so read [its warning](managed-capture-and-adoption.md#refreshing-german-status-text-on-imported-notes) first. No step of this kit needs it |
| While *Warum diese Antwort?* on an automatically accepted card has the focus, also after a click, Anki ignores `1` to `4`. Press Escape first. The panel keeps this, because the accepted cards are bound to its text. The control *Bedeutung* or *Meaning* had the same problem until T-311 | In N4 it matters only if you also grade a card. D3 must pass without Escape |

## Dry run of 2026-12-29

The dry run shows that the kit works. It is not native acceptance and gives T-216 no result. It used the versions
under [Set up](#set-up) and the candidate `0837411`, in an orb. A helper script pressed the keys and clicked in Anki.

| Part | Result |
| --- | --- |
| `prepare`, J1–J7, M1–M9, W1, W2, C2, C4, S1–S5, A1–A4, P1–P5 | Every check printed `PASS`. J6 had 10 operations, because the editor had rewritten the field in J5 |
| Look for M4, C3, S5 and N4 | One or two cards each, light theme; they looked as expected. In S5 both new cards had the learner's extra line |
| The same steps and N1–N3 again with the fix of T-309 (`3a6b0e5`) and `--special-guid` | Every check printed `PASS`, all through the dialogs of Anki Desktop. `dūcere` with the GUID `kit&<>"` was updated and got its two cards |
| D1, all six cases in both themes | `PASS`, 125 cards each |
| D2 | Eight cards of `show-1` in light and `show-5` in dark looked right. Nobody looked at the other pictures |
| D3 | Enter and Space worked. **`3` was ignored while the control had the focus**, after Tab and after a click, in `show-2`, `show-3` and `show-5`. Escape and then `3` graded the card. Finished that way, the check passed in all three. The open control was readable in `show-2` light and `show-5` dark, one card each |
| D3 again with the fix of T-311, `show-2` and `show-5` | `PASS` without Escape, after Tab and after a click. `1` to `4` also graded once from the open and the closed control, on verb and nominal cards. Undo, edit, bury, suspend and the other shortcuts tried worked with one press, but 2 of 95 presses of `@`, one after the other, did nothing and stored no review. A later check reproduced this when `2` follows Shift before the page has handled Shift: Anki then does not match the key to its shortcut. A second press works |
| N1–N3 | `PASS`, with the stand-in file only |
| C1 and the inspection in C4 | The expected states for all three cases, on packages that Anki's Python API exported, not File > Export |
| `check-managed-desktop.py`, `check-managed-capture.py` | Six cases `observed`, `tag-unmapped` `skipped; unresolved`; the capture check passed |

The run used a state of the script whose checks were slightly less strict. The committed checks judged all its
collections and all 1,500 shown cards again, with the same result.

Wrong results were tried too: wrong Latin, Meaning or Dictionary Form, an answer on the front and a claim of human
review went through the import dialog; other changes were made in the collection. The check of the step printed `FAIL`
for each. They cover J2, J4, A1, P1, N3, D1 for `show-4`, and C2 with changed styling, front, back or an extra note.

Not done or not possible:

- typing the note type texts by hand and importing by hand: `layout` and `drive` did both;
- the real nine cards, which do not exist before T-298;
- N4 in the dark theme.

## Limits

- Calibration withdrawal is left out. T-291 recorded calibration as not evaluable and T-293 kept it disabled, so
  no card can be accepted through it. Record that clause of T-216 as not applicable.
- One client on Linux is covered. AnkiMobile, AnkiDroid, sync, other Anki versions and large collections are not.
- The starting schedules of `meaning`, `withheld`, `css-*` and `slots` are written into the database. Only `journey`,
  `authored`, `pipeline` and D3 contain reviews made in Anki.
- `render` and `after` check texts, markup and rows. Colours, spacing and readability need your eyes.
- W updates verbs only; D1 shows nominal cards in all three modes.
