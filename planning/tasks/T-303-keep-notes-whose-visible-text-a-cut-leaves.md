---
id: T-303-keep-notes-whose-visible-text-a-cut-leaves
title: Keep notes whose visible text a cut leaves intact
status: completed
priority: high
spec_ref: specs/v0.5.1.md#verb-parsing-and-skip-reports
dependencies:
    - T-302-refuse-dashes-beside-forms-and-cut-markup
updated_at: "2026-12-25T21:08:46Z"
---

# T-303-keep-notes-whose-visible-text-a-cut-leaves Keep notes whose visible text a cut leaves intact

## Description

T-302 refuses every note in which a separator matches partly inside a tag or a character
reference. That also takes all cards from notes that v0.5.0 read correctly. Refuse such a note
only if the cut changes its visible text:

| Text | Separator | v0.5.0 | T-302 | Wanted |
| --- | --- | --- | --- | --- |
| `<b>amāre </b>— amō — amāvī — amātum` | ` — ` | Correct | Refused | As v0.5.0 |
| `amāre — amō — amāvī<br>— amātum` | ` — ` | Correct | Refused | As v0.5.0 |
| `amāre / amō<div>/ amāvī / amātum</div>` | ` / ` | Correct | Refused | As v0.5.0 |
| `<i>amāre </i>- amō - amāvī - amātum` | ` - ` | Correct | Refused | As v0.5.0 |
| `amāre;<b>amō</b>; amāvī; amātum` | `; ` | `b>amō` | Refused | Refused |
| `amāre; amō; amāvī&nbsp; amātum` | `; ` | Correct by accident | Refused | Refused |

In the last row the `;` of `&nbsp;` stands in for a separator that the visible text does not have.

The task runs after T-302 and before T-209. It owns `principal_parts.py` during that time.

## Acceptance

- A note with a cut is refused with `separator_mismatch` exactly if its displayed parts and
  separators, put together again, do not spell its visible text. Spaces do not count. This covers
  one separator for all positions, position-specific separators and every setting.
- A note that is kept has the parts, evidence, claims, fingerprints and exported bytes of v0.5.0.
  Decisions and checkpoints recorded with v0.5.0 still count without a new decision.
- A kept note reads the same as the same note with each cut separator written whole outside the
  markup. Check this on generated entries and explain every difference.
- No kept note shows a piece of a tag or character reference that its visible text does not have.
- Notes that no separator cuts, and all other refusals of T-302, stay as they are. No note stops
  the deck.
- The guide, the changelog and the error message describe the final rule. They no longer say that
  the kept notes lose their cards, and their advice works for each refused example.

## Verification Notes

Compare v0.5.0, c0e83e9 and the final code through the public commands and on many generated
entries. Run the checks for the changed code and leave the full suite to CI, as the loop does.

## Implementation Notes

- The independent check of T-302 found these notes. The loop reproduced the first four rows
  through `generate`.
- On 2026-12-25 the loop asked in its
  [thread](https://ampcode.com/threads/T-01a2a44a-a72c-759d-9d58-ce95d886744a): "Should I narrow
  the rule so that correctly read notes keep their cards?" The maintainer, Felix Müller, answered
  "Yes". The question proposed to refuse a note only if the cut changes its visible text, and said
  that `amāvī&nbsp; amātum` stays refused. An agent recorded this decision; it did not make it.
- Before planning, the loop ran a simulation of the rule on 120,000 generated entries. It kept
  1,028 readings that a strict comparison calls correct and 395 that it calls wrong. Of the 395,
  285 match the visible text, 77 differ only by a note in parentheses, which the parser drops, and
  33 are junk such as doubled signs or a separator inside parentheses. The simulation is no proof
  for the final code.

### What was built

- `_cuts_markup` first asks whether the displayed parts and separators spell the visible text, apart
  from spaces. If they do, the note is read as in v0.5.0. Each part is read alone, as for a card, so
  text that `HTMLParser` drops or exposes at a cut shows up as a difference.
- The two checks from T-302 follow for all other notes. They keep notes that no separator cuts, even
  if their parts do not spell the text, for example after an open `<title>`.
- The error message, the guide and the changelog describe the final rule. They now also say to
  replace a cut reference with its character, because moving the separator does not help
  `am&#333;amāvī` with `;`.

### Evidence

The same deck through `generate`, with `dīcere` as a second, valid note:

| Text | Separator | v0.5.0 | Base c0e83e9 | Now |
| --- | --- | --- | --- | --- |
| `<b>amāre </b>— amō — amāvī — amātum` | ` — ` | Read | Skipped | Bytes of v0.5.0 |
| `amāre — amō — amāvī<br>— amātum` | ` — ` | Read | Skipped | Bytes of v0.5.0 |
| `amāre / amō<div>/ amāvī / amātum</div>` | ` / ` | Read | Skipped | Bytes of v0.5.0 |
| `<i>amāre </i>- amō - amāvī - amātum` | ` - ` | Read | Skipped | Bytes of v0.5.0 |
| `amāre;<b>amō</b>; amāvī; amātum` | `; ` | `b>amō` | Skipped | Skipped, bytes of the base |
| `amāre; amō; amāvī&nbsp; amātum` | `; ` | Read | Skipped | Skipped, bytes of the base |

- In the first four rows, all 32 claims have the fingerprints of v0.5.0. An acceptance and a
  rejection recorded with v0.5.0 count without a new decision, and nothing is stale.
- Three decks with 60 generated kept notes each, for ` — `, ` / ` and ` - `: v0.5.0 exported them and
  recorded 170 decisions. The new code went on from its checkpoint with the same fingerprints, bytes
  and checkpoint. With `, ` and `; `, a cut always takes in the next tag or a reference, so no
  generated note was kept.
- 60,000 generated entries under six settings gave 360,000 readings on Python 3.14.7, and 25,000 more
  entries gave 150,000 on 3.13.11. 2,119 and 1,203 readings are kept again. All have the parts and
  evidence of the base's own reading and, for settings that v0.5.0 has, of v0.5.0. No reading raised
  an error, and no note that the base read has changed.
- An oracle that knows where the generator put markup agrees with the rule. It differs only inside
  an open `<title>` or `<textarea>`, where markup is plain text and nothing is cut.

### Kept notes compared with separators written whole

All 3,322 kept readings above equal those of the same note with each cut separator written whole.
The reviewers' generators, about 1.1 million entries, found these differences. In each the kept note
is read as in v0.5.0:

- `… — fuī<br>poet.<br>— amātum` with `trailing_poet_hint` keeps its `poet.` hint. Written whole, the
  note has two line breaks and every version refuses it.
- Doubled signs such as `x</b>/ / z`: written whole, both signs match and the note has one part too
  many. Kept, the second sign shows on the card, as it does in the visible text.
- `amāre&lt;<br>— x; ab; c` with ` — `, `; ` and `; `: written whole, the `;` of `&lt;` and the hidden
  tag match `; `, which gives one part too many. The kept reading is right.

### Decisions beyond the task text

- **Known limit.** Two cuts in broken markup can cancel out. `amāre —<b <script>b—z —<z—<i>W — V4`
  gives `b` and `z—W` as in v0.5.0, although the visible text has `b—z` and `W`. The parts still spell
  the visible text, so output change 6 keeps the note. The reviewer built it by hand; no generated
  entry did this. Comparing each part at its own position would refuse it, but needs a change of
  the rule, which is the maintainer's decision.
- A cut note whose first or second role is empty, such as `<b></b>— amō — …`, again reports
  `required_role_omitted` as in v0.5.0, not `separator_mismatch`. It makes no cards either way.
- Two notes listed under "Left open" in T-302 change: `(x&#41;— amō` and a field with markup and
  U+FDD0 are read again as in v0.5.0 if their parts spell the text. The other rare refusals stay.

### Review and checks

The independent review rated the change `high` risk, because it decides which cards export and which
recorded decisions count. Four lanes (general, parser, data integrity, claims with tests and prose),
the coordinator and a separate outcome check found nothing that blocks it. Findings:

- Fixed: the introduction to the parsing settings in the guide still described the wider rule; the
  advice did not work for a cut reference and then allowed a space in place of `&#333;`; one docstring
  and one test name were out of date; no test failed without the check for the literal separator.
- Rejected: dropping that check. Without it, a few cut notes would be read although their parts do
  not spell the text.
- Kept as they are: the known limit and the differences above.

The simplifier shortened one test. `comment-hygiene` did not run because `uncomment` is not installed.

The maintainer replaced the full local pytest run with the tests this change can affect. The full
suite did not run and is left to CI on the pushed commit. On the final source, tests, guide and
changelog, with Python 3.14.7 unless noted; only this note and the Taskrail state changed later:

- `ruff check`, `ruff format --check` and `mypy` passed.
- 1568 tests passed in 50 files: the changed test files, the tests of `principal_parts.py` and its
  direct users, the golden replays, and the tests that scan the source tree, with
  `interaction_test.py` and `corpus_output_test.py`.
- `verb_parsing_test.py` and `skip_report_test.py` also passed with terminal colours on, and with
  `corpus_output_test.py` on Python 3.13.11.
- `acceptance_presentation_test.py` passed on the code before the last change to the wording of the
  error message, not after it.
- Not run: slow files that this change cannot affect, such as `grammar_pipeline_test.py`,
  `bounded_reference_test.py`, `known_lemmas_test.py`, `providers_test.py` and
  `release_candidate_test.py`.
- 11 test cases were added and 5 removed in `verb_parsing_test.py` and `skip_report_test.py`. Four of
  the removed cases now check that the note is kept. The new cases take about one second.
- 2026-12-25T21:08:46Z: verification pass
