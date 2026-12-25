---
id: T-302-refuse-dashes-beside-forms-and-cut-markup
title: Refuse dashes beside forms and cut markup
status: completed
priority: high
spec_ref: specs/v0.5.1.md#verb-parsing-and-skip-reports
dependencies:
    - T-292-report-exhaustive-note-level-skips
updated_at: "2026-12-25T17:42:39Z"
---

# T-302-refuse-dashes-beside-forms-and-cut-markup Refuse dashes beside forms and cut markup

## Description

Three odd inputs in the principal-parts field put wrong text on cards or stop the whole deck.
v0.5.0 and bcb243b behave the same:

| Input | Today | Wanted |
| --- | --- | --- |
| `esse, sum, - / fuī, -` | `- / fuī` is prompt and answer without a review | With `usage_notes` on, the note is refused |
| `amāre;<b>amō</b>; amāvī; amātum` with the separator `; ` | `b>amō` is the answer | The note is refused in every profile |
| `dare, dō, dedī (selten<br>Perf.)<div>poet.</div>, datum` with `trailing_poet_hint` on | `generate` exits 2 with `Unbalanced parenthetical note` and writes nothing | Only this note is skipped |

The task runs after T-292, whose report must show the refused text, and before T-209. It owns
`principal_parts.py`, `usage_notes.py` and `source_extraction.py` during that time.

Two small points from the check of T-292 belong to it as well:

- `generate --output` can overwrite recorded decisions if `--input` is a symbolic link. With
  `link.csv -> real/s.csv` and `--output real/s.csv.claims.json` it exits 0 and replaces the
  decision file, its lock or the identity file. v0.5.0 does the same.
- The help of `preview` says "without writing output", but `--report-csv` writes a file.

## Acceptance

- With `usage_notes` on, a part whose ` / ` forms include one that is only `-` is refused with
  `ambiguous_annotation`, and the part is named. This holds for every role, either order and
  `-` written with NBSP or markup. A part that is only `-` is still an absent form.
- With `usage_notes` off, such parts are read, offered and exported as before.
- A note is refused if a separator match lies partly inside a tag or a character reference.
  This covers one separator for all positions, position-specific separators and every setting.
  Markup that the separator does not cut stays valid, such as `amāre; <b>amō</b>; …` and
  `<b>amāre; amō</b>; …`.
- The poet example skips only its own note, and the skip names its text. A note with a valid
  `poet.` hint is read as before.
- No single note can stop `setup`, `preview`, `generate` or `claims list` through its
  parentheses. Look for other inputs that still raise this error.
- An earlier rejection on a refused note does not get lost or block recording, as T-208 built
  it. If cards of a refused note were already exported, the existing checkpoint review
  withholds the whole note.
- `generate --output` refuses the state files beside the resolved source as well as those
  beside the path as given: identity file, checkpoint, decision file and its lock. It exits 2
  and leaves them unchanged. Use one shared rule with `preview --report-csv`. Every other
  target works as before.
- The help of `preview` says "without exporting cards" instead of "without writing output".
- All other entries keep their parsing, evidence, fingerprints and exported bytes. Of the
  goldens, only the help text of `preview` and its hash in `CAPTURE` change.

## Verification Notes

Compare v0.5.0, the base and the final code through the public commands, and compare many
generated entries to show that only the three cases change. Update
`docs/principal-part-parsing.md` and the changelog, which must say that these notes make no
cards until their text is corrected. Run the mandatory ruff → mypy → pytest chain.

## Implementation Notes

- The independent checks of T-208 found the first case, and its review found the other two. The
  loop reproduced all three through `generate`.
- On 2026-12-25 the maintainer, Felix Müller, answered in the
  [loop thread](https://ampcode.com/threads/T-01a2a44a-a72c-759d-9d58-ce95d886744a): "Add the
  task for all three as recommended, after T-292". The question said that affected notes make
  no cards until they are corrected, and that notes already exported stop exporting. An agent
  recorded this decision; it did not make it.
- On the same day the maintainer answered "Yes to all three as recommended" in that thread. This
  covers the two points from T-292 above. The third answer keeps T-292's behaviour that a note
  refused as a whole lists no codes about single roles.
- The first case goes beyond section 6 of the contract approved in T-207, which speaks only of
  a part that is only `-`. The rest of section 6 applies, and the contract file stays unchanged.

### What was built

- With `usage_notes` on, a part whose ` / ` forms include one that is only `-` is refused as
  `ambiguous_annotation`, and the part is named. This comes before a refused pipe, an omitted
  leading role and `unmarked_omission` of a three-part entry, but after an unknown parenthesis.
- Without usage notes, a note is refused as `separator_mismatch` if a separator match lies partly
  inside hidden markup or a character reference. The check compares the match with the literal
  separator and then the displayed text around it. It uses no parser offsets: `HTMLParser` restarts
  them on closing, and an attempt to correct them stopped the whole deck for an open `<title>`.
  Usage notes split the displayed text, so they never cut markup.
- A break inside parentheses is no boundary for a `poet.` line, so `extract_segments` refuses the
  part instead of raising the error. The handlers from T-292 in `claim_review.py`,
  `review_adapters.py` and `skip_report.py` are gone. `_newly_skipped` in `parsing_setup.py` needed
  no change.
- `PrincipalPartParseFailure.refused_reading` keeps what the parser read before the first two
  refusals. Only the matching of recorded decisions uses it, so every fingerprint stays the same and
  a rejection on a refused note is neither lost nor stale.
- `protected_files` in `preview_export.py` replaces `source_and_state_files`. It is the one rule for
  `generate --output` and `preview --report-csv`, and it includes an overridden manifest and
  checkpoint and the default names.

### Decisions beyond the task text

- The code for cut markup is the existing `separator_mismatch`. An entry with a wrong number of
  parts keeps its earlier code.
- `CAPTURE` is unchanged. It has no entry for the help of `preview`, because it covers only
  `legacy-vulgate`, `claims-v1` and `v0-4-0`. The acceptance line about its hash cannot apply.
- An acceptance on a refused note becomes stale and blocks new decisions, as T-208 built it. The
  guide and the changelog say so.
- `generate --output` also refuses the default-named files that a run does not use, for example
  `deck.apkg.latinitas.json`, as `--report-csv` already did.

### Evidence

The same deck through `generate`, with `dīcere` as a second, valid note:

| Input | v0.5.0 | Base 307b7c0 | Now |
| --- | --- | --- | --- |
| `esse, sum, - / fuī, -`, usage notes on | No such setting; without it, a card with the answer `- / fuī` | Card with the answer `- / fuī` | Exit 0, note skipped, `Refused text: - / fuī` |
| `amāre;<b>amō</b>; amāvī; amātum`, `; ` | Card with the answer `b>amō` | The same | Exit 0, note skipped as `separator_mismatch` |
| The poet example, `trailing_poet_hint` on | Exit 2, nothing written | The same | Exit 0, note skipped as `unconfirmed_source_evidence` |

- 40,000 generated entries with 24 combinations of the five settings gave 960,000 readings on the
  base and on the final code. 56,058 differ, and all belong to the three cases: 30,888 entries with a
  dash and 9,592 with cut markup were read before; 6,168 raised the error; 9,410 were already refused
  and now name one of the new reasons. No reading raises an error now.
- In 150 random decks with 4,268 recorded rejections, read under 10 profiles each, 53,435 claims kept
  their fingerprints and state, and 3,613 notes kept their fields. No rejection became stale that was
  not stale on the base.
- 1,000 random decks full of parentheses did not stop `preview`, the report, the claims or the checks
  of `setup`. The reviewers found no other input either.

### Left open

- Realistic notes that v0.5.0 read correctly lose all their cards, because a tag stands
  where the separator has a space: `<b>amāre </b>— amō — …` and `… — amāvī<br>— amātum` with ` — `,
  `amāre / amō<div>/ amāvī / …</div>` with ` / `, and `<i>amāre </i>- amō - …` with ` - `. This follows the present wording of output change 6. A
  narrower rule would change the spec, so the maintainer decides on it.
- Some notes that v0.5.0 happened to read correctly are refused, because the match lies partly inside
  a reference: `amāvī&nbsp; amātum` with `; `, or `(x&#41;— amō` with ` — `.
- Three rare inputs are refused although no separator cuts markup: a separator that contains a
  reference inside `<noembed>`, `<xmp>` or a similar element; `<b>amāre</b> —(amō)— …`, where v0.5.0
  took `amō` out of its parentheses; and a field with markup and the noncharacter U+FDD0.
- The report can label a note `residual` instead of `newly_skipped` if its reading without the new
  settings is one of those now refused.
- With `pipe_alternatives`, `fuī|-` is still read. The role stays unresolved and makes no cards.
- State files beside a link that `--input` does not lead through are not protected.

### Review and checks

The independent review rated the change `high` risk, because it decides which recorded rejections
count, guards state files and changes the output of unchanged profiles. Four lanes (general, parser,
data integrity, claims with tests and prose) and one verifier in three rounds worked on it; the
coordinator challenged their findings. Fixed findings:

- A rejection of the segmentation, explanation or translation of `ab|futūrum` became stale after
  usage notes and compound pipes were turned on, because two claims shared one key.
- A refused pipe hid the dash beside a form.
- The first versions of the cut check refused `&nbspsum;` and `&nbspsum.`, missed a cut before an
  open `&amp;cetera` at the end, and one version stopped the deck for an open `<title>`. The present
  check replaced them.
- Two sentences in the guide were wrong, others were imprecise, and some assertions were too loose.

The verifier found nothing that blocks the change. It accepted the points under "Left open". The
simplifier ran on the change and on each round of fixes. `comment-hygiene` did not run because
`uncomment` is not installed.

Checks on the final source, tests and docs, on Python 3.14. The maintainer replaced the full local
pytest run with the tests this change can affect. The full suite did not run locally and is left to
CI on the pushed commit:

- `ruff check`, `ruff format --check` and `mypy` passed.
- 2156 tests passed and 7 were skipped in 68 files: the changed test files, the tests of the edited
  modules and of their direct users, the golden replays and the tests that scan the source tree. Only
  this note and the Taskrail state changed after that run.
- `verb_parsing_test.py`, `skip_report_test.py` and `legacy_goldens_test.py` also passed with
  terminal colours on.
- Not run: slow pipeline, provider, hosted-model, phrase-evidence, corpus and CLTK files, such as
  `grammar_pipeline_test.py`, `providers_test.py` and `phrase_evidence_test.py`.
- 22 test cases were added in `verb_parsing_test.py` and `skip_report_test.py`. They take about 4
  seconds. None was removed; two tests were renamed and check more than before.
- 2026-12-25T17:42:39Z: verification pass

### Fixes after the independent check

The check of d59c665 found no wrong form on a card, no lost decision while a note is refused and
nothing that stops the whole deck, but three points to fix:

- CI failed in `corpus_output_test.py::test_no_translation_string_grading_in_source`. The new
  comparison in `_cuts_markup` was missing from its reviewed inventory. It compares a source field
  with its own segments, never learner text. The first local run had left this file out, although it
  scans all of `src`.
- The guide, the changelog and this note did not say that realistic notes which v0.5.0 read
  correctly are refused. They now do, and the message no longer misleads for them: "A separator
  would cut a tag or character reference open. Write the whole separator, including its spaces,
  outside tags and character references." The refusal is unchanged.
- The guide said that rejections are kept, but correcting the text makes every decision on the note
  stale. The guide and the changelog now say that these decisions have to be made again. The guide
  adds that the stale entries must leave the decision file first, because they block new ones.

The four examples under "Left open" ran through `generate`, each with a second, valid note. v0.5.0
and 307b7c0 export six cards for `amāre`. This code skips the note as `separator_mismatch`. With the
separator written as the message says, it exports the same six cards as v0.5.0.

A rejection of `amāvī` on `amāre;<b>amō</b>; amāvī; amātum`, recorded on 307b7c0, leaves the note
without cards while it is refused. After the correction the note exports six cards, the rejection is
reported as stale, and `claims record` refuses a new decision until the entry is removed.

Checks on the final code, on Python 3.14; the full suite is left to CI. Only this note changed after
them:

- `ruff check`, `ruff format --check` and `mypy` passed.
- 1269 tests passed in 44 files: the changed test files, the tests of `principal_parts.py` and its
  direct users, the golden replays and the tests that scan the source tree, now with both
  `corpus_output_test.py` and `interaction_test.py`.
- `verb_parsing_test.py` and `corpus_output_test.py` also passed with terminal colours on.
- Not run: `grammar_pipeline_test.py`, `bounded_reference_test.py`, `bounded_reference_wheel_test.py`,
  `known_lemmas_test.py` and `release_candidate_test.py`, which are slow. CI on d59c665 passed the
  integration files among them; its E2E stage did not run because of the failure above.
- One test with six cases was added in `verb_parsing_test.py` (about one second). None was removed.
- These fixes had no new independent review before the push.
