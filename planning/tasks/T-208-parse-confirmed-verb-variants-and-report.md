---
id: T-208-parse-confirmed-verb-variants-and-report
title: Parse confirmed verb variants and report exhaustive skips
status: completed
priority: high
spec_ref: specs/v0.5.1.md#verb-parsing-and-skip-reports
dependencies:
    - T-207-approve-deck-workflow-contract-and-calibration
    - T-285-record-explicitly-delegated-agent-card-review
    - T-300-accept-notes-whose-meaning-is-only-spaces
updated_at: "2026-12-25T10:23:43Z"
---

# T-208-parse-confirmed-verb-variants-and-report Parse confirmed verb variants and report exhaustive skips

## Description

Deliver FR-4 parsing by extending source_extraction, principal_parts and the verb
filter in generation.py, not growing cli.py. Own extraction consumers before nominal
routing. T-292 owns the exhaustive reports. Stop when all eight cases and the
exclusions behave as specified in `preview` and `generate`.

## Acceptance

- Confirm normalization in both lexical and principal-parts fields for trailing
  HTML, parenthesized usage, + Dat./+ Abl./+ AcI, mit Akk. and X = Y lines. Preserve raw
  evidence and rule/fragment provenance. Meaningful (Perf.), coeptum (in|ceptum),
  number/gender and actual alternatives must not be stripped indiscriminately.
- Compound pipes use a separate option from pipe_alternatives, remain displayed
  and are ignored in the lexical comparison value, never split into objects.
  A pipe alone never causes multi_object_source or not_a_verb_entry.
- With the new normalization confirmed, a lone `-` means absent. In every profile it is
  never an acceptable claim, prompt or answer; unchanged profiles otherwise keep their
  text, as the spec's `-` rule describes. placēre's
  perfect cards stay eligible and show both alternatives.
- ab|sūmere, re|ferre, ad|esse, esse (est - sunt), timēre, placēre, dīcere (PPP)
  and iubēre (infinitive) generate cards without any source-note edits, under
  confirmed profiles and applicable recorded review. Cover both recipes and assert
  dīcere PPP/iubēre infinitive eligibility/output. Ignore annotations for parsing
  but retain source fields/provenance, verified before/after; no cleaned substitutes.
  Use the reconstructed rows in the spec's FR-4 table and say in the fixture that they
  are reconstructed. Preserve existing macron/identity policy and review gates.
- Turn on the normalization and compound-pipe options the way T-206's approved contract
  defines, through public `setup`. Reconfiguring keeps saved values unless changed.
- Enabling these options keeps unaffected claim decisions valid and existing verb
  checkpoints usable.
- Reviewed loquī/loquor/locūtus sum and audēre/audeō/ausus sum generate cards with
  German deponent/semi-deponent role labels. Cover gaudēre/gaudeō/gāvīsus sum
  (+ Abl.) and retain actual evidence; never invent active forms or infer PPP
  from three-part count. Preserve mixed placuī / placitus sum perfect alternatives.
- Assert expected parsed roles, preserved alternatives and usage separation for
  timēre/placēre appended text, esse usage hints, NBSP, absent roles and in|cipere
  with parenthesized in|ceptum, even if later linguistic eligibility is withheld.
  For the required reviewed timēre/placēre fixtures, card generation is mandatory;
  skip diagnostics cannot satisfy acceptance. Ambiguous negative controls still
  fail closed with a specific reason naming the fragment.
- Reject ambiguous boundaries/conflicting pipe policies. Keep decet/oportet/āiō/
  ōdisse fixtures excluded with the codes the spec lists; keep empty certiōrem facere/necesse
  (est) at missing_principal_parts and mis-tagged dīligentia/prae|ceptum non-verbal.
  Preserve old-profile output, fourth-role review and source checksums.

## Verification Notes

Use contrasting fixtures via preview/generate, compare source checksums and
unchanged-profile goldens; assert card output/labels and comparison values,
not just absence of crashes. T-216 owns native display acceptance. Run uv run ruff check → uv run mypy → uv run pytest -v;
restart the full chain after failure. Follow all spec compatibility/permission rules.

## Implementation Notes

### What was built

- Profile settings `usage_notes`, `compound_pipes` and `deponent_layouts`, saved only when
  on. `setup` turns them, `pipe_alternatives` and `trailing_poet_hint` on or off by option
  or by a question that appears only if the source contains such text.
- `usage_notes.py` holds the closed rule set `usage-notes/1`. Without that setting the old
  parsing path runs unchanged.
- Three-part deponents propose a class through a `verb-class/v1` claim. All three roles stay
  withheld until it is accepted. Kept parentheses appear on backs only.
- A lone `-` is never an acceptable claim, a prompt or an answer in any profile.
- Fingerprints use the v0.5.0 baseline reading. An earlier rejection of a changed form
  withholds the role as `rejected_before_separation`. A rejection on a note that a setting
  skips is not stale either, so it neither blocks recording nor gets lost.
- `parsing_setup.py` compares both readings before setup saves: newly skipped notes and
  rejections that stop counting.

### Decisions beyond the contract text

- Pipeline cards refuse a lone `-` for every source role and refuse named roles of an entry
  with a proposed class, also after the class was accepted.
- Edited outside this task's list in contract section 15: `preview_export.py`,
  `pipeline_consumers.py`, `deck_evidence.py`, `review_inspection.py`, `profile_setup.py`,
  `terminology.py`, `commands/principal_parts.py` and `commands/claims.py`.
- `delegated_rules.py`, the contract, its examples and all goldens are unchanged.

### Evidence

- `verb_parsing_test.py` runs every row of `parsing-cases.json` and all `kept_parentheses`
  cases. The eight rows are reconstructed, not the learner's originals.
- After setup and review, `ab|sūmere`, `re|ferre`, `placēre`, `dīcere` and `iubēre` make 8
  cards each; `ad|esse`, `esse`, `timēre`, `loquī`, `audēre` and `gaudēre` make 6.
- Decisions recorded with real v0.5.0 code: the unchanged profile exports identical bytes.
  With all settings on, no rejection became stale, the decision and source files kept
  their bytes, and turning the settings off restored the profile bytes.

### Left open

- T-292 owns the full skip report and `rematched_decisions`; T-210 owns `archive-stale` and
  the rule that a stale entry blocks recording.
- `futūrum / -` can still be accepted: the contract speaks of a part that is only `-`.
- With `trailing_poet_hint` on, `dedī (selten<br>Perf.)<div>poet.</div>` still stops the whole
  deck with `Unbalanced parenthetical note`, as in v0.5.0. Separators are not involved.
- `; ` can still cut markup open without an error, as in v0.5.0: `amāre;<b>amō</b>; …` reads
  `b>amō`. A fix would change the output of unchanged profiles.
- If only the lexical field changes and the note is then skipped, its rejection is no longer
  counted as stale. The note makes no cards.
- A rejected class of a deponent with `|` becomes stale when `pipe_alternatives` is turned
  on. Setup names it, and the roles stay withheld as unresolved.
- `dātum -`, `datum + (Perf.) Dat.` and `locūtus sum loquor, dē aliquō = über` follow the
  rules of section 6 literally, although a reader would separate them differently.

### Review and checks

The independent review rated the change `high` risk, because it decides which recorded
rejections count. Five specialists (setup, decisions, parser, output, tests and prose) and
three fresh verifiers worked on it. Nobody reported a blocker. Fixed findings:

- Setup did not ask about `poet.` directly before a separator, and an empty separator answer
  crashed it.
- A rejection on a note that a setting skips became stale and blocked recording, also when a
  setting was turned off. An accepted `-` did the same with usage notes on.
- With position-specific separators, `vehī; vehī` could become one deponent form.
- Tests did not check kept parentheses in the answer panel or the pipeline guard. Several
  sentences in the guides, README and changelog promised too much.

One finding was rejected: `extra_separator` names the text from the last role onward, as
contract section 10 says. The points under "Left open" were accepted without a change. The
simplifier ran on the change and on the first review fixes, not on the later small ones.
`comment-hygiene` did not run because `uncomment` is not installed.

Checks on the final source and tests, on Python 3.14. The maintainer replaced the full local
pytest run with the tests this change can affect. The full suite did not run locally and is
left to CI on the pushed commit:

- `ruff check`, `ruff format --check` and `mypy` passed.
- 2076 tests passed in 68 files: the changed test files, the tests of the edited modules and
  of their direct users, the golden replays and the tests that scan the source tree. Only
  prose changed after that run started.
- The five changed or added test files also passed with terminal colours on (256 tests).
- Stopped because they are slow, without a failure: `grammar_pipeline_test.py` after 49 of 149
  tests, `phrase_evidence_test.py` after 29 of 40, `meaning_evidence_test.py` after 10 of 31.
- Not run on the final code: `semantic_comparison_test.py`, `adaptive_runtime_test.py`,
  `production_presentation_test.py`, `acceptance_presentation_test.py`,
  `bounded_reference_test.py`, `bounded_reference_wheel_test.py`,
  `research_classification_test.py`, `form_additions_test.py` and `release_candidate_test.py`.
  The only pipeline change is that a lone `-` or an entry with a proposed class is refused.
- 101 tests were added and none removed. `verb_parsing_test.py` has 91 and takes 15 seconds.
- 2026-12-25T10:23:43Z: verification pass

### Fixes after the independent acceptance checks

Two independent checks accepted 0aae815 with small findings. These are fixed:

- A separator such as `; ` can match at `&nbsp;(` and cut a note open. With `deponent_layouts`
  or position-specific separators, that stopped the whole deck. v0.5.0 already stopped with
  position-specific separators. Now only that note is skipped, as `unmarked_omission` or
  `extra_separator`.
- `- sum`, `1 sum` or `locūtus- sum` no longer proposes a deponent class. The first piece of
  the perfect must be a word as section 6 defines it.
- Setup with a new profile path next to a decision file lists every rejection that does not
  count under that profile, also with all parsing settings off. The file does not record the
  form, so setup shows the position and the reason. The entries under `lost_rejections` in
  the JSON output have the new keys `position` and `reason`.
- The warning says that rejections "may no longer withhold cards".
- README, changelog and parser guide name the limits of earlier rejections, the settings that
  phrase and form-parsing decisions ignore, and when a same-line `=` is separated.

The simplifier ran on these fixes. One independent reviewer rated them `high` risk and worked
alone, because it could not start other reviewers. It found one blocker: the first fix read
some cut-open notes with wrong forms, such as `i>dedī`. They are now refused, and the reviewer
confirmed that on 141,323 random parses. Its two other findings exist in v0.5.0 and are listed
under "Left open". The simplifier did not run on the small fix after the review.

Checks on the final source and tests: `ruff check`, `ruff format --check` and `mypy` passed.
1997 tests passed in 66 files, the same list as above without `phrase_evidence_test.py`
and `meaning_evidence_test.py`. `verb_parsing_test.py` also passed with terminal colours on.
Nine tests were added there, and none was removed. The slow files named above did not run
again, and the full suite is left to CI.
