---
id: T-311-let-review-keys-work-on-the-meaning-control
title: Let review keys work on the Meaning control
status: completed
priority: high
spec_ref: specs/v0.5.1.md#independent-meaning-presentation
dependencies:
    - T-310-correct-late-refusals-and-misleading-advice
updated_at: "2026-12-29T22:27:44Z"
---

# T-311-let-review-keys-work-on-the-meaning-control Let review keys work on the Meaning control

## Description

T-297 found in real Anki that the review keys 1 to 4 do nothing while the *Bedeutung* or
*Meaning* control on a card back has the focus, also after a click. FR-9 says that ordinary
review keys still work. The control is `contenteditable`, because Anki otherwise takes Enter and
Space before the page sees them. The keyboard handling in `reference_templates.py` handles Enter
and Space and lets every other key end in the control.

On 2026-12-29 the maintainer decided that Enter and Space toggle the control as today and every
other key releases the focus and works at once. The published names `disclosure-de-1` and
`disclosure-en-1` keep their names and change in place, because no release contains them. The
panel *Warum diese Antwort?* of the nine automatically accepted cards keeps its behaviour and is
a known limit for the release notes, because its digests are bound to their acceptance.

## Acceptance

- In Anki Desktop, with the control focused by Tab and by a click, one press of 1, 2, 3 or 4
  grades the card once with that grade. Try open and closed controls, verb and nominal cards, and
  both languages.
- Enter and Space toggle the control and never grade the card. Holding a key toggles once.
- Tab and Shift+Tab move the focus as before. The control accepts no text, paste or drop.
- Other shortcuts of the reviewer work from the control too, at least undo, edit, bury and
  suspend. Name any that needs a second press.
- The inline backs, all fronts, the CSS, `REFERENCE_CARD_TEMPLATES`, `grammar-v1`, the curated
  digests, `DISCLOSURE_SUMMARY_ATTRIBUTES` as the acceptance panel uses it, and every accepted
  automatic card keep their bytes. The deck backs get a constant of their own.
- `reference-setup`, `inspect`, `managed` and `claims inspect` recognize the new backs under the
  same names. A collection with the earlier development backs gets the existing result for
  unpublished backs and a way forward.
- Contract section 7 describes the new handling and that the panel of the automatic cards does
  not have it. The example `reference-setup.json`, `docs/reference-note-type.md`,
  `docs/nominal-cards.md` and the "Known problems" of `docs/native-v051-acceptance.md` match it.

## Verification Notes

The attribute text that T-297 tried in Anki 26.9.3 as "variant K" is the starting point. A browser
test cannot show what Anki does with a key, so repeat the native check with the kit of T-297 and
record a short video. Run the checks for the changed code and leave the full suite to CI.

## Implementation Notes

- It runs after T-310 and before T-216. The maintainer's approval covers the changes to the
  contract and its example that this task names, and no others.
- T-217 names the limit of the nine cards in the release notes.

### Result

The deck backs have an attribute text of their own, `_MEANING_SUMMARY_ATTRIBUTES`. It starts from variant K and
differs from it in three points, each because of a result in Anki 26.09.3:

- `blur(); focus(); blur()` instead of `blur()`. With variant K, Shift+Tab after a click stopped at the control again.
- Enter and Space toggle also while Shift is held. With variant K, Shift+Space after Shift+Tab made the next Space do
  nothing.
- `onfocus` and `oninput` put the label back. Text composed with an input method stayed in it, on the base too, because
  a page cannot refuse it.

Exempting Shift and the other modifiers from the release was tried and dropped: `@` then needed a second press.

### Native check

Anki Desktop 26.09.3 on X11, disposable copies of `show-2` (German) and `show-5` (English), real key events.

- One press of `1` to `4` with the focus by Tab or click, control open or closed, verb and nominal cards, both
  languages: 0 of 64 graded on `a7d61bb`; 64 of 64 stored exactly one review with that grade on the final text.
- Undo (`u`, Ctrl+Z), edit, bury and suspend card and note, flag, mark, card info, options, due date, auto advance,
  keypad 3, statistics, browse and decks worked with one press. On `a7d61bb` only the ones with Ctrl did.
- Two of 95 presses of `@`, one after the other, did nothing and stored no review. The independent
  check reproduced such a loss: if `2` arrives before the page has handled Shift, Anki does not match the key to its
  shortcut. With no gap between Shift and `2`, `@`, `!` and `*` worked in 1 of 240 presses, and as separate key events
  `@` worked in 350 of 350. On a French layout, `1` to `4` can be lost the same way. No wrong review was stored.
- After a key such as Shift alone the control has no focus, so Enter or Space grades the card. This follows from the
  decision, and the guide says so.
- Holding Enter toggled twice in one run. The base does it too: the window system sent an extra release and press.
- Step D3 of the kit passed for both cases without Escape, with a video.
- A collection with the backs of `a7d61bb`: `inspect` says `templates_differ`, `managed capture` prints `custom`, updates
  still work, and `claims inspect` calls the templates unsupported. After the backs were replaced in Anki's dialogs, all
  three recognized them, and cards, notes, schedules and reviews were the same.
- The panel *Warum diese Antwort?* ignored `3` as before; Escape and then `3` graded.

Input-method text was sent as Qt events, and the drop as a page event. No input-method program, screen reader, phone,
Windows or macOS was tried.

### Review

Risk tier high: a coordinator and four independent reviewers. Fixed: composed text in the label, Shift+Space, a wrong
date and a missing warning in the guide, and a lost pin on the bytes of the acceptance panel, which the digests of the
deck backs had held until now. The coordinator confirmed the fixes and found no blocking defect. Not changed: `inspect` still
says for old development backs that you can keep your own; the guide corrects it. Comment hygiene was skipped, because
`uncomment` 3.7.0 is not installed.

### Tests

The maintainer's loop replaces the full suite with focused checks. All ran on the final `src/`, `tests/` and `docs/`:

- `uv run ruff check` and `uv run mypy` passed.
- 67 test files: the two changed ones, those of the edited module and its direct users, the golden replays, the contract
  example tests, `interaction_test.py`, `corpus_output_test.py`, `cli_test.py` and others that scan the source tree or
  read the changed documents. 2,655 passed, none skipped.
- The two changed test files also passed with GitHub's terminal settings.

Left out as slow and unaffected: `grammar_pipeline_test.py`, `semantic_comparison_test.py`,
`adaptive_preparation_test.py`, `meaning_evidence_test.py` and `pipeline_human_review_test.py`. The planning commit
`3771ad8` came in after these runs and changes no code or test; the tests that read `specs/` or `planning/` were run
again after it. The full suite is left to CI.
- 2026-12-29T22:27:44Z: verification pass
