---
id: T-311-let-review-keys-work-on-the-meaning-control
title: Let review keys work on the Meaning control
status: todo
priority: high
spec_ref: specs/v0.5.1.md#independent-meaning-presentation
dependencies:
    - T-310-correct-late-refusals-and-misleading-advice
updated_at: "2026-12-29T17:29:47Z"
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
