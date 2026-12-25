---
id: T-302-refuse-dashes-beside-forms-and-cut-markup
title: Refuse dashes beside forms and cut markup
status: todo
priority: high
spec_ref: specs/v0.5.1.md#verb-parsing-and-skip-reports
dependencies:
    - T-292-report-exhaustive-note-level-skips
updated_at: "2026-12-25T13:16:04Z"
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
