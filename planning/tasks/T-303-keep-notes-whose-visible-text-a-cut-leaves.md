---
id: T-303-keep-notes-whose-visible-text-a-cut-leaves
title: Keep notes whose visible text a cut leaves intact
status: todo
priority: high
spec_ref: specs/v0.5.1.md#verb-parsing-and-skip-reports
dependencies:
    - T-302-refuse-dashes-beside-forms-and-cut-markup
updated_at: "2026-12-25T19:50:22Z"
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
