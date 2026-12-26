---
id: T-304-fix-setup-line-breaks-and-phrases-overwrite
title: Fix setup line breaks and phrases overwrite
status: todo
priority: medium
spec_ref: specs/v0.5.1.md#profile-setup-clarity
dependencies:
    - T-215-persist-setup-terminology-and-warn-on-misleading
updated_at: "2026-12-26T09:09:34Z"
---

# T-304-fix-setup-line-breaks-and-phrases-overwrite Fix setup line breaks and phrases overwrite

## Description

Two defects exist since v0.5.0. The loop reproduced both on v0.5.0 and on bc05478:

- `setup --reconfigure` exits 2 with `principal-part separators must not be empty` for a CSV whose
  only entry is `īnsula, īnsulae f.` followed by three line breaks. One regular verb in the deck
  avoids it. `"\n"` in `_CANDIDATE_SEPARATORS` of `profile_setup.py` becomes the proposed separator.
- `phrases select inputs.json request.json OUTPUT` exits 0 and replaces OUTPUT if that is the
  deck's `.claims.json`, its lock, an archived copy of it, or a verb or nominal checkpoint. Only
  the deck, its profile, its identity file and the files of the phrase input are protected.

## Acceptance

- Line breaks in source cells never stop `setup`, with and without `--reconfigure`. Cover breaks
  at the start, inside and at the end of a cell, and CR LF. A deck without a readable separator gets
  the same kind of answer as other such decks. No separator is guessed that the profile refuses.
- Decks that `setup` reads today get the same proposals and saved profile.
- `phrases select` and `phrases recipes` refuse every state file of the deck, as given and beside
  the resolved source, also through links and relative paths. They exit nonzero and change nothing.
  Check the outputs of the other `phrases` commands for the same gap.
- No output of `phrases`, `setup`, `pipeline export`, `corpus-cards`, `split` or `generate --usfx` replaces
  or creates a file in a source stream directory, of any profile. Check the outputs of the other
  commands for the same gap.
- Use the rule in `protected_files` of `preview_export.py` instead of writing a second one. Any
  other target works as before.

## Verification Notes

Compare v0.5.0, the base and the final code through the public commands. Run the checks for the
changed code and leave the full suite to CI, as the loop does.

## Implementation Notes

- The independent checks of T-209 and T-210 found these defects.
- On 2026-12-26 the maintainer, Felix Müller, answered "Yes to 1 and 3 as recommended" in the
  [loop thread](https://ampcode.com/threads/T-01a2a44a-a72c-759d-9d58-ce95d886744a). Question 3
  asked for one task for these two defects. An agent recorded this decision; it did not make it.
- The independent check of T-213 found that these commands can also write into source streams. For
  example, `phrases select` replaces the decisions of a stream, and `pipeline export` can create a
  `pending.json` that locks it. The loop added this point; the maintainer has not decided it.
