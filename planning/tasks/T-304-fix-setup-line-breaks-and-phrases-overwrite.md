---
id: T-304-fix-setup-line-breaks-and-phrases-overwrite
title: Fix setup line breaks and phrases overwrite
status: completed
priority: medium
spec_ref: specs/v0.5.1.md#profile-setup-clarity
dependencies:
    - T-215-persist-setup-terminology-and-warn-on-misleading
updated_at: "2026-12-28T09:56:43Z"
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

### What it does

- `setup`: line breaks never become the proposed separator. Every deck that setup read before keeps
  its proposal and saved profile. Only the question between a readable field and one with line breaks
  is gone. Before saving, setup warns about another field that may hold the forms on separate lines.
- `phrases select`, `recipes` and `export` refuse the source, profile, identity file, decisions with
  lock and archived copies, checkpoints and stream files of the deck, also beside the real file
  behind a link. They also refuse their inputs and the decisions about them. `deck_files` and
  `decision_files` in `preview_export.py` are now the one list, shared with `protected_files`.
- `reject_streams` in `source_streams.py` stops a command before its first write if an output leads
  into a stream directory of any profile, or would create a folder in a `*.streams` directory.
  Letter case does not matter.
- `pipeline export` and `run` refuse the folder with the mandates. An export there made the store
  damaged, so all delegated cards were withheld.
- `preview --report-csv` keeps a link to a folder that holds a protected file.

No stored format changed. No conflict with the contract was found; `delegated_rules.py` is unchanged.

### Commands that write a file the user names

| Commands | Streams before | Streams now |
| --- | --- | --- |
| `generate --profile`, `preview --report-csv`, `claims export-review`, `reference-setup`, `authored export --delegated` | refused | refused |
| `setup`, `split`, `annotate`, `cloze`, `generate --usfx`, `terminology upgrade` | written | refused |
| `form-parsing export`, `authored export`, `phrases select`, `recipes`, `export` | written | refused |
| `managed adopt`, `managed emit --output` | written | refused |
| `corpus normalize` with `--manifest`, `annotations segment`, `plan`, `approve`, `import-translations`, `apply` | written | refused |
| `corpus-cards select`, `deselect`, `export`, `plan` | written | refused |
| `curated preview`, `review`, `export`, `pipeline adapt`, `preview`, `run`, `export` | written | refused |
| `delegation create`, `delegation revoke` with a missing directory | written | refused |
| `managed emit --state`, `observe`, `reconcile`, `delegation extend`, `revoke`, commands with an existing `--run` | written | written; they continue existing files |

Deck state outside of streams is protected by `generate --profile`, `preview --report-csv`,
`claims export-review` and `reference-setup` as before, and now by `phrases`.

### Exceptions to the acceptance points

- "Never stop `setup`": `csv.Sniffer` can still guess a wrong delimiter for unusual decks, as before.
- "No output in a source stream": `split`, `annotate`, `cloze` and `generate --usfx` overwrite a
  stream file through a hard link, as before. A link planted in advance at `OUTPUT.lock` or at
  `mandates` in a delegation directory also leads there. `docs/source-streams.md` names the hard link.
- "Any other target works as before": `pipeline export` refuses every path below
  `.latinitas/delegation`, also a harmless one or one that leaves it with `..`. All commands refuse
  a new folder in any `*.streams` directory. The `phrases` outputs refuse every name that
  `reference-setup` refuses: names ending in `.latinitas.json`, `.latinitas-cards.json`,
  `.latinitas-nominal-cards.json` or `.claims.json`, also with `.lock`, names containing
  `.claims.json.`, and every path below a `*.streams` name. Some of these worked before.

### Forms on separate lines

Setup cannot separate them. With another field that has commas, such as glosses, `setup
--non-interactive --confirm` saves that field as the principal parts, as it does for forms with
spaces between them. Asking instead would stop setup because of line breaks, which the spec forbids.
The loop decided on 2026-12-28 to keep saving and to warn.

### Left to a later task, all as before this change

- `phrases`, `split`, `generate --profile --output` and `preview --report-csv` can replace mandates,
  review records and managed state at a path the user names. The last three can also replace the
  decisions about a recipe plan.
- `pipeline run`, and `pipeline export` without `--delegation`, do not recognize a directory that is
  used for mandates only through `--delegation` in other commands.
- `pipeline adapt`, `--save-profile`, `curated export` and `curated preview` can write among mandates.
- `split`, `annotate`, `cloze` and `generate --usfx` can replace deck state outside of streams. `setup`
  replaced none of the state files tried: it stops because they are no profiles.
- `setup --profile` can save directly in a `*.streams` directory; a stream of that profile then
  damages the first deck.
- On a file system that ignores letter case, mandate folders and state files that do not exist yet
  are recognized only in their usual spelling.

### Tests

The maintainer replaced the full local pytest run with the tests this change can affect. The full
suite is left to CI on the pushed commit and has not passed locally.

- On the final `src/` and `tests/`: `ruff check`, `ruff format --check` and `mypy` (324 files), and
  61 affected test files (2822 passed, 8 skipped), among them the golden replays, the scans of the
  source tree, `grammar_pipeline` and `delegated_review`.
- The eight changed test files passed again with terminal colours on as in GitHub Actions (573
  passed, 6 skipped). One new test can only fail on Python 3.13; its fault was shown there by hand.
- The new tests failed on the base or on the code before the fix they cover. No test was removed.
- Of 600 random decks, all 420 that the base reads give the same output and saved profile. The base
  stopped on the other 180 with the separator error; the final code never does. In the review,
  2,119 more decks that the base reads were identical too.
- v0.5.0, the base and the final code were compared through `setup --reconfigure` and
  `phrases select`; the base and the final code through `pipeline export`.
- `annotate` was not run with CLTK, and no file system that ignores letter case was used.

### Review

Risk tier high: a coordinator, five specialists, four challengers. Nothing blocking is left. Fixed:
state files beside linked inputs, new folders in `*.streams`, `..` in paths, `delegation revoke`,
an error on Python 3.13, a mandate rule that closed too much, wrong sentences in the documentation
and gaps in the tests. The challenge rounds were spent before the last change to `setup`, so only
the coordinator reviewed that one. `comment-hygiene` did not run, because `uncomment` is not installed.

### Follow-up after the independent check of 6e1eea3

The check found nothing blocking. The loop asked for one more commit on 2026-12-28:

- The `phrases` outputs now also refuse the state files of other decks, by the name rule of
  `reference-setup`, and an existing file that can be read as a checkpoint, whatever its name. An
  earlier output of the same command can still be replaced.
- A field with line breaks no longer ties with a field that has a readable separator. So
  `--non-interactive --confirm` no longer stops there. Two readable fields are still a question.
- `setup` prints `Warning:` directly before the save question or the "Saved" line, and adds the text
  to `warnings` with `--json`. It replaces the sentence under "Uncertainty". It does not appear if
  `--principal-parts-field` was given, or if the chosen field contains the lexical entry in at least
  half of its filled rows.
- The warning advises commas between the parts and a new profile. Only choosing the field is not
  enough: `generate` then stops with `separator_mismatch`.
- Messages and `docs/source-streams.md` say that names ending in `.streams` are reserved.
  `phrases export` names the file that already exists.

Limits:

- `phrases` still replaces an identity file with a name of its own, and a checkpoint that this
  version cannot read.
- The warning is missing if the lexical entry field is the gloss keyword that the chosen gloss field
  repeats. It prints a field name with control characters in escaped form, which cannot be pasted.

Checks on the final `src/` and `tests/` of the follow-up: `ruff check`, `ruff format --check` and
`mypy` (324 files); 28 affected test files (1230 passed), among them the golden replays and the scans
of the source tree; the three changed test files with terminal colours on as in GitHub Actions (266
passed). The cases for the first three points failed on 6e1eea3 or on the code before the fix.
Against 3c71e94, 2,000 runs of `setup` on 500 random decks differ only where the base stopped with
the separator error or asked the tie question. The full suite is left to CI.

Review of the follow-up: risk tier medium, one reviewer, who also challenged the findings because it
could not start others. Nothing blocking is left. Its last two proposals, against false warnings for
emptied fields and `&nbsp;` as a separator, were applied as proposed. The simplifier pass and
`comment-hygiene` did not run on the follow-up.

- 2026-12-28T09:56:43Z: verification pass
