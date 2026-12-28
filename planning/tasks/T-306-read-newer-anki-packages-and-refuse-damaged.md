---
id: T-306-read-newer-anki-packages-and-refuse-damaged
title: Read newer Anki packages and refuse damaged ones clearly
status: completed
priority: medium
spec_ref: specs/v0.5.1.md#reference-setup-and-css-diagnostics
dependencies:
    - T-304-fix-setup-line-breaks-and-phrases-overwrite
updated_at: "2026-12-28T14:19:59Z"
---

# T-306-read-newer-anki-packages-and-refuse-damaged Read newer Anki packages and refuse damaged ones clearly

## Description

Four older problems with reading Anki packages. The checks of T-214 found them, and the loop
confirmed each one on `8f51cac`; for the size limit it tested the library call only.

- `preview` and `generate` refuse a package exported without "Support older Anki versions" with
  "collection database is not a valid SQLite database", although the file is fine. T-214 also
  reports this for `setup`.
- `inspect` ends with a Python traceback on a damaged package.
- The table of `inspect` prints control characters from a deck unescaped, so a deck can change
  how the terminal shows text.
- `max_output_size` of `zstandard` does not limit data that declares its own size. `sources.py`,
  `review_packages.py` and `cli.py` rely on it, so a crafted package can use up the memory.

A likely cause of the first problem is that SQLite cannot open Anki's newer tables without the
`unicase` collation, which `reference_comparison.py` registers. Check this first.

## Acceptance

- `setup`, `preview` and `generate` read the newer format without the optional `anki` package, if
  the note data allows it. The same deck exported in both formats gives the same notes, cards,
  identities and exported bytes. If it proves impractical, the error names the format and tells
  the learner to export again with "Support older Anki versions" turned on.
- Truncated, empty and foreign files, a package without a collection and wrong data types give
  one clear message and a nonzero exit in `inspect`, never a traceback. Check the other commands
  that read packages for the same gap.
- No text from a deck or a file name reaches the terminal with raw control characters or as
  Rich markup in `inspect`.
- Every place that unpacks a collection stops at its limit without holding more in memory. Use
  one helper, for example `_decompress` in `reference_comparison.py`, instead of six copies.
- Packages in the older format keep their output, identities and exit codes. No source file
  changes.

## Verification Notes

Compare v0.5.0, the base and the final code through the public commands. Use synthetic packages
and exports of disposable Anki 26.9.3 collections in both formats. Test the limit with a lowered
value or a memory limit for the process, not by exhausting the machine. Run the checks for the
changed code and leave the full suite to CI, as the loop does.

## Implementation Notes

- On 2026-12-27 the maintainer, Felix Müller, answered "Yes to both: suggestions only, and add
  the deck file task" in the
  [loop thread](https://ampcode.com/threads/T-01a2a44a-a72c-759d-9d58-ce95d886744a). The second
  question asked for one task for these four problems, after T-304 and before the final
  acceptance checks. An agent recorded this decision; it did not make it.

### What changed

`sources.open_collection` is now the only place that unpacks a collection. It replaces the copies in
`sources.py`, `review_packages.py` and `reference_comparison.py` and the five in `cli.py`.

- Cause of the first problem: SQLite 3.53 (Python 3.14) cannot read Anki's newer `fields` table
  without the `unicase` collation; SQLite 3.46 (Python 3.13) can. The collation is now registered.
- Unpacking goes in small steps and stops at 512 MiB, whatever size the package declares. Only stored
  and deflated files are accepted, because Python unpacks the other methods without a limit.
- The placeholder next to a newer collection is never read as the deck.
- Views, virtual tables and computed columns in place of Anki's tables are refused. Triggers are switched
  off and do not stop a command, because Anki keeps them, also in a `.colpkg` export.
- `split --output-format apkg` and `generate --usfx` can rewrite newer packages. They finish the new
  file beside the output before they replace it. In a folder that is not writable they write directly.

### Commands that read a package

| Command | Damaged package before | Now |
|---|---|---|
| `setup`, `generate --profile` | exit 2, one message; one damage type gave a traceback | exit 2, one message |
| `preview --profile` | the same after the comparison; with `--json` the error was plain text | exit 2, one message, JSON with `--json` |
| `inspect` | traceback, or exit 0 | exit 2, one message |
| `preview --usfx`, `generate --usfx`, `split` | traceback, or exit 0 | exit 2, one message |
| `validate` | traceback, or exit 1 | exit 1, one message |
| `claims list`, `inspect`, `export-review`, `archive-stale`, `record`, `streams confirm`, `phrases` | exit 1; one damage type gave a traceback | exit 1, one message |
| `corpus-cards`, `pipeline` | the error of `sources.py` | the same path; read in the code, not run |

### Changes for formerly accepted input

- Every command refuses a note type or field name that is not text, such as a number, a note ID that is not
  a whole number, and field values that are not readable text. genanki can write a number as a name, but
  Anki 26.9.3 cannot import such a file either. Damaged tags or GUIDs stop only the commands that use them.
- `inspect`, `split` and the `--usfx` commands also refuse notes of a missing note type and invalid note
  type metadata. Some of these gave a partial result.
- Every command refuses a collection compressed with bzip2, LZMA or zstd inside the ZIP file.
- `split` and `generate --usfx` refuse the source package as output, also through a link. They used to
  destroy it.
- `preview` no longer prints the note type comparison above an error.

Packages in the older format otherwise keep their output, identities and exit codes. No stored format
changed.

### Limits and follow-ups

- `split --output-format apkg` and `generate --usfx` replace an existing output, so another hard link to it
  keeps the old content. A run that is killed can leave a hidden `.latinitas-…` folder beside the output.
- A wrong `--source-field` or `--new-field` still ends in a `KeyError` traceback, also with a valid
  deck. A full or missing output folder and a read-only output file also still give a traceback, as on the
  base, but an earlier output survives.
- `setup --json` prints C1 and bidirectional controls unescaped. Escaping them would change its bytes.
- A costly `CHECK` or `DEFAULT` expression in a crafted package can still delay `split --output-format
  apkg` or fill the memory.
- `claims inspect` cannot check cards in a newer package and advises an export with "Support older Anki
  versions".

### Checks

On the final `src/` and `tests/` (sha256 of `git diff d9f03f5 -- src tests` with the changed files, without
the new test file: `0d905318…`):

- `ruff check`, `ruff format --check` and `mypy` (325 files).
- The tests of the edited modules and of their users: 43 test files and all of `tests/e2e` with the golden
  replays, 1820 passed and 22 skipped, on Python 3.14. They include the scans of the source tree in
  `interaction_test.py`, `corpus_output_test.py` and `cli_test.py`.
- The three changed or added test files with terminal colours on, as in GitHub Actions: 100 passed.
- `anki_package_test.py` and `sources_test.py` on Python 3.13: 58 passed.
- Through the commands, with exports of Anki 26.9.3: the same deck in both formats, decisions carried over
  to the newer export, a source stream, rewritten packages imported into Anki, and 60 damaged packages.
  Older packages compared with c09802c and, without nominal cards, with v0.5.0.

The full suite did not run. It is left to CI, as the loop decided.

Review: risk tier high. A coordinator, four specialists and an independent reviewer took part. All
blocking findings are fixed. The last three fixes, for nested views, macOS helper files and a wrong
position of a media file, followed the last review. The implementer checked them with the reviewer's own
packages, and nobody reviewed them again. `comment-hygiene` did not run, because `uncomment` is not
installed.
- 2026-12-28T14:19:59Z: verification pass

### Follow-up after the independent check of 792421c

The check found nothing blocking and covered the three fixes that nobody had reviewed again. The loop asked
for one more commit on 2026-12-28:

- A trigger on one of Anki's tables no longer stops a command. It does not fire while a package is rewritten.
- `inspect` and `preview` no longer advise another export if `preview` cannot read the deck.
- The lists of changes and limits above and the changelog are corrected.

Checks on the final `src/` and `tests/` of the follow-up: the same selection as above, 1820 passed and 22
skipped; `ruff check`, `ruff format --check` and `mypy`; the changed test files with terminal colours on as
in GitHub Actions (100 passed with `sources_test.py`) and on Python 3.13. Whole-collection exports of Anki
26.9.3 with three triggers were read and rewritten in both formats without a trigger firing. The full suite
is left to CI. Review: risk tier medium, one reviewer, nothing blocking; both remarks on this note are applied.
