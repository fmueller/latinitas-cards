---
id: T-306-read-newer-anki-packages-and-refuse-damaged
title: Read newer Anki packages and refuse damaged ones clearly
status: todo
priority: medium
spec_ref: specs/v0.5.1.md#reference-setup-and-css-diagnostics
dependencies:
    - T-304-fix-setup-line-breaks-and-phrases-overwrite
updated_at: "2026-12-27T08:17:55Z"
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
