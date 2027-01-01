---
id: T-318-stop-when-decisions-are-missing
title: Stop when the decision file is missing or misplaced
status: todo
priority: high
spec_ref: specs/v0.5.2.md#lost-or-misplaced-decisions
dependencies:
    - T-317-design-stops-for-missing-state
updated_at: "2027-01-01T10:27:18Z"
---

# T-318-stop-when-decisions-are-missing Stop when the decision file is missing or misplaced

## Description

Items 1 and 3 of the spec's list. If you reject a card and `<source>.claims.json` is then lost, or
renamed to the nominal checkpoint's name in a deck without noun and adjective cards, `generate` exits 0
and the rejected card returns. v0.5.0 and v0.5.1 both do this.

## Acceptance

- Both cases behave exactly as approved in T-317, and the message names the file.
- A refused run writes no output and changes no state file.
- The cases that T-317 lists as unaffected give the same CSV, state files and exit code as before.
- Source streams keep their present behavior.
- `docs/reviewed-claim-cli.md`, `docs/deterministic-csv-export.md` and the changelog match.

## Verification Notes

Reproduce: reject a card, delete `d.csv.claims.json`, run `generate`; then the same with the file renamed
to `d.csv.latinitas-nominal-cards.json`. Each needs a regression test that fails without the fix.

## Implementation Notes
