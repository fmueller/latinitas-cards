---
id: T-324-shorten-v051-user-documents
title: Make the v0.5.1 documents short and user-focused
status: completed
priority: medium
spec_ref: specs/v0.5.1.md#delivery-and-acceptance-plan
dependencies:
    - T-217-audit-deck-follow-up-compatibility-and-release
updated_at: "2027-01-02T09:59:53Z"
---

# T-324-shorten-v051-user-documents Make the v0.5.1 documents short and user-focused

## Description

On 2027-01-02, after the merge to `main`, the maintainer asked to make the changelog, README and
documentation fit the new version, "concise, user-focused". The README had grown to 683 lines and the
unreleased changelog to about 200, mostly details that belong in the guides.

Documents only. Package code, the approved contract, the goldens and the tested steps for going back
to v0.5.0 stay as they are.

## Acceptance

- The README leads from the goal to the first import and links to the guides. Its settings reference
  moves to `docs/deck-settings.md`.
- `docs/README.md` separates user guides from internal records and dated evidence.
- `[Unreleased]` has one to three lines per entry and still names all seven output changes of the spec, what users
  must do after the upgrade, the limits, and the sentence that the maintainer approved.
- User guides no longer call delivered features planned or pending.
- README, changelog and release record do not mention internal sample tests.
- All relative links and anchors in README, changelog, `docs/` and `specs/README.md` that this work
  touches resolve, and the README commands work with the 0.5.1 package.

## Verification Notes

Run the tests that read these documents, a link check, `git diff --check` and `taskrail validate`. Run the
README's quick start with the 0.5.1 wheel, also with interactive setup.

## Implementation Notes

- The quick start ran with the 0.5.1 wheel on `tests/fixtures/representative-university-latin.apkg`:
  interactive setup, preview, first and repeat export, `reference-setup` and the review sheet all exited 0.
  The Anki steps were not repeated; T-216 has that evidence.
- The README is part of the package metadata. The wheel and sdist that T-217 tested therefore no longer carry
  the current README. Package code is unchanged, and the release workflow builds its own files.
- `docs/releasing.md` lost its v0.5.0 section and its wording from before the first PyPI release.
- Left for the next code change: the docstring of `scripts/check-managed-capture.py` still says "README
  managed sequence". The walkthrough is in `docs/managed-capture-and-adoption.md`.
- 2027-01-02T09:59:53Z: verification pass
