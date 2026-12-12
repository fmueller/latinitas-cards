---
id: T-286-capture-customized-compatible-destinations
title: Capture customized compatible destinations for content updates
status: completed
priority: high
spec_ref: specs/v0.2.0.md#safe-update-application
dependencies: []
updated_at: "2026-12-12T19:54:42Z"
---

# T-286-capture-customized-compatible-destinations Capture customized compatible destinations for content updates

## Description

A real v0.5.0 destination with field layout 3 and the frozen template slots was
rejected by `managed capture`: the learner had changed the CSS (left alignment)
and the Completion Present back (a collapsible meaning). Exact digest equality
treated user presentation as an incompatible layout, so no scheduling-preserving
content update was possible. Capturing the same collection also exposed reads
that fail on ordinary Anki 26.x collections: SQLite 3.5x needs Anki's `unicase`
collation to scan `fields`/`templates`, Anki keeps empty custom-study decks and
the review history of deleted cards, and APKG/COLPKG-sourced notes store an
empty Source Scope that the managed-set membership could not express.

Keep the existing compatible note type and its user presentation. Do not
install, replace or migrate templates, and do not add cards.

## Acceptance

- Capture accepts a destination whose fields, template names, ordinals, semantic
  keys and fronts match a known layout exactly, while CSS and backs may differ.
  The actual CSS and back digests stay in the binding, so observation fails if an
  import replaced them; fronts remain exact because they decide card generation.
- Renamed, missing, repurposed or reordered templates, changed fronts and
  malformed presentation digests are still rejected with the safe choices.
- Reads of Anki's schema-18 tables work with SQLite versions that require the
  `unicase` collation, without emulating Anki's ordering.
- Empty filtered decks and review logs of deleted cards are accepted; any card in
  a filtered deck is rejected.
- An empty managed-set scope binds only unscoped APKG/COLPKG members, whose
  identities derive without a scope.
- Enabling a disabled slot (for example PPP) stays an unsupported card addition.
- The native disposable recipe completes capture, adoption, plan, approval, emit,
  native CSV update import and observation with customized CSS/back, an unscoped
  COLPKG note, an emptied custom-study deck and an orphan review log, and full
  card/history/model/deck tables stay unchanged.

## Verification Notes

- Synthetic unit/integration tests cover accepted CSS/back customization, an
  observation that fails when an import restored the reference presentation,
  rejected fronts/names/ordinals/missing templates/malformed digests, the
  `unicase` read on SQLite 3.53.1, empty versus occupied filtered decks, orphan
  review logs and unscoped membership.
- `scripts/check-managed-capture.py` and `scripts/check-managed-anki.py` pass
  with `anki==26.9.3` on Python 3.14.7 / SQLite 3.53.1. Before the change,
  capture in the first recipe and the second recipe's own table reader failed
  with `no such collation sequence: unicase`.
- A private Anki 26.11 export (schema 18, layout 3) was captured read-only on a
  local copy only; nothing from it is committed. Native Desktop 26.11 import was
  not exercised.

## Implementation Notes

- Enabling a disabled slot remains an unsupported card addition by design.
- A baseline binds the presentation it observed; a later style change needs a
  fresh capture and a new adoption journal after pending plans are settled.
- The `sources.py` package reader has the same SQLite 3.5x `unicase` failure;
  it belongs to T-283 and is not changed here.
- 2026-12-12T19:54:42Z: verification pass
