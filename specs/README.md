# Specs

This repository uses versioned specs under `specs/`.

- `specs/v0.1.0.md` defines the completed first deck-enrichment release:
  assisted deck profiles, stable generated-note identity, principal-part cards, and
  deterministic Anki CSV output.
- `specs/v0.1.1.md` defines the completed import of authored vocabulary,
  form, and question/answer notes through the v0.1.0 identity and export contracts.
- `specs/v0.2.0.md` defines the completed release spec for managed updates,
  evidence-led extraction, calibrated form parsing, and morphology themes.
- `specs/v0.2.1.md` defines the completed release spec for deck-based phrase
  and grammar practice, shared claim decisions, terminology, form translations and
  automatic appearance. v0.2.1 is released.
- `specs/v0.3.0.md` defines the completed release spec; v0.3.0 is released. It adds
  a normalized JSONL corpus model with USFX and plain-text adapters, annotation sidecars, an agent-ready CLI contract, policy-gated sidecar writes and PyPI
  publishing. The loop follows its Fixed Contracts and exclusions without changing
  Anki-facing output or reopening v0.2.x native acceptance gates. The maintainer
  authorized the T-038 release gate after all other v0.3.0 tasks completed; its
  publication evidence is recorded in `docs/release-v0.3.0.md`.
- `specs/v0.4.0.md` defines the completed release spec. It
  adds corpus-first cards from reviewed sidecar annotations, ranked sticky selection, a
  Perseus/EpiDoc TEI adapter, parallel translation import, and German and English
  generated content. See the [corpus workflow](../docs/corpus-first-cards.md) for
  runnable examples and the initial-import/adoption/managed-update boundary.
  Scoped Linux Anki Desktop acceptance and integrated readiness are accepted;
  [the evidence and limits](../docs/release-v0.4.0.md) distinguish their revisions.
  v0.4.0 is released on PyPI and GitHub under the maintainer-authorized T-173
  procedure; publication and artifact-hash evidence are recorded in that guide.
  This status does not relax the Fixed Contracts or activate a future spec.
- `specs/v0.5.0.md` defines the completed release spec. It adds low-review forms and controlled
  phrase practice, the shared library/LLM verification and automatic-acceptance pipeline,
  CLI orchestration, outcome reports, Anki acceptance metadata and morphology presentation.
  Curated grammar rules and mnemonics retain their separate human-approval requirement.
  Its approved Taskrail decomposition is T-184–T-205. The maintainer separately
  accepted qualified readiness and authorized publication through T-205; v0.5.0
  is released on PyPI and GitHub. The [publication record](../docs/release-v0.5.0.md)
  preserves the artifact hashes, interpreter qualification and acceptance limits.
  Publication does not widen linguistic/native acceptance.
- `specs/v0.5.1.md` is the active spec, a deck-workflow follow-up. The maintainer
  approved its planning package and version slot on 2026-11-05 and separately
  authorized Taskrail activation on 2026-12-22.
  It maps eight v0.4.0 user requests to nominal
  lexical cards, cited morphology/calibration, individual review sheets, parsing/skip
  reports, stable checkpoint/review continuity and CLI/profile setup improvements.
  Later requests add meaning presentation, delegated review and approved card additions.
  Tasks T-206–T-217, T-284, T-285, T-287 and T-290–T-316 deliver it. The maintainer approved
  the shared contracts in T-207 on 2026-12-24. In T-291 on 2026-12-27 the maintainer recorded
  calibration as not evaluable and approved the reference for suggestions. None of these
  decisions authorizes publication.
- `specs/v0.5.2.md` is planned and inactive, a small maintenance release between v0.5.1 and v0.5.5. It
  fixes only the seven weaknesses that the v0.5.1 readiness audit left open (T-317–T-323).
- `specs/v0.5.5.md` is planned and inactive, after v0.5.2 and before v0.6.0. It reuses
  that pipeline for corpus sentence functions and constructions, both deck-driven examples
  and reading-driven exercises, and optional syntax presentation. Its required morphology
  matrix completes noun declensions, adjective gender/agreement/comparison and related forms
  alongside verbs through shared recipes, with cited paradigm inventories and independent
  coverage checks. The boundary is controlled generation versus discovery in original passages,
  not single words versus phrases; missing evidence never licenses invented forms.
- `specs/v0.6.0.md` through `specs/v1.0.0.md` remain planned, inactive release specs:
  optional direct Anki integration, reproducible projects, CLI/migration hardening,
  release validation, and the v1 stable contract. v0.6.0 must preserve the v0.5.5 morphology
  matrix, evidence and identities across file/direct Anki and advertised enriched formats,
  with explicit capability/migration gates and no silent nominal-form loss.
  The v0.5.x drafts distinguish agreed
  behavior from proposed technical contracts with unresolved design checkpoints; they are
  not activation or implementation permission.
- `specs/v0.2.1.md` adds short, reviewed combinations of existing deck vocabulary for
  translation and grammatical recognition, without waiting for corpus-first generation.
- The `v0.1.0`, `v0.1.1`, `v0.2.0`, and `v0.2.1` tags record the released deck-first,
  authored-note, managed-update, and reviewed-phrase workflows. Spec transitions are managed through
  Taskrail; v0.2.1 was activated separately after v0.2.0 publication.
- Tracked work in `planning/tasks/` links to its headings via `spec_ref`.

## Reading Order

1. `specs/v0.1.0.md`
2. `specs/v0.1.1.md`
3. `specs/v0.2.0.md`
4. `specs/v0.2.1.md`
5. `specs/v0.3.0.md`
6. `specs/v0.4.0.md`
7. `specs/v0.5.0.md`
8. `specs/v0.5.1.md` (active)
9. `specs/v0.5.2.md`
10. `specs/v0.5.5.md`
11. `specs/v0.6.0.md`
12. `specs/v0.7.0.md`
13. `specs/v0.8.0.md`
14. `specs/v0.9.0.md`
15. `specs/v1.0.0.md`
