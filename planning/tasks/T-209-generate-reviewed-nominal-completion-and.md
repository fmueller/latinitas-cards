---
id: T-209-generate-reviewed-nominal-completion-and
title: Generate reviewed nominal completion and recognition cards
status: todo
priority: high
spec_ref: specs/v0.5.1.md#nominal-lexical-forms
dependencies:
    - T-208-parse-confirmed-verb-variants-and-report
    - T-292-report-exhaustive-note-level-skips
    - T-302-refuse-dashes-beside-forms-and-cut-markup
    - T-303-keep-notes-whose-visible-text-a-cut-leaves
updated_at: "2026-12-22T23:45:00Z"
---

# T-209-generate-reviewed-nominal-completion-and Generate reviewed nominal completion and recognition cards

## Description

Deliver FR-1 mixed nominal/verb setup, lexical roles and recipes through approved
role/layout contracts. Own profile routing and card/template consumers after parsing.

## Acceptance

- Setup confirms noun/adjective routing from configured tags or a confirmed field
  in the same note type. Missing/conflicting evidence withholds; no shape-only class.
- Support noun nominative/genitive/gender m/f/n/c, number-correct plural-only roles
  and irregular genitive-plural annotations. Cover īnsula, pars and castra without
  singular mislabeling.
- Support aliēnus/ācer, fortis and fēlīx adjective terminations without invented
  forms, in completion and recognition with German role/gender labels.
- Preview separates nominal/verb eligible, withheld and skipped counts. Preserve
  verb output, identities and ordinals; new layouts use explicit setup/migration.
- A verb-only profile keeps its registry digest, columns, golden bytes and existing
  checkpoint without fresh-import approval, as T-206's approved layout defines.
  Recorded verb decisions stay valid, and enabling nominal cards on an existing verb
  profile keeps its checkpoint.
- Register the nominal layout as a managed layout. A nominal export passes managed
  capture and planning on synthetic data, and existing layouts are still recognized.
- Apply the Meaning settings to nominal cards as the approved contract states.
- In the skip report, a nominal note that is refused as a whole lists every reason to refuse
  it, but no codes about single roles, as the spec says for verbs.

## Verification Notes

Exercise mixed-profile/untagged/conflicting fixtures via setup/preview/generate.
Render both recipes in German/English light/dark and inspect captures. T-216 owns
native ordinal/scheduling evidence. Run mandatory ruff → mypy → pytest chain;
follow full spec compatibility, evidence and permission requirements.

## Implementation Notes
