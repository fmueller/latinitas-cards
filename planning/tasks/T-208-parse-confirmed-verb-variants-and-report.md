---
id: T-208-parse-confirmed-verb-variants-and-report
title: Parse confirmed verb variants and report exhaustive skips
status: todo
priority: high
spec_ref: specs/v0.5.1.md#verb-parsing-and-skip-reports
dependencies:
    - T-207-approve-deck-workflow-contract-and-calibration
    - T-285-record-explicitly-delegated-agent-card-review
    - T-300-accept-notes-whose-meaning-is-only-spaces
updated_at: "2026-12-22T23:45:00Z"
---

# T-208-parse-confirmed-verb-variants-and-report Parse confirmed verb variants and report exhaustive skips

## Description

Deliver FR-4 parsing by extending source_extraction, principal_parts and the verb
filter in generation.py, not growing cli.py. Own extraction consumers before nominal
routing. T-292 owns the exhaustive reports. Stop when all eight cases and the
exclusions behave as specified in `preview` and `generate`.

## Acceptance

- Confirm normalization in both lexical and principal-parts fields for trailing
  HTML, parenthesized usage, + Dat./+ Abl./+ AcI, mit Akk. and X = Y lines. Preserve raw
  evidence and rule/fragment provenance. Meaningful (Perf.), coeptum (in|ceptum),
  number/gender and actual alternatives must not be stripped indiscriminately.
- Compound pipes use a separate option from pipe_alternatives, remain displayed
  and are ignored in the lexical comparison value, never split into objects.
  A pipe alone never causes multi_object_source or not_a_verb_entry.
- With the new normalization confirmed, a lone `-` means absent. In every profile it is
  never an acceptable claim, prompt or answer; unchanged profiles otherwise keep their
  text, as the spec's `-` rule describes. placēre's
  perfect cards stay eligible and show both alternatives.
- ab|sūmere, re|ferre, ad|esse, esse (est - sunt), timēre, placēre, dīcere (PPP)
  and iubēre (infinitive) generate cards without any source-note edits, under
  confirmed profiles and applicable recorded review. Cover both recipes and assert
  dīcere PPP/iubēre infinitive eligibility/output. Ignore annotations for parsing
  but retain source fields/provenance, verified before/after; no cleaned substitutes.
  Use the reconstructed rows in the spec's FR-4 table and say in the fixture that they
  are reconstructed. Preserve existing macron/identity policy and review gates.
- Turn on the normalization and compound-pipe options the way T-206's approved contract
  defines, through public `setup`. Reconfiguring keeps saved values unless changed.
- Enabling these options keeps unaffected claim decisions valid and existing verb
  checkpoints usable.
- Reviewed loquī/loquor/locūtus sum and audēre/audeō/ausus sum generate cards with
  German deponent/semi-deponent role labels. Cover gaudēre/gaudeō/gāvīsus sum
  (+ Abl.) and retain actual evidence; never invent active forms or infer PPP
  from three-part count. Preserve mixed placuī / placitus sum perfect alternatives.
- Assert expected parsed roles, preserved alternatives and usage separation for
  timēre/placēre appended text, esse usage hints, NBSP, absent roles and in|cipere
  with parenthesized in|ceptum, even if later linguistic eligibility is withheld.
  For the required reviewed timēre/placēre fixtures, card generation is mandatory;
  skip diagnostics cannot satisfy acceptance. Ambiguous negative controls still
  fail closed with a specific reason naming the fragment.
- Reject ambiguous boundaries/conflicting pipe policies. Keep decet/oportet/āiō/
  ōdisse fixtures excluded with the codes the spec lists; keep empty certiōrem facere/necesse
  (est) at missing_principal_parts and mis-tagged dīligentia/prae|ceptum non-verbal.
  Preserve old-profile output, fourth-role review and source checksums.

## Verification Notes

Use contrasting fixtures via preview/generate, compare source checksums and
unchanged-profile goldens; assert card output/labels and comparison values,
not just absence of crashes. T-216 owns native display acceptance. Run uv run ruff check → uv run mypy → uv run pytest -v;
restart the full chain after failure. Follow all spec compatibility/permission rules.

## Implementation Notes
