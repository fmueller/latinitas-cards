# Documentation

Start with the [quick start](../README.md#quick-start). The guides below go deeper into one task each.

## Cards from your vocabulary deck

- [Deck settings](deck-settings.md): fields, entry formats, mixed decks, the look of cards
- [Which entries the parser reads](principal-part-parsing.md), and why it skips others
- [Noun and adjective cards](nominal-cards.md)
- [Phrase exercises](reviewed-phrase-inputs.md)
- [Form parsing in context](contextual-form-parsing.md) (experimental)

## Anki: import and updates

- [Reference note type and safe import](reference-note-type.md)
- [CSV export, checkpoints and repeat imports](deterministic-csv-export.md)
- [Several exports of one collection](source-streams.md)
- [Managed updates](managed-capture-and-adoption.md): check each change first, or add missing cards
- [Upgrading to v0.5.1 and going back](upgrade-v0.5.1.md)
- [Notes from versions before v0.1.0](legacy-transition.md)

## Review

- [Claims and review sheets](reviewed-claim-cli.md)
- [Agents review pipeline cards](delegated-review.md)
- [Agents review authored cards](delegated-authored-review.md)

## Cards from other sources

- [Authored notes](authored-note-import.md) and [their note types](authored-note-types.md)
- [Cards from Latin texts](corpus-first-cards.md), with [corpus files](normalized-corpus.md) and
  [annotations](annotation-sidecars.md)
- [Pipeline walkthrough](v0.5.0-workflows.md) and [pipeline reference](grammar-pipeline.md)
- [Pipeline exports and manual steps in Anki](pipeline-export-handoff.md)
- [Curated cards](curated-intake.md)

## Scripts and agents

- [Command reference with JSON output and exit codes](agent-cli-contract.md)
- [Files that managed updates exchange](destination-snapshots-and-file-transport.md)
- [Annotation policy](automation-policy.md)
- [JSON schemas](schemas/) and [example inputs](examples/)

## Releases

- [Changelog](../CHANGELOG.md)
- Release records: [v0.5.1](release-v0.5.1.md), [v0.5.0](release-v0.5.0.md), [v0.4.0](release-v0.4.0.md),
  [v0.3.0](release-v0.3.0.md), [v0.2.1](release-v0.2.1.md), [v0.2.0](release-v0.2.0.md), [v0.1.1](release-v0.1.1.md),
  [v0.1.0](release-readiness.md)

## For maintainers

- [Release runbook](releasing.md), [license audit](license-compatibility-audit.md) and
  [mutation testing](mutation-testing.md)
- [Specs](../specs/README.md) of all versions

All other files in this folder are design decisions, test plans and dated evidence. They describe the state on their
date and are not user guides.
