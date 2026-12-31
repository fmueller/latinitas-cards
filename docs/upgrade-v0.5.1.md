# Upgrading to v0.5.1 and going back

v0.5.1 reads the profiles, decisions, checkpoints and pipeline runs of v0.5.0. The way back is
narrower: v0.5.0 refuses some files as soon as v0.5.1 has written to them. Make the copies below
before you use the new version.

The behavior described here was tried with the v0.5.0 package from PyPI and synthetic decks. The
[changelog](../CHANGELOG.md) lists what else changes for your cards.

## Before you upgrade

Copy these files while no command is running:

| Copy | Why |
| --- | --- |
| Your deck profile and pipeline profiles | v0.5.0 refuses a profile that uses a new setting |
| `<source>.claims.json` | v0.5.0 refuses the file after your first new decision or archived entry |
| `<source>.latinitas.json` and `<source>.latinitas-cards.json` | They hold the note IDs and the checkpoint of the last export |
| Every pipeline run directory, with the CSV files it exported | `pipeline resume`, `stage` and `run` write into the run |
| The state files (`--state`) of managed updates, with their snapshots | They belong to the state of your collection at that time |

Also back up your Anki collection before you import anything that the new version generated.
Restoring files on disk does not undo an import.

## What to do after the upgrade

**A deck without pipeline cards** needs nothing. Its decisions and its checkpoint keep counting, and
no approval option is needed. The changelog names the few cases in which an unchanged profile now
gives other cards.

**Human reviews of pipeline cards must be made again**, because `pipeline review` binds a decision to the
program version. The cards are withheld with `binding_mismatch` until then. If the run exported cards
before, `pipeline handoff` lists them. That does not mean that they are wrong.

**[Delegated reviews](delegated-review.md)** are new in v0.5.1. They stay valid when you upgrade
later, unless the new version changes the review rules or the references.

### Pipeline profiles that name an automatic policy

Look at `policy.id` in the pipeline profile. If it is `v050-disabled`, skip this section.

A policy accepts only the exact cards recorded with it, and only for one version of the program. The
three policies of v0.5.0 are still installed, so a profile that names one still loads. Its cards stay
withheld with `stale_evidence`. **The report then advises you to resume or rerun the pipeline. That does
not help here.** Do this instead:

1. Replace `policy.id` and `policy.sha256` in the profile. `policy.version` stays `"1"`.

   | Old `policy.id` | New `policy.id` | New `policy.sha256` |
   | --- | --- | --- |
   | `v050-bounded-de-20261204-noun_declension` | `v051-bounded-de-20261231-noun_declension` | `868b7b7cb2d5971f30e7f55e37427a7d9e1db5d9a2ebe29aaabb3c1043599e32` |
   | `v050-bounded-de-20261204-verb_production` | `v051-bounded-de-20261231-verb_production` | `0c2ff5edd68bc095057e820fd031ba0f976e22c0ebb7cf5830570a1a1f71c20b` |
   | `v050-bounded-de-20261204-adjective_declension` | `v051-bounded-de-20261231-adjective_declension` | `f0bae867562611863a5c45634daa027a8c40b6f30d687fa580fb460b89e5c4ef` |

2. If you saved the changed profile under a new path and it uses the `acceptance-1` layout, confirm the
   installed layout again:

   ```bash
   latinitas-cards pipeline confirm-layout --profile pipeline.json --family grammar --installed
   ```

   This only records that the layout is installed. It does not look into Anki.

3. Start a new run with `pipeline run` and a new `--output` directory. Human and delegated reviews belong to
   their run, so they do not carry over to the new one.

The new policies need the same analyzer packages and language models as the old ones. If a package or model is
missing, `pipeline run` stops and says what it needs. If the models or the settings in the profile differ from
the recorded ones, the cards stay withheld with `stale_evidence` even after the three steps.

A card that the policy does not record is withheld with `unsupported_policy_scope`, or with `stale_evidence` if
it belongs to another recipe. Review such a card yourself or ask agents to.

**A saved `--analysis-config` file from v0.5.0 is refused**, because it names the old program version. Leave
the option out, or create the file again.

## What v0.5.0 does with files from v0.5.1

A refused file is not changed, and v0.5.0 writes no output then.

| File | v0.5.0 |
| --- | --- |
| Deck profile without a new setting, also after `setup --reconfigure` | Works |
| Deck profile after `--terminology user` or `--meaning-front show` | Works |
| Deck profile with `--meaning-front hide`, `--meaning-back disclosure` or `--withheld-analysis` | Refused: `Profile validation failed: presentation: Extra inputs are not permitted` |
| Deck profile with `--usage-notes`, `--compound-pipes` or `--deponent-layouts` | Refused: the same message with `principal_parts.usage_notes`, `principal_parts.compound_pipes` or `principal_parts.deponent_layouts` |
| Deck profile with noun or adjective cards | Refused: the same message with `nominal` |
| Decision file that v0.5.1 only read | Works, and the CSV is the same |
| Decision file with a new decision (version 4) or an archived entry (version 3) | Refused: `unsupported_version: deck claims require version 1` |
| Checkpoint next to the source | Works |
| [Source stream](source-streams.md) | **Ignored without a message.** v0.5.0 reads only the files next to the export, so cards that you rejected only in the stream come back |
| Checkpoint of noun and adjective cards | Ignored; v0.5.0 makes no such cards |
| Pipeline profile that names a `v051-` policy | Refused: `unknown_policy: requested policy tuple is not installed` |
| Pipeline run of v0.5.0 that v0.5.1 only read | Works, and its human reviews count again |
| Pipeline run that v0.5.1 resumed or started | Its cards are withheld with `binding_mismatch` |
| Pipeline run that exported a card with a delegated review | `pipeline export` and `pipeline handoff` stop with `validation errors for ExportReceipt` |
| State file of managed updates | Works if the note type has the published look. A state with cards that v0.5.1 added was not tried |
| Managed updates of a note type with your own CSS or card backs, or with backs that hide the meaning | Refused: `unknown schema/template/style layout` |
| Managed updates of noun and adjective notes | Refused, because v0.5.0 does not know their note type. This follows from its code; it was not tried |
| Managed updates of notes from an `.apkg` or `.colpkg` source | Refused: `missing text evidence` |
| Managed plan that can add cards | Refused; it asks for a new approval |

## Going back to v0.5.0

1. **If you have no copy of your profile, turn the new settings off while v0.5.1 is still installed.** This
   gives a profile that v0.5.0 reads:

   ```bash
   latinitas-cards setup --input source.csv --profile profile.json --reconfigure \
     --meaning-front show --meaning-back inline --withheld-analysis placeholders \
     --no-usage-notes --no-compound-pipes --no-deponent-layouts --no-nominal \
     --non-interactive --confirm
   ```

2. If a plan for a managed update is still open, finish it with `managed observe` or `managed reconcile`. Keep the
   current state file: an older copy no longer matches the collection after an import.
3. Install the old version, for example with `uv tool install latinitas-cards==0.5.0`, and put the copy of
   your profile back.
4. Restore the copy of `<source>.claims.json`. **Do not just delete the refused file:** then no decision
   counts, and rejected cards come back with the next export.
5. Make every decision that is newer than the copy again, above all your rejections. If you used a source
   stream, this includes the decisions stored there.
6. For pipeline cards, put the old `policy.id` and `policy.sha256` back, and use the copied run directory at its
   old path. For a policy, start a new run.
7. Compare the next CSV with your last export before you import it.

Your notes in Anki are not changed by any of these steps. If you replaced card backs or added cards with
v0.5.1, they stay in the collection. To undo that too, restore the backup of the collection; this also
removes every review since then. Then restore the copy of the managed state file that belongs to that backup.
