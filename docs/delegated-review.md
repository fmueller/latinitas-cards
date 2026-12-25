# Delegated agent review of pipeline cards

You can ask agents to review the cards of a named scope instead of reviewing each one
yourself. The result has its own origin, `agent-delegated`. It is never stored or shown
as a human or automatic decision, and it is not general linguistic validation.

The `delegation` commands, `pipeline review-request` and `pipeline record-delegated` never
contact a model, spend money or change Anki. You run the agents with
your own tools and give their answers to `pipeline record-delegated`. Names, sessions and
mandates are self-asserted: the tool cannot prove them, and it cannot see what else a
reviewer received.

Authored files (`authored ...`) are not supported yet.

## From mandate to CSV

1. Write the scope as a JSON array. `recipes` lists every recipe that you allow.

   ```json
   [{
     "input_kind": "pipeline",
     "source_name": "My deck",
     "inventory": {"kind": "csv-scope", "source_scope": "my-deck"},
     "recipes": ["noun_declension"]
   }]
   ```

   `csv-scope` needs the identity file directly next to the CSV
   (`deck.csv.latinitas.json`) and the same `source_scope`. For an Anki package, use
   `{"kind": "files", "sha256s": ["..."]}` with the digest of each package file. `stream`
   entries are accepted here but cover no card yet.

2. Create the mandate. The command prints the scope and a fixed statement and asks you to
   confirm it. Only the person named in `--commissioned-by` may confirm.

   ```bash
   latinitas-cards delegation create --project "My deck" --commissioned-by "Your name" \
     --reference "Message of 24 December" --scope scope.json --profile pipeline.json
   ```

3. `pipeline preview --run run --json` lists the note ID and card key of each card. Print
   the input for the first reviewer of each card, and give the reviewer the value
   of `packet` and nothing else. The author's judgments must not reach the reviewer.

   ```bash
   latinitas-cards pipeline review-request --run run --note-id NOTE --card-key CARD --json
   ```

4. Collect the answers in a JSON array with one object per card, then record them. The
   command decides each card separately, so one blocked card does not stop the others.

   ```bash
   latinitas-cards pipeline record-delegated --run run --mandate MANDATE \
     --submission submission.json --json
   ```

5. Check and export.

   ```bash
   latinitas-cards pipeline preview --run run --json
   latinitas-cards pipeline export --run run --output cards.csv --json
   ```

   If this run already exported something, also pass `--reconcile-receipt RECEIPT` with the
   batch `receipt_id` of that export. `pipeline run` always exports, even an empty batch;
   its `report.json` contains the ID under `file_export`.

`report.json` and `review.md` of a `pipeline run` show new decisions after
`pipeline stage select --run run --offline`.

## What a submission contains

Each object has these keys:

| Key | Content |
| --- | --- |
| `projection` | Copied unchanged from `packet.projection` |
| `excerpts` | Always `[]` for a pipeline card |
| `author` | `agent`, `judgments`, `completed_at` |
| `reviews` | One `blind` review and, after an objection, one `escalation`; each also has `stage` and the `input_sha256` that `review-request` printed |
| `resolutions` | One entry per open objection, otherwise `[]` |
| `observations` | Tool results. They are stored and never count as support; reports show those of the accepted decision |

`agent` has `name`, `model`, `configuration_sha256` and `session_id`. A session may act in
one role only. Each block has one judgment for every assertion: `assertion_id`, `verdict`
(`pass`, `object` or `uncertain`), `reason` and `evidence`. A `pass` needs at least one
quote, `{source, reference, version, text}`, whose `source` is the name of a source field
or reference in the packet and whose `text` occurs in it exactly.

The author must pass every assertion. `object` and `uncertain` both open an objection.

## Closing an objection

An objection stays open for this wording of the card, whichever record it came from. Two
votes against one do not close it, and neither do new sessions.

`review-request --stage escalation` prints the input for a second reviewer and the digest
of each objection. An objection is closed only if the resolution has `disposition`
`refuted`, quotes evidence, names the second reviewer's session in `confirmed_by_session`,
and contains the `withdrawal` of the reviewer who objected: `session_id`, `withdrawn_at`
and `reason`. Record the earlier reviews again together with the escalation. If the
reviewers still disagree, the card stays withheld.

Refused submissions are stored as well, so an objection in them is not lost. Only a file
with an error of form stores nothing (`submission_invalid`). If a card cannot be written, for
example because the disk is full, its `state` is `not_stored`, the others are stored, and the
command exits with status 1. Record the same file again after you fix the cause.

## Who decides

A human decision comes first, then an automatic one, then a delegated one. If a person
refuses a card with `pipeline review --decision withheld`, delegated review cannot
accept that wording in this run (`human_refused`), also after an upgrade. A new run does
not contain earlier refusals, objections or decisions.

Curated cards always need a person. A card that needs a current CLTK analysis for human
review needs it here too.

Package upgrades keep delegated decisions. A change to the review rules, or to the
criteria or references of a recipe, ends them (`policy_changed`).

## Extending and ending a mandate

```bash
latinitas-cards delegation show --profile pipeline.json
latinitas-cards delegation extend MANDATE --reference "Second message" \
  --expires-at 2027-12-31T00:00:00Z --profile pipeline.json
latinitas-cards delegation revoke MANDATE --revoked-by "Your name" --reason "..." \
  --profile pipeline.json
latinitas-cards delegation reauthorize --run run --mandate NEW_MANDATE
```

An extension replaces the scope or the expiry; what you leave out stays. A revocation ends
the whole chain for good. `reauthorize` reuses unchanged accepted reviews under a new
mandate. A card that you already exported still needs manual work: `pipeline handoff`
lists it, and its note stays out of later exports of this run. Leaving a card out of a CSV
never changes an installed card.

Mandates are stored in `.latinitas/delegation/` next to the profile. `--delegation DIR`
selects another directory for `preview`, `export`, `handoff` and `record-delegated`;
`run`, `resume` and `stage export` always use the default. A copy of the directory does
not receive later revocations, so revoke there too. Back up this directory and the run.

## Exported cards

From the first export with a delegated card on, the run writes export receipts of version
2, in which each card names its mandate or `null`. In `grammar-v1`, the tag
`latinitas::acceptance::agent-delegated` means that agents accepted at least one card of
the note. In `acceptance-1`, the answer panel says that agents reviewed the card on
request, and the tag follows the summary rule described in
[Pipeline export receipts](pipeline-export-handoff.md#opt-in-acceptance-answers).

## Damaged or missing files

A damaged file is not a revocation. If the run would otherwise record a false manual
action, `export`, `run`, `resume` and `stage export` refuse and write neither CSV nor
receipt:

| Code | Cause |
| --- | --- |
| `digest_mismatch` | A decision file of an exported note cannot be read, or the delegated record that a receipt names is missing |
| `delegation_store_damaged` | A mandate or revocation file cannot be read |
| `mandate_missing` | The directory lacks a mandate that this run needs, for example because `--delegation` was left out |
| `mandate_conflict` | A mandate was extended twice, for example after two copies of the directory were merged |

Restore the named file from a backup, or name the right directory. **Do not delete a
damaged file.** That can bring back a revoked card or lose an objection, and the tool
cannot notice it. If mandates of one run are in several directories, copy the files of
both `mandates/` and `revocations/`.

A damaged export receipt also stops exports; `preview` shows this as
`export_receipt_unreadable`. Reviews and refusals can still be recorded.

If only a damaged delegated decision file causes the refusal, a person's acceptance of the
card (`pipeline review`) also lifts it. If an earlier receipt names that delegated
decision, the note then leaves this run for good.

`preview` and `handoff` still work. `handoff` lists cards whose state is unknown under
`undetermined` and gives no manual action for them. If the damaged note was never
exported, only that note waits and the rest is exported. The run report then gives the
reason `note_waits_for_repair` for the note's accepted cards.
