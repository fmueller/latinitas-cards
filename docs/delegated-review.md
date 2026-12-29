# Delegated agent review of pipeline cards

You can ask agents to review the cards of a named scope instead of reviewing each one
yourself. The result has its own origin, `agent-delegated`. It is never stored or shown
as a human or automatic decision, and it is not general linguistic validation.

The `delegation` commands, `pipeline review-request` and `pipeline record-delegated` never
contact a model, spend money or change Anki. You run the agents with
your own tools and give their answers to `pipeline record-delegated`. Names, sessions and
mandates are self-asserted: the tool cannot prove them, and it cannot see what else a
reviewer received.

For cards in the authored JSONL format, see
[Delegated agent review of authored cards](delegated-authored-review.md).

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
   `{"kind": "files", "sha256s": ["..."]}` with the digest of each package file, or
   `{"kind": "stream", "stream_id": "..."}` for all files that you confirmed for one
   [source stream](source-streams.md). `streams list` shows the ID.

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
| `excerpts` | Always `[]` for a pipeline card; the source excerpts for an [authored card](delegated-authored-review.md) |
| `author` | `agent`, `judgments`, `completed_at` |
| `reviews` | One `blind` review and, after an objection, one `escalation`; each also has `stage` and the `input_sha256` that `review-request` printed |
| `resolutions` | One entry per open objection, otherwise `[]` |
| `observations` | Tool results. They are stored and never count as support; reports show those of the accepted decision |

`agent` has `name`, `model`, `configuration_sha256` and `session_id`. A session may act in
one role only. Each block has one judgment for every assertion: `assertion_id`, `verdict`
(`pass`, `object` or `uncertain`), `reason` and `evidence`. A `pass` needs at least one
quote, `{source, reference, version, text}`, whose `source` is the name of a source field
or reference in the packet and whose `text` occurs in it exactly. `reference` and `version`
are your own words for the place and the edition; the tool stores them and does not check
them.

The reference texts keep the line breaks of their source, so a sentence can run over
several lines. Copy each line break into the quote as `\n`, or quote within one line.
Otherwise the quote does not count and the card is withheld as `evidence_not_in_source`.

`configuration_sha256` is a SHA-256 digest, written as 64 lowercase hexadecimal digits. Use
the digest of the file that holds the agent's prompt and settings. The tool cannot check
what it stands for.

`completed_at` and `withdrawn_at` are UTC times such as `2026-12-24T10:00:00Z`. Fractions of
a second are allowed, another offset is not, and no time may be later than now.

An entry of `observations` has these keys:

| Key | Content |
| --- | --- |
| `assertion_id` | The assertion that the tool looked at |
| `tool` | Name and version of the tool |
| `agrees` | `true` or `false` |
| `text` | What the tool reported |

The author must pass every assertion. `object` and `uncertain` both open an objection.

## Closing an objection

An objection stays open for this wording of the card, whichever record it came from. Two
votes against one do not close it, and neither do new sessions.

`review-request --stage escalation` prints the input for a second reviewer and the digest
of each objection. Record the earlier reviews again together with the escalation, and add
one entry to `resolutions` for every open objection:

| Key | Content |
| --- | --- |
| `objection_sha256` | The digest that the escalation request printed for this objection |
| `disposition` | `refuted`, `sustained` or `unresolved` |
| `evidence` | Quotes in the same form as in a judgment; at least one must occur in the packet |
| `confirmed_by_session` | The session of the second reviewer |
| `withdrawal` | `session_id` of the reviewer who objected, `withdrawn_at` and `reason`; `null` if that reviewer did not withdraw |
| `reason` | Why the objection has this result |

Only `refuted` together with a withdrawal closes an objection. `withdrawn_at` must not be
earlier than the `completed_at` of the block with the objection. If the reviewers still
disagree, the card stays withheld.

`review.md` and `preview --json` list an objection as closed (`closed_objections`) while a
delegated decision that closes it holds. All others stay under `open_objections`, also if a
person or a policy accepted the card. A later objection to the same wording ends the
delegated decision, and then the closed ones are open again.

### Example with a closed objection

This submission is for the card that asks for the accusative singular of *puella*, from a
CSV row `n` whose field `Parts` is `puella — puellae — puellam — puellārum — puellā`. The
first reviewer objected to the stem and later withdrew the objection. Replace the four
values that start with `COPY` with the output of `review-request`.

```json
[{
  "projection": "COPY packet.projection",
  "excerpts": [],
  "author": {
    "agent": {"name": "Author", "model": "example-model/1",
     "configuration_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
     "session_id": "author-1"},
    "judgments": [
      {"assertion_id": "source", "verdict": "pass", "reason": "The field gives the noun and its genitive.",
       "evidence": [{"source": "n/Parts", "reference": "note n", "version": "1", "text": "puella — puellae"}]},
      {"assertion_id": "target", "verdict": "pass", "reason": "The field contains the form.",
       "evidence": [{"source": "n/Parts", "reference": "note n", "version": "1", "text": "puellam"}]},
      {"assertion_id": "stem", "verdict": "pass", "reason": "Nouns like porta have a stem in -ā.",
       "evidence": [{"source": "Bennett, New Latin Grammar (1918), section 20", "reference": "Porta", "version": "1918", "text": "stem, portā-"}]},
      {"assertion_id": "rendered", "verdict": "pass", "reason": "The accusative singular ends in -am.",
       "evidence": [{"source": "Bennett, New Latin Grammar (1918), section 20", "reference": "Porta", "version": "1918", "text": "portam"}]}
    ],
    "completed_at": "2026-12-24T10:00:00Z"
  },
  "reviews": [
    {
      "stage": "blind",
      "input_sha256": "COPY input_sha256 of the blind request",
      "agent": {"name": "First reviewer", "model": "example-model/1",
       "configuration_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
       "session_id": "reviewer-1"},
      "judgments": [
        {"assertion_id": "source", "verdict": "pass", "reason": "The field gives the noun and its genitive.",
         "evidence": [{"source": "n/Parts", "reference": "note n", "version": "1", "text": "puella — puellae"}]},
        {"assertion_id": "target", "verdict": "pass", "reason": "The field contains the form.",
         "evidence": [{"source": "n/Parts", "reference": "note n", "version": "1", "text": "puellam"}]},
        {"assertion_id": "stem", "verdict": "object", "reason": "The field does not show a stem.",
         "evidence": [{"source": "n/Parts", "reference": "note n", "version": "1", "text": "puella — puellae"}]},
        {"assertion_id": "rendered", "verdict": "pass", "reason": "The accusative singular ends in -am.",
         "evidence": [{"source": "Bennett, New Latin Grammar (1918), section 20", "reference": "Porta", "version": "1918", "text": "portam"}]}
      ],
      "completed_at": "2026-12-24T10:10:00Z"
    },
    {
      "stage": "escalation",
      "input_sha256": "COPY input_sha256 of the escalation request",
      "agent": {"name": "Second reviewer", "model": "example-model/1",
       "configuration_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
       "session_id": "reviewer-2"},
      "judgments": [
        {"assertion_id": "source", "verdict": "pass", "reason": "The field gives the noun and its genitive.",
         "evidence": [{"source": "n/Parts", "reference": "note n", "version": "1", "text": "puella — puellae"}]},
        {"assertion_id": "target", "verdict": "pass", "reason": "The field contains the form.",
         "evidence": [{"source": "n/Parts", "reference": "note n", "version": "1", "text": "puellam"}]},
        {"assertion_id": "stem", "verdict": "pass", "reason": "Nouns like porta have a stem in -ā.",
         "evidence": [{"source": "Bennett, New Latin Grammar (1918), section 20", "reference": "Porta", "version": "1918", "text": "stem, portā-"}]},
        {"assertion_id": "rendered", "verdict": "pass", "reason": "The accusative singular ends in -am.",
         "evidence": [{"source": "Bennett, New Latin Grammar (1918), section 20", "reference": "Porta", "version": "1918", "text": "portam"}]}
      ],
      "completed_at": "2026-12-24T10:30:00Z"
    }
  ],
  "resolutions": [{
    "objection_sha256": "COPY objections[0].objection_sha256 of the escalation request",
    "disposition": "refuted",
    "evidence": [{"source": "Bennett, New Latin Grammar (1918), section 20",
                  "reference": "Porta", "version": "1918", "text": "stem, portā-"}],
    "confirmed_by_session": "reviewer-2",
    "withdrawal": {"session_id": "reviewer-1", "withdrawn_at": "2026-12-24T10:40:00Z",
                   "reason": "Section 20 shows the stem of this declension."},
    "reason": "The reference shows the stem that the source field leaves out."
  }],
  "observations": [{
    "assertion_id": "rendered", "tool": "example-analyzer 1.0", "agrees": true,
    "text": "puellam: accusative singular"
  }]
}]
```

**Do not name a submission file as the output of another command.** The commands recognize such a file by its content
and refuse to replace it, but they read only its first 256 KB. If the keys that identify it come later, for example
after a very long text, it is not protected.

Refused submissions are stored as well, so an objection in them is not lost. Only a file
with an error of form stores nothing (`submission_invalid`). If a card cannot be written, for
example because the disk is full, its `state` is `not_stored`, the others are stored, and the
command exits with status 1. Record the same file again after you fix the cause.

## What the codes mean

You see these codes as the `reason` of a card or a manual action, as the `code` of a
warning or of `export_refused`, or at the start of an error. [Damaged or missing files](#damaged-or-missing-files)
explains more. `evidence_not_in_source` is explained under
[What a submission contains](#what-a-submission-contains), and `policy_changed` and
`human_refused` under [Who decides](#who-decides).

| Code | Meaning | Next step |
| --- | --- | --- |
| `independent_review_missing` | No review of this card is recorded yet, or the record has no first review | Print the packet, let a reviewer judge it and record the answers |
| `projection_changed` | The card or its source changed after the review, the submission has other excerpts, or the card no longer exists or could not be read | Undo the change, or correct the excerpts or the input and record again. Otherwise review the new version |
| `run_mismatch` | The reviews belong to another directory, because the run or the authored file was moved or copied | Move everything back. If no export ran yet, not even an empty one, you can review the cards again instead. After an export, starting again needs a new run or, for an authored file, a renamed review directory; both leave the earlier reviews, objections and manual actions behind |
| `mandate_revoked` | The mandate was ended | Create a new mandate and use `delegation reauthorize` |
| `mandate_expired`, `mandate_scope` | The mandate has expired, or it does not cover this card | Lengthen or widen it with `delegation extend` |
| `escalation_missing` | An objection to this wording is open, and the record has no second review. It can also come from a later record | [Close the objection](#closing-an-objection) or correct the card |
| `objection_unresolved` | There is a second review, but an objection is still open. Or `resolutions` has two entries for one objection, or an entry for one that is not open | Give one entry for each objection that the escalation request prints. Only `refuted` with a withdrawal closes it. If the second reviewer objected too, print the escalation request again and use another session |
| `author_not_confident` | The author did not pass every assertion. This is also an objection | Correct the card. If the author was wrong, record new judgments and [close the objection](#closing-an-objection) |
| `same_session` | One session acted in two roles for this card, here or in an earlier record, also a refused one | Repeat all work that this session did in the refused record, in new sessions. If it was author and reviewer there, both need a new one |
| `review_input_mismatch` | A review does not belong to today's packet, for example because another objection was recorded meanwhile. From `review-request --stage escalation`: the card has no open objection | Print the packet again and repeat that review. Without an open objection, record no escalation |
| `incomplete_coverage` | The author or a reviewer did not judge every assertion exactly once | Complete the judgments and record the card again |
| `recorded_withheld` | The record was refused when it was stored, but nothing speaks against it now, for example after a repair | Record the same submission again |
| `human_approval_required` | A curated card | A person must review it |
| `required_cltk_analysis` | A person's review of this card would need a CLTK analysis too, and that analysis is missing, outdated or contradicts the card | Correct the card or repeat the analysis. After a change of the language models, this needs a new run |
| `mandate_extension_invalid` | An extension names another project or person than the mandate that it extends. `delegation extend` never writes this | Restore the delegation directory from before that, or create a new mandate and use `delegation reauthorize` |
| `material_invalid` | An error of `authored review-request`: the excerpts are not a JSON array with at least one `{name, text}`, one is blank, or a name occurs twice or is the name of a reference | Correct the material file |
| `already_authorized` | From `delegation reauthorize`: the card already has an accepted review under this mandate | Nothing |
| `export_receipt_conflict` | An authored file has two newest export receipts, so two histories were mixed | Restore the `receipts` directory from before that |
| `acceptance_or_rendering_changed` | A manual action: the card is no longer the version that you exported. The decision, the wording or the exported fields differ | Do what `required_action` says. An accepted authored card is also exported again. The note of a pipeline card stays out of later exports of this run |
| `review_input_unconfirmed` | A warning of `record-delegated`: the tool cannot rebuild the packet of this review. The record is stored, and its objections count for the wording in the submission | Check that the reviewer saw this wording. If not, print the packet and repeat the review |

The `reason` of a manual action can also be a list, such as
`["acceptance_or_rendering_changed","mandate_revoked"]`. It names today's cause and those that
earlier exports recorded, in alphabetical order. It is still one action for this card. In the
JSON output the list is text, so its quotation marks have backslashes.

## What the references cover

A packet contains the text of every reference for its recipe, taken unchanged from Bennett's
*New Latin Grammar* (1918). Depending on the recipe, they cover the regular declensions and
conjugations, common irregular verbs (not in phrases), the meaning of the cases, and agreement and
government. The texts make a packet large: about 10 to 80 kB for each card.

For the following, your deck needs a field that says it. Otherwise a reviewer has nothing
to quote and the card stays withheld:

| Card | What a source field must show |
| --- | --- |
| Every translation, cloze and phrase card | The meaning of the word. Bennett is not a dictionary, and its translations are in English |
| Nouns | The genitive, and the gender of nouns of the third declension and of exceptions in *-us* of the second, such as *humus*, *vulgus* and names of trees and towns |
| Verbs and participles | The principal parts, including the participle |
| Irregular nouns and adjectives, such as *vīs*, *domus*, *locus*, *alius*, *duo*, *optimus* and Greek names | The form itself and its analysis |
| Nouns used only in one number, or with another meaning in the plural, such as *arma*, *cōpiae* and *castra* | That the noun has this number, and its meaning there |
| *Dō*, *ferō*, *fīō*, *edō*, impersonal verbs such as *licet* and *oportet*, and other defective verbs such as *inquam* | The form itself and its analysis |
| Phrases with an irregular, defective or deponent verb, such as *sum*, *possum*, *eō*, *volō*, *meminī* or *sequor* | The form itself and its analysis; with a predicate noun, also that it stands in the nominative |
| Phrases whose verb takes a genitive or ablative object | That the verb takes this case |
| Recognition cards with a sentence that decides between several readings | The analysis of the form in this sentence. The references cover only the agreement of participles |
| Cloze sentences with other constructions, such as an ablative without a preposition, an accusative of time or destination, an infinitive or a subordinate clause | The sentence, and a rule or analysis that explains the form in it |
| Adjective cards that show a stem line, except those built from a participle | The stem. The default presentation of profile versions 3 and 4 has no stem line |
| Explanations, caveats and role descriptions. Every phrase card has an explanation and role descriptions | The same statement, unless a section makes it |

The text has a few misprinted vowel lengths, for example *fēlīcīs* as the genitive singular
in section 70. Reviewers see only the packet, so compare an objection about a vowel length
with another place in the text before you start an escalation.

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
| `source_stream_unconfirmed` | The source was found in no stream, but mandates cover it only through the named one |
| `stream_incomplete` | A write into the stream was interrupted; run `streams recover` |
| `stream_corrupt` | A `stream.json` cannot be read |
| `mandate_conflict` | A mandate was extended twice, for example after two copies of the directory were merged |

Restore the named file from a backup, or name the right directory. For a lost stream, restore
its directory or add the file to that same stream. **Do not start a new stream instead**: the
mandates do not cover it, and unless you extend them to it first, the next export removes the
exported notes from the run for good.

**Do not delete a damaged file.** That can bring back a revoked card or lose an objection, and
the tool cannot notice it. If mandates of one run are in several directories, copy the files
of both `mandates/` and `revocations/`.

A damaged export receipt also stops exports; `preview` shows this as
`export_receipt_unreadable`. Reviews and refusals can still be recorded.

If only a damaged delegated decision file causes the refusal, a person's acceptance of the
card (`pipeline review`) also lifts it. If an earlier receipt names that delegated
decision, the note then leaves this run for good.

`preview` and `handoff` still work. `handoff` lists cards whose state is unknown under
`undetermined` and gives no manual action for them. If the damaged note was never
exported, only that note waits and the rest is exported. The run report then gives the
reason `note_waits_for_repair` for the note's accepted cards.
