# Delegated agent review of authored cards

Agents can also review cards that you wrote in the [authored JSONL format](authored-note-import.md).
The rules, the records and the limits are those of [pipeline cards](delegated-review.md): the origin
is `agent-delegated`, never human or automatic, and it is not general linguistic validation. No
command here contacts a model, spends money or changes Anki. You run the agents with your own tools.

`authored validate`, `preview` and `export` without `--delegated` work as before. They check only
the form of the file and ignore every review, objection and mandate.

## From mandate to CSV for one card

Run these commands in the directory of your file. The example uses this `notes.jsonl`:

```json
{"schema_version": 1, "kind": "vocab", "key": "insula", "provenance": {"document": "Kursheft", "section": "1", "reference": "S. 3"}, "status": "include", "language_tag": "de", "lemma": "īnsula", "dictionary_form": "īnsula, īnsulae f.", "meaning": "Insel"}
```

1. Write the scope as `scope.json`. `path` leads from the delegation directory to your file. By
   default that directory is `.latinitas/delegation/` next to the file, so the path starts with
   `../../`. `namespace` must be exactly the value that you give to `--namespace` below. `recipes`
   lists the kinds that you allow: `authored/vocab`, `authored/form` and `authored/qa`.
   `source_name` is only a label for you; nothing is compared with it.

   ```json
   [{
     "input_kind": "authored",
     "source_name": "My course",
     "inventory": {"kind": "authored-file", "namespace": "my-course", "path": "../../notes.jsonl"},
     "recipes": ["authored/vocab"]
   }]
   ```

2. Create the mandate. The command prints the scope and a statement and asks you to confirm it.
   Only the person named in `--commissioned-by` may confirm.

   ```bash
   latinitas-cards delegation create --project "My course" --commissioned-by "Your name" \
     --reference "Message of 24 December" --scope scope.json --input notes.jsonl
   ```

   Keep the `mandate_id` that it prints for the later commands:

   ```bash
   MANDATE="paste the mandate_id here"
   ```

3. List the cards. Each has a `note_id` and a `card_key`, also before its first review.

   ```bash
   latinitas-cards authored preview notes.jsonl --namespace my-course --delegated --json
   ```

4. Save the passages of your source that support the card as `material.json`. A card never supports
   itself, so at least one excerpt is required.

   ```json
   [{"name": "Kursheft, S. 3", "text": "īnsula, īnsulae f. = Insel"}]
   ```

5. Print the input for the first reviewer. Give the reviewer the value of `packet` and nothing else.
   The author's judgments must not reach the reviewer.

   ```bash
   latinitas-cards authored review-request notes.jsonl --namespace my-course \
     --note-id latinitas-v2-93d784d850f14a89b936b47bd8896b577229cb7257cb0181af51229935e2e493 \
     --card-key authored-1:vocab --material material.json --json > request.json
   ```

6. Write the answers of the author and the reviewer into `submission.json`, as shown
   [below](#the-submission-for-this-card), and record them. Each card is decided separately.

   ```bash
   latinitas-cards authored record-delegated notes.jsonl --namespace my-course \
     --mandate "$MANDATE" --submission submission.json --json
   ```

7. Check and export. The preview shows the state, the origin and the mandate of each card.

   ```bash
   latinitas-cards authored preview notes.jsonl --namespace my-course --delegated --json
   mkdir -p delegated-csv
   latinitas-cards authored export notes.jsonl --namespace my-course --delegated \
     --output-dir delegated-csv --deck "Latin::Authored" --json
   ```

   The CSV files contain only accepted cards, each with the tag
   `latinitas::acceptance::agent-delegated`. The filters `--kind`, `--section`, `--reference` and
   `--tag` work as in the plain commands. For the import into Anki, see the
   [import guide](authored-note-import.md#first-import).

## The submission for this card

Replace the two values that start with `COPY` with the values from `request.json`.

```json
[{
  "projection": "COPY packet.projection",
  "excerpts": [{"name": "Kursheft, S. 3", "text": "īnsula, īnsulae f. = Insel"}],
  "author": {
    "agent": {"name": "Author", "model": "example-model/1",
     "configuration_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
     "session_id": "author-1"},
    "judgments": [
      {"assertion_id": "dictionary_form", "verdict": "pass", "reason": "The course book gives the genitive and the gender.",
       "evidence": [{"source": "Kursheft, S. 3", "reference": "S. 3", "version": "1", "text": "īnsula, īnsulae f."}]},
      {"assertion_id": "lemma", "verdict": "pass", "reason": "The course book has this form.",
       "evidence": [{"source": "Kursheft, S. 3", "reference": "S. 3", "version": "1", "text": "īnsula"}]},
      {"assertion_id": "meaning", "verdict": "pass", "reason": "The course book gives this meaning.",
       "evidence": [{"source": "Kursheft, S. 3", "reference": "S. 3", "version": "1", "text": "Insel"}]}
    ],
    "completed_at": "2026-12-24T10:00:00Z"
  },
  "reviews": [{
    "stage": "blind",
    "input_sha256": "COPY input_sha256",
    "agent": {"name": "First reviewer", "model": "example-model/1",
     "configuration_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
     "session_id": "reviewer-1"},
    "judgments": [
      {"assertion_id": "dictionary_form", "verdict": "pass", "reason": "A noun like porta has the genitive in -ae.",
       "evidence": [{"source": "Bennett, New Latin Grammar (1918), section 20", "reference": "Porta", "version": "1918", "text": "portae"},
                    {"source": "Kursheft, S. 3", "reference": "S. 3", "version": "1", "text": "īnsulae f."}]},
      {"assertion_id": "lemma", "verdict": "pass", "reason": "The course book has this form.",
       "evidence": [{"source": "Kursheft, S. 3", "reference": "S. 3", "version": "1", "text": "īnsula"}]},
      {"assertion_id": "meaning", "verdict": "pass", "reason": "The course book gives this meaning.",
       "evidence": [{"source": "Kursheft, S. 3", "reference": "S. 3", "version": "1", "text": "Insel"}]}
    ],
    "completed_at": "2026-12-24T10:10:00Z"
  }],
  "resolutions": [],
  "observations": []
}]
```

`excerpts` repeats `material.json` exactly; other text gives `projection_changed`. The assertions are
the filled content fields of the item. In a quote, `source` is the `name` of an excerpt or of a
reference in the packet. [What a submission contains](delegated-review.md#what-a-submission-contains)
explains every key. If a reviewer objects, follow
[Closing an objection](delegated-review.md#closing-an-objection) with `authored review-request
--stage escalation` and the same `material.json`.

## What your excerpts must show

A packet also contains sections of Bennett's *New Latin Grammar* (1918), about 90 to 125 kB
depending on the kind. They are in English and are not a dictionary. Whatever they do not state,
**your excerpt must show**; otherwise a reviewer has nothing to quote and the card stays withheld.

| Kind | The references cover | Your excerpt must show |
| --- | --- | --- |
| `vocab` | Declensions, pronouns, numerals, prepositions, irregular and defective verbs, how principal parts are formed | The meaning; the genitive and the gender of most nouns of the third declension; the principal parts of a verb that Bennett does not list; and special features of a noun: that it lacks some cases, is not declined, mixes two declensions or is used in one number only, such as *impetus*, *fās*, *vās* and *aes*. Section 56 lists common nouns with only a plural |
| `form` | The same, all regular conjugations, the comparison of adjectives and adverbs, and nouns that lack some cases or mix two declensions | The meaning, the base form, the sentence in `context` if there is one, and that a noun is not declined or is used in one number only, such as *fās* and *aes*. Section 56 lists common nouns with only a plural |
| `qa` | Basic terms of nouns and verbs, such as gender, case, voice, stem and principal parts; the uses of the cases; prepositions; agreement; participles, gerund and supine; tenses of the indicative, and moods in main clauses | The answer to any other question, for example about sounds, word formation, a single form, a subordinate clause, indirect speech or the content of a text |

Section 74 says that many adjectives, for example in *-idus* and *-ālis*, form the comparative with
*magis*. It does not say all, so for a form such as *validior* your excerpt should show it.

Bennett's text has a few [misprinted vowel lengths](delegated-review.md#what-the-references-cover),
for example *vāsorōum* for *vāsōrum* in section 59. Compare an objection about a vowel length with
another place before you start an escalation.

## What ends a review

| Change | Reason in the preview |
| --- | --- |
| The content, `language_tag`, a tag or the provenance of the item | `projection_changed` |
| `status` is `skip`: this is how you refuse a card yourself | `human_refused` |
| `key` or `kind`: this makes a new card, and the old one counts as removed | `independent_review_missing` for the new card; the old one is only in `manual_actions`, if it was exported |
| The mandate was revoked, expired, or covers another file, namespace or kind | `mandate_revoked`, `mandate_expired`, `mandate_scope` |
| The file was moved or copied together with its reviews | `run_mismatch` |
| The item has a tag that starts with `latinitas::acceptance::` or `latinitas::basis::` | `reserved_tag` |

[What the codes mean](delegated-review.md#what-the-codes-mean) explains the other reasons.

If you undo the change, the review counts again, **except after a revocation**: that needs a new
mandate. You can lengthen or widen a mandate that is not revoked with `delegation extend`. A file
with another `schema_version` or an unknown `kind` is refused as a whole (`unsupported_input`), and
so is a review request for a card whose language is not German (`de`) or English (`en`).

A mandate covers only the file at its path. A copy with another name or in another directory is not
covered, even if it has the same labels. A link to the file reaches the same file and reviews. If
you move or copy the delegation directory, its paths lead to the file at the same place next to the
new directory, and later revocations do not reach the copy. Do not export with such a copy: its
mandates may not cover your file, and the manual actions of that export stay for good.

## After a revocation or a change

```bash
latinitas-cards delegation revoke "$MANDATE" --revoked-by "Your name" --reason "Course ended" \
  --input notes.jsonl
latinitas-cards authored preview notes.jsonl --namespace my-course --delegated --json
latinitas-cards authored export notes.jsonl --namespace my-course --delegated \
  --output-dir delegated-csv --deck "Latin::Authored" --json
```

`manual_actions` lists every exported card that no longer has the same accepted version. The export
writes no CSV for it but records the action in a receipt. **Your Anki collection and earlier CSV
files do not change**, so do what `required_action` says by hand.

To reuse unchanged reviews after a revocation, create a new mandate and put its ID into `MANDATE`:

```bash
latinitas-cards delegation reauthorize --input notes.jsonl --namespace my-course --mandate "$MANDATE"
```

Once the current version of a card is accepted again, it is exported again. The old action stays in
the list, because the tool cannot see whether you did it. If you exported after the revocation, as
above, its `reason` is now the list `["acceptance_or_rendering_changed","mandate_revoked"]`: the
mandate was revoked, and another decision than the exported one accepts the card today. It is still
one action for this card.

## Files

Everything is in `notes.jsonl.latinitas-review/`: `decisions/` holds the reviews and `receipts/`
one file per export that changed something. Back up this directory together with
`.latinitas/delegation/`. A missing file can go unnoticed.

An export replaces a CSV only if this file's own earlier export wrote it. Choose a new directory
if `--output-dir` contains other files named `vocab.csv`, `form.csv` or `qa.csv`. Do not choose a
directory among reviews or mandates; the tool refuses those that it recognizes.

If a decision, receipt, mandate or revocation file is damaged, an export that could record a false
manual action is refused and writes nothing. The preview still works. It names the files and lists
cards whose state is unknown under `undetermined`. Restore the files from a backup and **do not
delete them**: that can bring back a revoked card or lose an objection.

**While a receipt is damaged, the manual actions are incomplete.** Only receipts name the exported
cards. `manual_actions` and `undetermined` can then be empty although exported cards were revoked. The
same applies if a file took the place of the review directory, or if the receipts belong to another
directory. The preview says so under `manual_actions_incomplete` and names the files. Restore them, or
move the file and its reviews back, and run the preview again. If the newest receipt is missing, the
tool cannot notice it, so `null` in this field is no proof.

[Damaged or missing files](delegated-review.md#damaged-or-missing-files) explains the codes.
