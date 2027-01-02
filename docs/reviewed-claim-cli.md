# Offline reviewed claims and card checks

`claims` reviews individual linguistic claims, not reviewer authentication,
source identity, export approval, scheduling migration, or managed destination
approval. No command accepts every open claim automatically. The shared contract
covers principal-part recipes, contextual form parsing, and versioned
[phrase lexical/pattern inputs](reviewed-phrase-inputs.md) via `--phrase-input` on
`claims list` and `claims record`. Generated phrase exercises use `--selections`
and `--recipes` on `list`, `record` and read-only `inspect --check`; their combination
and rendered-answer attestations live beside the recipe plan, not the lexical input.
Phrase CSV export and managed destination handoffs are documented separately;
linguistic review does not approve destination writes.

## List and record

For principal parts, use an already confirmed profile and source identity scope:

```sh
uv run latinitas-cards claims list source.csv --profile profile.json --json
uv run latinitas-cards claims record source.csv --profile profile.json \
  --fingerprint '<one fingerprint from list>' --status accepted \
  --reviewer 'Latin reviewer' --reason 'Individually checked this role'
```

The scope of a CSV is in the identity file `source.csv.latinitas.json`. If that file is lost, `list` and
`inspect` show no claims and report `source_scope_unconfirmed` under `diagnostics`, and the other commands
stop with the same code. Restore the file, or copy it there after every export if you keep it elsewhere. A new
approval with `generate --approve-scope` gives every card a new ID, and your earlier decisions no longer
count.

For contextual parsing, omit `--profile`: the JSON source contains its profile.
The same commands accept `withheld`. Text is the default; `--json` emits JSON
including item-indexed diagnostics and uses a nonzero exit for rejection.
`list` includes accepted, withheld and open claims, not just accepted content.
`review_status` distinguishes `open`, `accepted` and explicit `withheld` decisions;
`status` is the knowledge gate, which remains withheld until a fresh acceptance.
Principal-part claims are shared by both enabled recipes; their underlying
identity and role are independent of recipe slots.

An agent may submit an explicit JSON array using `--batch decisions.json`:

```json
[
  {
    "fingerprint": "<exact current fingerprint>",
    "status": "accepted",
    "reviewer": "Latin reviewer",
    "reason": "Checked this particular claim against the context"
  }
]
```

Every item is validated before a single atomic sidecar replacement. Invalid,
stale or conflicting items reject the entire batch and leave the sidecar bytes
unchanged. Opposed decisions on the same claim and conflicting accepted values
for a feature are rejected. Repeating the same decision is idempotent. A decision with
another reviewer or reason for the same value is a conflict. An accepted `value` with new
evidence replaces the earlier decision, also after a rejection and also when the value
itself stays the same. File locks
serialize writers; inspection and listing acquire no locks and write nothing.

Decisions live in `<source>.claims.json`, a human-readable sidecar. A phrase or form-parsing file has
version 1. **A deck file gets version 4 with your first new decision, and v0.5.0 cannot read it from then on.**
Until then it keeps version 1, or gets version 3 when you archive entries, which v0.5.0 cannot read either.
Reading never changes a file.
If the source belongs to a [source stream](source-streams.md), all deck commands use the
`claims.json` of that stream instead, so decisions survive a renamed export.
Principal-part preview/export and form-parsing preview/export load it automatically.
Do not treat it as destination state or put it in a managed approval file.
Stale/unmatched decisions are reported and ignored. They stay in the file and do not block
other decisions, but you cannot record a decision for a fingerprint that is no longer current.
A stale entry counts again when the earlier setting or note returns, for example after you
remove a tag filter.

**Without a source stream, nothing reports a lost decision file.** The commands then treat every claim as open, and
the cards that you rejected come back with the next export. Back up `<source>.claims.json`, or use a source stream,
which stops with `review_state_lost` if its decision file is gone.

**You can insert, remove and sort the rows of a CSV deck.** Each new decision records its note, role and kind,
and it keeps counting while the note keeps its ID and its text. Without an ID column, the identity file
`<source>.latinitas.json` recognizes an unchanged row. A decision never moves to another note: if the ID or the
identity file is lost, if an ID now belongs to other text, or if the note is gone, the decision is stale, and the
message says so. Export a new review sheet after you move rows, because an old sheet names the old rows.

Decisions on an Anki package do not depend on the order of its notes, but on their numeric Anki note IDs. If a
later package gives the same notes other IDs, the decisions are stale and you have to decide again.

Decisions from v0.5.0 do not record their note. They are stale while their row is not where it was. Put
the rows back in their old order, or decide again; the new decision then moves with its note. Decide again after
you have moved the rows: repeating an old decision that still counts changes nothing in the file. If you later
restore the old order, the old entry counts again too, and a rejection wins over an acceptance. If the two entries
accept different texts of your own, they cancel each other: neither counts until you record one of them again.

A decision on a noun or adjective also becomes stale if a newer version gives its form another
role. No setting brings it back; [decide on the new claim](nominal-cards.md#the-cards) instead.
A stale rejection does not count, so its cards can return. Deck, phrase and form-parsing
commands that report stale entries therefore count stale rejections separately
(`stale_rejections` in JSON).

Two entries can match one principal-part claim, for example after you merge decision
files by hand. A rejection then wins over an acceptance, and two
acceptances with different values both stop counting. Recording a new value replaces
all of them. For form-parsing claims a rejection wins too, also over or from a decision in
the input; see [When decisions disagree](contextual-form-parsing.md#when-decisions-disagree).
Two entries for one phrase claim still cancel each other.

## Review a deck in a spreadsheet

Write the open claims of a deck to a CSV file, fill in your decisions and import it:

```sh
uv run latinitas-cards claims export-review source.csv --profile profile.json --out review.csv
uv run latinitas-cards claims import-review source.csv --profile profile.json --sheet review.csv
```

Each row shows one claim with the text of its source note. The proposed role comes from the
position of the form, not from its spelling. **Reject a supine or a future participle such as
`futūrus` in a `perfect_passive_participle` row**: if you accept it, it gets PPP cards. Fill in only
the last three columns:

| Column | What to enter |
| --- | --- |
| `decision` | `accept`, `reject`, or nothing to leave the claim open |
| `reviewer` | Your name, required with a decision |
| `reason` | Optional; without one, a standard reason is stored |

A claim with `no` under `acceptable` has no supported proposal, such as most splits, explanations and
all translations; see [Suggested splits and explanations](#suggested-splits-and-explanations) for the
others. You can reject it. Unless the form is
`-` or unresolved in the source, you can also accept a value of your own with
[`claims record`](#authored-corrections). `--all` also exports claims that
already have a decision. A role that waits for a decision on a changed form is exported with the
status `rejected_before_separation`. `--out` needs a new file name, so it never replaces a sheet
with your decisions, the source or a state file.

The import records all decisions or none. It checks every row, also those without a decision, and
names each problem with the line on which the row starts:

| Code | Meaning |
| --- | --- |
| `sheet_columns` | The file is not UTF-8, or the header or the number of cells in a row is wrong |
| `sheet_version` | The `schema` cell is not `latinitas-claim-review/1` |
| `stale_or_unknown_fingerprint` | The claim has changed or does not exist; delete the row or export again |
| `bound_cell_changed` | An exported cell was edited; only `status` may differ |
| `duplicate_row` | An earlier row already names this claim |
| `invalid_verdict` | `decision` is neither `accept` nor `reject` |
| `not_acceptable` | `accept` for a claim without a supported proposal |
| `missing_reviewer` | A decision without a reviewer |
| `conflict` | A different decision, reviewer or reason is already recorded |

You can delete rows, change their order and import the same sheet again; that changes nothing.
The file may use commas, semicolons or tabs. A cell that a spreadsheet could read as a formula
starts with `'`. Import the file as UTF-8 with commas: a program that splits at semicolons instead
cuts cells apart, and this protection then no longer holds.

## Suggested splits and explanations

For regular verbs like `laudāre`, the review sheet suggests how three forms are split and explains the
parts. **A suggestion is not an acceptance.** Nothing appears on a card until you accept its row.

| Form | Suggested split | Suggested explanation (English profile) |
| --- | --- | --- |
| `laudāre` | `laudā- \| -re` | laudā- is the present stem, -re the infinitive ending. |
| `laudō` | none | none |
| `laudāvī` | `laudā- \| -v- \| -ī` | laudā- is the stem, -v- marks the perfect, -ī is the first person singular ending. |
| `laudātum` | `laudā- \| -t- \| -um` | laudā- is the stem, -t- forms the participle, -um is the neuter singular ending. |

The explanations are in the language of the profile, German or English. In other languages you get
only the splits.

**Where they come from.** *A Latin Dictionary* by Lewis and Short says that the verb is regular and
transitive; the package contains a table of 1,185 such verbs. Bennett's *New Latin Grammar* says how the forms
are built. The `evidence` cell names the dictionary entry and the sections of the grammar, and
`claims list` with `--json` also shows the links and versions. No Latin expert has checked the suggestions
or the wording of the explanations.

**What to check before you accept a row:**

1. The dictionary entry is the verb you mean. Two verbs can share a spelling, such as `parāre` (to prepare)
   and another `parāre` (to make equal). `evidence` shows only the headword and the entry number, so look the
   word up in an online edition of Lewis and Short if you are not sure.
2. The long marks before the ending are right. `evidence` names each vowel under "Length not checked" if
   the dictionary does not mark its length, or marks it as both long and short.
3. The fourth form really is a perfect passive participle here, not a supine. The dictionary table does not
   prove this.

Then import the sheet and export the cards again:

```sh
uv run latinitas-cards claims import-review source.csv --profile profile.json --sheet review.csv
uv run latinitas-cards generate --input source.csv --profile profile.json --output cards.csv
```

Import `cards.csv` into Anki afterwards, as after every change of the cards. The split and the explanation of
the fourth form appear only if you also accept its `label` row, because that form makes no cards before.
You can accept a split and reject its explanation, or the other way round.

**Verbs without a suggestion.** `claims export-review` names each verb whose splits and explanations are still
open, with the reason and its code. The normal output lists the first 20, `--json` all of them. Notes that
make no cards at all are not listed; `generate` names them. Nouns and adjectives get no suggestions.

| `code` | Reason |
| --- | --- |
| `irregular` | Bennett §120 lists the verb among those with special forms, such as `domāre` |
| `other_pattern` | Another conjugation, such as `monēre`, a form that does not belong to the others, or a character other than letters with long and short marks |
| `deponent` | A deponent or semi-deponent verb |
| `long_marks_missing` | An ending has no long marks, as in `laudavi` instead of `laudāvī`. Check the vowels before it too, as in `dōnāre` |
| `long_marks_contradict` | A long mark is where none belongs, the forms mark the same vowel differently, or the dictionary marks another length. **The dictionary can be wrong**; see below |
| `missing_form`, `alternatives` | A form is missing, or one part has several forms |
| `not_in_table` | **The table does not mark the verb as transitive and regular**, such as `ambulāre`. The verb can still be both, because the table leaves out entries that are written differently or share their spelling, such as `levāre` |
| `profile_roles` | The profile does not have infinitive, present, perfect and perfect passive participle |
| `explanation_language` | The profile is in neither German nor English, so only splits are suggested |
| `earlier_decision` | A decision of yours that no longer counts seems to be about this verb, so some or all of its open claims have no suggestion |
| `reference_unavailable` | The table or the grammar in the installed package is missing or damaged; see [below](#a-damaged-reference) |

Translations are never suggested, because the references contain no translations of single Latin
forms. [Write your own](#principal-part-translations).

**You need not change a correct deck.** The dictionary and its digital text contain mistakes. The table has
`sēro` ("to bolt") for `serāre`, for example, although the same dictionary writes `obsĕro` and `rĕ-sĕro`. If you
are sure of your long marks, keep them and [record your own split](#authored-corrections).

**Your own decisions come first.** If you have already accepted or rejected something for a split or an
explanation, there is no suggestion in its place, and your decision keeps its effect. To use your own text instead
of a suggestion, record it with [`--value` and `--evidence`](#authored-corrections).

A sheet that you exported before the suggestions existed can still be imported. If you have decided on a
suggestion in the meantime, the import refuses the old sheet and names the row: delete that row, or export a new
sheet. `claims record` needs a fingerprint that `claims list` shows now. In rare cases, such as after going back
to an older version of the package, the file holds a decision on a suggestion and another one on the same split
without it. If a new decision would not count because of that, `claims record` refuses it: archive the entry that
[`claims archive-stale`](#stale-and-duplicate-entries) lists, then decide again.

**When a reference changes.** A new version of the package can correct an entry of the table, a cited section of
the grammar or a text. Only the decisions on suggestions that this changes become stale, also rejections and
your own text in place of such a suggestion. `claims inspect --check` then fails. A suggestion that you had
accepted is open again. One that you had rejected or replaced by your own text is open without a proposal until
you decide again or archive the old entry. Your own text in an entry from v0.5.0, or in one whose note is gone,
can only be matched by its words: if it contains a form or the stem of a verb, the whole verb gets no suggestions
until you archive it. A decision that only the tag filter or the word class hides holds nothing back.
To solve this:

1. List the old entries with `claims archive-stale source.csv --profile profile.json`. Archive the acceptances
   with `--all` and each rejection with `--entry`. While a stale rejection remains, `claims inspect --check` still
   fails. Text that you wrote yourself stays in the decision file. The text of a suggestion that you accepted was
   never stored there, so copy it from the card or from the old sheet first if you want to keep it.
2. Export a new sheet with `claims export-review` and decide on the open rows, or record your own text again.
3. Export the cards again.

**When you change the text of a note**, its decisions become stale too, as before. A split or an explanation that
you rejected is not suggested again: its row in the sheet is open without a proposal, and `claims export-review`
reports the verb as `earlier_decision`. The same holds for a claim with your own stale text. Decide on the open
row, or archive the old entry with `--entry` to get the suggestion. An old entry from v0.5.0 does not record its
claim, so a suggestion can still appear for a split that you rejected with that version.

### A damaged reference

If the table or the grammar in the installed package is missing or damaged, the program cannot tell which
decisions are about suggestions. They look stale and their text is missing on the cards. `generate`,
`claims inspect --check`, `claims export-review` and `claims archive-stale` then name the cause. Do this:

1. **Archive nothing.** `claims archive-stale` still lists the entries, but refuses to archive any.
2. Reinstall the package. Your decisions on suggestions then count again.
3. Export the cards again.

In a deck without a verb that the reference could support, you can still archive as usual.

## Stale and duplicate entries

`claims archive-stale source.csv --profile profile.json` lists the entries of a deck file that
match no current claim, and those that share a claim with another entry. Messages about stale or
ignored entries show the same digest. Nothing changes until you choose:

- `--all` archives every stale acceptance, **also one that would count again if an earlier setting or
  note returned**, for example after you turn `compound_pipes` off. Run the command without `--all`
  first to see them. Stale rejections stay, because they withhold their cards again if the earlier
  note or setting returns, and so do duplicates. If a newer version labels a
  note differently or skips it, its old rejections cannot count again; `preview` names the relabelled ones.
- `--entry DIGEST` archives one listed entry, also a rejection or a duplicate. You can repeat it, but
  one entry of each claim must stay. If you merged decision files by hand, two acceptances can
  cancel each other. If you archived only one, the other would count, also over an accepted suggestion or a
  rejection from before you changed a parsing setting. If a suggestion is involved, the command refuses that and
  names the entries to archive together. For two texts of your own without a suggestion, only the `note` of the
  entry warns you, so check the claim with `claims list` afterwards.

**An archived entry never counts again**, even if its exact text returns. Another profile of the
same source may still need it. It stays in the file under `archived`, and v0.5.0 cannot read the file
from then on. The replaced file is kept as `<source>.claims.json.<sha256>.json`.

For an entry that records its claim, the list gives the note (`identity`), `role` and `kind`, the row at
that time (`recorded_row`) and where the note is now (`location`). `location` can be set although your source-tag
filter or word classes leave the note out, because this command ignores them. It is null if the note makes no
claims even then, for example because its text cannot be read. `note` says why the entry is stale.

The command reads every note of the note type as a verb, as a noun and as an adjective, whatever the
source-tag filter and the word classes say and also if nominal cards are off. It therefore does not list
a decision that only one of these hides, although other commands call it stale. No other setting is
undone: an acceptance that a changed parsing setting, language or note type hides is listed. An
acceptance that v0.5.0 recorded under another tag filter can be listed too.

The command refuses to list or archive anything while the source scope or the identity of a row is
unconfirmed, or while a note has an invalid tag or no ID. It names such notes, so you can repair them. It
also archives nothing if the deck or its profile changes while it runs. With `--json`, the list also goes
to standard error before anything is written. Phrase, form-parsing and corpus files have no archive.

## Corpus annotation review (version 2)

Select corpus mode with `--annotations`; do not combine it with deck profiles,
phrase inputs/selections/recipes, or rendered artifacts:

```sh
uv run latinitas-cards claims list corpus.jsonl --annotations annotations.jsonl --json
uv run latinitas-cards claims record corpus.jsonl --annotations annotations.jsonl \
  --fingerprint '<one current fingerprint>' --status accepted \
  --reviewer 'Latin reviewer' --reason 'Checked this annotation in context'
uv run latinitas-cards claims inspect corpus.jsonl --annotations annotations.jsonl --check --json
```

Only current, non-superseded, non-retracted annotations are claims. Segmentation,
morphology, translation and correction each require their own explicit decision;
missing decisions remain `open` and withheld. Confidence never implies acceptance.
There is no `--policy` or approve-all option. `--batch` uses the individual decision
array shown above, with no authored fields. `--value`, `--evidence` and
`--selected-sense` exit 3 in corpus mode; those keys in a batch reject the whole
batch with exit 1, even when null. A correction is reviewed as a proposal, never
as an edit to the source.

Corpus decisions live at `<corpus>.claims.json`, with shape
`{"version": 2, "decisions": [...]}` (no `format`). Each entry retains the v1
decision fields and adds `binding: {kind: "corpus", corpus_id, passage_id,
passage_hash, annotation_id, layer}`, copied from the annotation. Both
`base_fingerprint` and `decision.claim_fingerprint` hold the unprefixed SHA-256
hex digest of canonical JSON of `{annotation_id, layer, value, anchor, producer}`:
sorted keys, literal Unicode, compact `,`/`:` separators and no NaN.

Decisions must match both the current fingerprint and copied binding. Editing a
passage hides its stale annotations from the claim list; inspection reports their
decisions as `stale`, and `--check` exits 1. Other passages retain their decisions.
Unknown, stale, invalid or conflicting batch items reject the entire write.
Recording takes the persistent blocking `<corpus>.claims.json.lock`, validates
everything, then atomically replaces the decision file. Identical retries are
idempotent. In corpus files, stale/unmatched decisions must be resolved before further recording.

Deck commands reject version 2 and corpus mode rejects versions 1, 3 and 4 with
`unsupported_version`. Claims keeps its legacy JSON
objects and diagnostics, not a `CliResult` envelope. Unreadable or malformed
inputs and invalid batches exit 1; Click usage errors exit 2.

Join these decisions into read-only corpus views explicitly:

```sh
uv run latinitas-cards corpus show corpus.jsonl --annotations annotations.jsonl \
  --claims corpus.jsonl.claims.json --json
uv run latinitas-cards annotations inspect annotations.jsonl --corpus corpus.jsonl \
  --claims corpus.jsonl.claims.json --json
uv run latinitas-cards corpus validate corpus.jsonl --annotations annotations.jsonl \
  --claims corpus.jsonl.claims.json --json
```

Show and inspect add `review_status` (`open`, `accepted`, `withheld`). Current
withheld proposals remain visible; stale annotations are omitted from show.
No matching live decision means `open`, never automatic acceptance. Validation
reports stale decisions with their fingerprint as `ref` and exits 1; inspect
uses warnings unless `--check` is given. Corpus show/validate require
`--annotations` when `--claims` is supplied (exit 2 `usage_error`). Inspect uses
its positional annotation sidecar, not an `--annotations` option.
These readers emit a single `CliResult` envelope under `--json`: an explicit
missing/unreadable claims file exits 3 `unreadable`, and v1 or higher versions
exit 3 `unsupported_version`. They leave input bytes and mtimes unchanged,
create/take no locks, and never record decisions. Planning/apply safety and
legacy deck workflows are unchanged.

## Authored corrections

An item can add `value` and an `evidence` array containing `source`, `reference`,
`version`, and `text`. These create a new reviewer-authored claim/fingerprint and
review it individually; they do not mutate the proposal's provenance. A reviewed
new claim may replace a previously reviewed proposal. Single-item recording uses
`--value '...' --evidence evidence.json`. Unsupported placeholders for missing
splits, explanations or contextual features cannot themselves be accepted;
author a value with evidence instead.

Canonical role labels must match the confirmed profile. Change a wrong PPP/supine
profile explicitly rather than changing slot identity through free text. Missing
forms stay missing, and unresolved source alternatives require separate source
correction; authoring an explanation cannot supply or select a source form.

Fingerprints bind form, context, alternatives, evidence, extraction and the
linguistic profile. The `morphology` and `presentation` settings are excluded.
Principal-part decisions also survive changes of recipes, source-tag filter,
`pipe_alternatives` and `trailing_poet_hint` that leave the claimed form unchanged, and
new decisions survive another generated note type, deck or tags. The settings guide lists the
[limits for v0.5.0 decisions](deck-settings.md#which-decisions-stay-valid). `claims record` accepts every
fingerprint under which such a claim is current. Note identities and frozen slot ordinals do not change with decisions.
Withheld/missing linguistic values never become asserted card content. Existing
source-role and export/checkpoint gates remain in force.

## Verb classes

With `deponent_layouts` on, a three-part entry such as `loquī, loquor, locūtus sum` has one
more `label` claim. Its `feature` is `verb_class`, and its value is `deponent` or
`semi_deponent`. Accept it to release the three roles. If the proposal is wrong, reject it, or
record the other value with `--value` and `--evidence`; no other value is allowed.

## Nouns and adjectives

Notes with [nominal cards](nominal-cards.md) have the same four kinds of claims for each role, with roles
such as `genitive_singular` or `masculine_feminine` as `feature`. Their cards need no acceptance; a
rejected `label` withholds the role. The value of a `label` is always its own role.

## Forms that a parsing setting changed

`review_status` can be `rejected_before_separation`: you rejected the form this role had before
a parsing setting changed it. The role stays withheld until you record a decision on the
current form. The old entry is not stale and stays in the file.

`-` marks an absent form and cannot be accepted. An acceptance recorded by an earlier version
is ignored with the diagnostic `absent_form`; it does not block other decisions.

## Principal-part translations

`claims list source.csv --profile profile.json --json` includes an open
`translation` claim for each present form/role. There is no automatic translation
or acceptance. Supply a form-appropriate value in the profile's language (German or
English), its evidence, and an
explicit selected sense using the same individual review route:

```sh
uv run latinitas-cards claims record source.csv --profile profile.json \
  --fingerprint '<translation fingerprint>' --status accepted \
  --value 'ich habe geliebt' --selected-sense 'love' \
  --evidence evidence.json --reviewer 'Latin reviewer' \
  --reason 'Checked amāvī, perfect first singular, selected love sense'
```

Batch items use `"selected_sense": "love"` alongside `value` and `evidence`.
Use a stable, explicit sense name and describe the selected meaning in the
evidence, especially for a multi-sense meaning field. Each role is reviewed
separately; a lemma gloss is not a translation of every form. Deponents need
active-meaning translations (e.g. `locūtus sum` → `ich habe gesprochen`), not a
passive translation inferred from spelling. Defective/irregular forms receive no
automatic support. Ambiguous source alternatives cannot be resolved by authoring
a translation. Missing roles stay absent. An accepted fourth-form translation
does not confirm PPP versus supine: its canonical role label still needs review.

Accepted translations appear for the tested form and in the four-role comparison
on answers in both principal-part recipes. They are never added to fronts.
The existing optional source meaning/gloss on prompts is unchanged. Withheld or
open translations show no value. Grammatical terminology does not translate this
content: it is in the profile's language, German or English. Profiles with other
language tags reject authored form translations. Because the profile's `language_tag`
binds every claim, switching a profile from German to English makes these decisions
stale; English cards need their own accepted English translations.

Form, role/profile, source meaning, selected sense, translation and evidence bind
review. Source meaning edits invalidate translation decisions, not independent
label/split/explanation decisions. Correcting a translation or sense requires a
new individual decision against its current fingerprint; editing sidecar content
without renewing review fails check. Inspection exposes selected sense, language,
evidence and review status. Exported answers retain that provenance.

Identities and slots do not change. Changed answers require new managed payload
review, independently of linguistic acceptance. Current-schema retained principal-part,
parsing and phrase prompt/answer changes can use separately approved managed CSV
handoffs. Initial creation, retirement/reactivation and template/CSS installation
remain manual; old layout digests fail closed. Follow the
[retained-update workflow](reviewed-phrase-inputs.md#approved-retained-slot-changes-and-blocked-withdrawal),
including closed capture, explicit adoption, fresh approval and observation/reconciliation.
A browser preview proves neither native Anki import nor scheduling preservation.

## Inspect and fail-closed check

```sh
uv run latinitas-cards claims inspect source.csv --profile profile.json --json
uv run latinitas-cards claims inspect source.csv --profile profile.json \
  --artifact exported.csv --check --json
uv run latinitas-cards claims inspect cases.json --artifact parsing.apkg --check
uv run latinitas-cards claims inspect exported.csv --json
```

Reports show each note/card identity, recipe, frozen slot, eligibility, plain-text
prompt/answer, backing claims and withholding/absence reasons. Standalone artifacts
show their retained evidence as **unverified**; check requires the current source,
profile and sidecar and fails without them. Parsing CSV answers retain accepted
claim evidence and withholding reasons in a hidden `parsing-review` span; no
withheld value is asserted. Principal-part exports retain their existing hidden
comparison evidence. Hidden provenance is omitted from rendered plain text.

Checks compare managed fields and eligible note/card identities with the current
source, reporting drift, unreviewed asserted content, stale decisions and slot
mismatches. Personal Notes and transport Tags are not linguistic assertions.
No files, destination state, reviews, network, LLM or Anki are needed or written.

### Supported package layouts

Offline `.apkg`/`.colpkg` inspection supports legacy JSON `col.models` metadata in
SQLite `.anki2`/`.anki21` collections (and zstd `.anki21b` members), with exact:

- principal-part note schema 3, frozen template registry 1 and the documented
  `REFERENCE_CARD_TEMPLATES`/reference field order, with any complete published set of
  backs (`inline-1`, `disclosure-de-1` or `disclosure-en-1`); or
- `Latinitas Contextual Form Parsing v1` fields and its contextual template pair.

The known guard fields and prompt/answer fields determine eligibility and text.
Stored card ordinals must match eligible frozen slots. The documented Personal
Notes/context sections and parsing FrontSide are included in plain text.
Unknown fields, modified templates, mixed recipe layouts, normalized/protobuf
model metadata, arbitrary JavaScript, cloze and arbitrary conditional templates
are unsupported and fail check mode. Packages in Anki's newer file format store their
templates that way; export them with "Support older Anki versions" turned on. A package
that cannot be read fails with exit 1, also without `--check`. Only note types that notes use
are checked, so the unused ones that Anki puts into every `.colpkg` do not matter. This is not a
general Anki template engine and does not generate packages or provision note types.
