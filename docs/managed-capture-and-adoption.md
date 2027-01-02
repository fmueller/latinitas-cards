# Closed-backup capture and first adoption

`managed capture` produces the existing validated version-1 destination snapshot;
`managed adopt` produces the existing version-1 observed baseline. These are
acquisition and ownership review, **not permission to apply an update**. Every
change still needs plan, approval, emission and observation.

## Backup and binding prerequisites

1. Stop reviews, edits and sync on **every device** for the entire capture/import/
   observation interval. Obtain a fresh, recoverable full collection backup including
   schedules, review logs and settings. Close Anki. Keep the untouched backup.
2. Use only a disposable **closed, checkpointed SQLite backup copy**, never a running
   user's `collection.anki2`. Capture rejects `-wal`, `-shm` and `-journal` sidecars;
   do not delete them to force success. Obtain a properly closed complete copy instead.
   `.apkg`/`.colpkg` archives and schema-11 backups are not accepted by this command.
   Empty filtered decks (such as an emptied Custom Study Session) are fine; empty
   every filtered deck in Anki before the backup, because a card inside one is
   rejected. Review logs of deleted cards stay in the table evidence and bind to
   no managed note.
   It does not unpack, migrate, provision, or open a collection through Anki.
3. Record the operator-assigned original collection and profile bindings. A path,
   deck name, model ID or `col.id` is not a portable collection identity. Rebinding a
   copied/restored collection requires separate reconciliation, not first adoption
   over an existing journal.
4. Supply the dedicated compatible Latinitas note-type ID and **whole managed-set
   membership**, including retired and currently absent source/object identities.
   Use immutable provenance from the generation source, never infer identity from
   visible Latin text. Notes generated from an `.apkg`/`.colpkg` source store an empty
   Source Scope; bind them with `"scope": ""` and an empty scope in every member.
   The command derives the actual schema from stored field names/order, template
   names/ordinals/front/back and CSS and compares it with the frozen registry/reference
   contract. Fields, template names, ordinals and fronts must match exactly, because
   fronts decide which cards Anki generates. Your own CSS and card backs (for example
   left alignment or a collapsible meaning) are accepted and recorded as observed
   digests: an import must leave them unchanged, and observation fails if it did not.
   Other layouts require separately reviewed manual setup; no scheduled templates
   are rebound, installed or replaced.

The supported storage layout is Anki SQLite schema 18, tested with `anki==26.9.3`.
Its native model/template configs are protobuf blobs. The optional pinned package
supplies generated protobuf definitions only; capture uses read-only, immutable
SQLite and never constructs `Collection` or invokes the native backend. Other commands
and the default installation do not require Anki; when the optional package is missing,
capture says so and names the `--with anki==26.9.3` invocation. Newer SQLite needs
Anki's `unicase` collation just to read the name-indexed tables. Capture registers that
name but reads in binary order and fails if SQLite ever compares with it, so no guess
at Anki's ordering is substituted. Collections saved by later Anki clients are read
only while they keep schema 18 and decode with these definitions; that is not a claim
of full compatibility with those clients.

## Selection and capture

`selection.json` contains exactly the binding inputs below. This is an operator
assertion of the original destination and whole immutable membership, not proof that
the backup is from that destination. The native note-type ID must be a string.

```json
{
  "destination": "my-original-latin-collection",
  "profile": "my-confirmed-profile",
  "note_type_id": "native numeric ID as a string",
  "managed_set": {
    "scope": "my-immutable-source-scope",
    "members": [
      ["generated LatinitasID", "my-immutable-source-scope", "immutable source ID", "immutable object key"]
    ]
  }
}
```

Use real generated identities, not these placeholders. Write the source scope and ID
unescaped, for example `a&b`. The exported CSV contains them HTML-escaped, as `a&amp;b`;
in the selection that text would name another source. Membership uses the existing
snapshot contract; keyed members must match `derive_latinitas_id`. Capture scans the
entire dedicated note type: unknown/missing/duplicate IDs, identities under a different
model, missing columns/tables, incompatible schema and ambiguous card bindings fail
closed. Absent selected identities remain in membership but not in observed notes.
Actual stored cards and logs are captured; enabled fields never manufacture cards.
Suspended cards are observations only, not evidence of tool-owned suspension.

```bash
uv run --with anki==26.9.3 latinitas-cards managed capture closed-backup.anki2 \
  --selection selection.json --closed-backup --interval-confirmed > snapshot.json
```

Both flags are required attestations. `--closed-backup` attests a closed backup copy.
`--interval-confirmed` attests a fresh complete backup and no intervening reviews,
edits or sync on any device since it was made. SQL reads and the hash use the same
private temporary byte copy. Capture checks source file identity/size/timestamps and
sidecar absence before/after acquisition; temporary copies are removed on exit. These
checks are not a lock or proof that no writer briefly ran. Neither a SHA-256 nor a new
capture timestamp proves freshness or original collection identity. If either assertion
is false or uncertain, do not pass the flags; recapture/replan instead. No TTL makes a
stale backup safe.

For `managed emit`, the backup prerequisite is **operator-attested recoverability**:
the command checks for a nonempty file, prevents journal/output aliases, and records
its SHA-256 plus your recovery instructions. It does not test restoration, validate
the file as a native backup, or prove that schedules/history/settings are recoverable.
Keep a real full backup and verify your recovery procedure independently. Snapshot
`fresh: true` and interval confirmations are assertions, not age-bound enforcement.
Closed-backup capture's boundary checks do not lock the original collection.

Managed field values reject active C0/C1 controls (including NUL, ESC, the native
field separator U+001F, and DEL), except tab, CR and LF. Supported multiline and
non-ASCII text is retained exactly in the offline CSV/journal; this is not a claim
that a native importer never normalizes text. Terminal JSON escaping is a separate
presentation safeguard, not CSV sanitization. Personal Notes are outside managed
validation/writes and are never sanitized or mutated by this policy.

Output is local sensitive evidence: `export_options.tables` retains every column of
`col`, `config`, notes, cards, revlog, notetypes, fields, templates, decks and deck_config;
binary configs are hex encoded without dropping settings. It includes raw personal
text and unrelated collection rows for local comparison, so **do not publish it**.
The managed note values and adopted baseline exclude Personal Notes; only its digest
is retained with the adopted note. Deck/deck-config bytes bind settings. Mutable
collection timestamps and collection config are captured separately in table evidence,
not misclassified as deck options that must stay identical through a content import.

## Explicit ownership review and adoption

Review every observed note before writing `ownership.json`. Map each portable identity
to its separate source-inherited/configured contributions and explicit keep overrides:

```json
{
  "generated LatinitasID": {
    "source_tags": ["source"],
    "configured_tags": [],
    "keep_tags": ["manual"],
    "keep_fields": []
  }
}
```

Every observed tag must be accounted for. Overlapping source/configured origins are
kept separately; a managed-looking namespace does not prove ownership. The existing
contract also supports explicitly reviewed `lifecycle_tags` and `suppressed_tags`.
Unknown/lifecycle-colliding ownership must be resolved by the reviewer; no suspension
or reactivation is authorized. Do not put Personal Notes in `keep_fields` or managed
values. The review record must describe the per-note ownership review, not merely
generation/profile confirmation.

```bash
uv run latinitas-cards managed adopt snapshot.json --ownership ownership.json \
  --review 'reviewed each listed note and its origins/keep overrides' --state baseline.json
```

The journal must be new; existing files (including corrupt/pending ones) are never
overwritten or resumed. Use `managed reconcile` for reviewed recovery and replan with
new apply approval. Capture/adoption does not import a CSV or advance pending effects.

## Refreshing German status text on imported notes

The German status-text correction changes presentation, not linguistic evidence,
LatinitasID, semantic card keys, eligibility or scheduling. Regenerate with the
same source identities, confirmed profile, recipes and claim reviews; do not rerun
setup or change the note type. Hidden `source-extraction` payloads may still contain
English/JSON. Do not translate them or free-text source/reviewer evidence.

For an already imported note, use the existing observed `baseline.json`; if none
exists, capture and explicitly adopt the destination as described above first.
The exact request/envelope formats are in the
[file-transport guide](destination-snapshots-and-file-transport.md#managed-json-review-and-approval).

1. Back up the full collection, verify recoverability, stop reviews/edits/sync on
   every device, and capture a fresh closed copy with the original selection:

   ```bash
   uv run --with anki==26.9.3 latinitas-cards managed capture before.anki2 \
     --selection selection.json --closed-backup --interval-confirmed > before.json
   ```

2. Build `request.json` with the original binding, `before.json` as `snapshot`, the
   current journal as `baseline`, and the full unchanged `effective_profile`
   (including `generated_note_type` and `target_deck`). Select the regenerated notes
   as proposals using their complete managed fields, excluding Tags and Personal
   Notes; preserve reviewed tag contributions. Run:

   ```bash
   uv run latinitas-cards managed plan request.json > plan.json
   ```

   Review the actual diff. Only translated `Principal Parts` and affected
   `Completion*Prompt`, `Completion*Answer`, `Recognition*Answer` (or reference
   presentation) fields should change. No create/retire/reactivate, identity,
   eligibility, schema or card-set effect is part of this fix. Stop if any appear;
   do not approve unsupported effects to force an import. Destination edits and keep
   overrides still require their normal conflict review.
3. Approve the exact supported field operation IDs from `plan.json`, repeating
   `--operation` for each selected translation change. Presentation changes need
   new apply approval, not renewed linguistic approval:

   ```bash
   uv run latinitas-cards managed approve plan.json \
     --operation '<exact field operation ID from plan.json>' \
     --review 'German status translation only; retained identities and cards' > approval.json
   ```

4. Assemble `handoff.json` from `binding`, fresh `snapshot`, `plan`, `approval`,
   recoverable `backup` path, verified `recovery` instructions, `note_type` and
   `deck`, then emit once:

   ```bash
   uv run latinitas-cards managed emit handoff.json --state baseline.json --output updates.csv
   ```

   In the bound Anki collection, import as **Update**, matching first-field
   LatinitasID + Note Type and the emitted column mapping. Leave Personal Notes
   unmapped. Do not delete or reimport notes. Retain the native report.
5. Before any reviews/edits/sync, close Anki and capture the post-import closed copy
   using the same selection and capture flags, writing `after.json`. Prepare
   `observation.json` with `binding`, that snapshot, `plan_id` and the native `report`:

   ```bash
   uv run latinitas-cards managed observe observation.json --state baseline.json --interval-confirmed
   ```

   Check that every selected operation is observed and none remains unresolved.
   Observation compares unchanged card/history and other preservation evidence;
   emission alone does not prove scheduling preservation. Native client/settings
   limits in the full file-transport checklist still apply.
6. **Reconcile only for recovery**, not as an unconditional final step. For partial,
   unknown or restored outcomes, reacquire a fresh snapshot and review ownership of
   every observed note. Write `reconciliation.json` with `binding`, `snapshot`,
   `ownership` (the adoption format) and an explicit `review`, then run:

   ```bash
   uv run latinitas-cards managed reconcile reconciliation.json --state baseline.json
   ```

   This accepts current anchors and abandons pending effects; it is not proof that
   the update succeeded. Replan and obtain new approval for remaining writes.
   Never replay the old CSV blindly. On complete successful observation, no
   reconciliation or new scheduling is needed.

## Customized presentation after adoption

A baseline binds the CSS and backs it observed. If you change your styling or a back
later, the next `managed plan` stops with a wrong-destination error instead of mixing
presentations. After every pending plan is observed or reconciled, capture a fresh
closed backup and adopt it into a **new** journal file with the same ownership review.
Changing a front, field, template name or ordinal is not a presentation change.

`managed capture` prints the name of the captured backs on stderr for the principal-part
note type and the [note type of nouns and adjectives](nominal-cards.md): `inline-1`,
`disclosure-de-1`, `disclosure-en-1`, or `custom` if the ten or 19 backs are not exactly one
published set. Content updates work with all of them. If the backs are
not the set that `presentation.meaning_back` in the plan's `effective_profile` asks for, the
plan contains a `card_backs` entry with the captured and the wanted set, and `managed plan`
says so on stderr. Custom backs always count as a difference, because their content cannot
be compared. This is a report, not a refusal; without a difference the entry is absent.

Replacing the backs makes earlier snapshots, plans, approvals and the old journal stale.
The commands can notice this only from a new capture, so never emit or import a plan made
before the switch. If a snapshot and a journal, binding or plan have different backs, the
commands refuse them. The error says which set each one has if the names differ. It cannot
tell which is older, so it gives the next step for both cases. Follow
[switching to other card backs](reference-note-type.md#switching-to-other-card-backs) for
the manual steps, the closed-collection backup and the way back. If you replaced the backs
while a plan was pending, paste the earlier backs again and finish that plan first.

## Adding cards for disabled slots

Your note type has a place, called a slot, for every card a note can have. A note leaves a slot
empty while it has no usable form for it. For example, a verb imported without a reviewed perfect
passive participle (PPP) has no `Completion PPP` and `Recognition PPP` cards. If a later export
has the form, you can add exactly these cards. The note, its other cards and their history stay.

1. Accept the form if it was withheld, and export the notes again with the same source and profile.
   Then stop reviews, edits and sync on every device, make a closed backup copy and capture it:

   ```bash
   uv run --with anki==26.9.3 latinitas-cards managed capture before.anki2 \
     --selection selection.json --closed-backup --interval-confirmed > before.json
   ```

2. Build `request.json` as in step 2 of
   [the refresh above](#refreshing-german-status-text-on-imported-notes), with the complete fields
   of the new export as the proposal. Then plan:

   ```bash
   uv run latinitas-cards managed plan request.json > plan.json
   ```

   The terminal lists each new card with its front and answer, and prints the command that approves
   them. A card that cannot be added is listed with the reason. If the output does not mention new
   cards, the export has no additional card, for example because the form is still withheld.

   Very long texts are shortened there; `plan.json` has them in full.

   **If you have studied or edited anything in Anki since the journal last recorded a capture**,
   [reconcile first](#after-studying-or-editing).

   **The deck that `target_deck` names must exist in Anki**, also if your cards are in another deck.
   The import would create a missing deck, and then no card could be confirmed. `managed plan` warns
   you and `managed emit` refuses. Create the deck in Anki, or set `target_deck` in
   `effective_profile`, and `deck` in `handoff.json`, to an existing deck. Then capture and plan
   again. After creating a deck, [reconcile](#after-studying-or-editing) before you plan. A filtered
   deck does not count.
3. Run the printed `managed approve` command. Each `--operation` adds one card, so remove those you
   do not want. **Approving other changes never adds a card.** If the note's list of forms would
   still mark the new form as unreviewed, the output also names the operation that corrects it, if
   this plan can.
   Fronts and answers of existing cards can change with the new form too. They are separate
   operations in `plan.json`.
4. Assemble `handoff.json` as in step 4 of the refresh above and write the file:

   ```bash
   uv run latinitas-cards managed emit handoff.json --state baseline.json --output updates.csv
   ```

   Choose a file name that does not exist yet; the command never replaces a file. It stops before it
   writes anything if the snapshot in `handoff.json`, the journal, the plan or the approval differs
   from what you planned. Follow the advice in its message. **It cannot look into Anki.** If you may
   have reviewed or edited something since step 1, capture and plan again.
5. Import `updates.csv` once in Anki: update existing notes, matched by LatinitasID and note type,
   and leave Personal Notes unmapped. Do not review, edit or sync afterwards. Close Anki, copy the
   collection, capture the copy as `after.json`, and build `observation.json` as in step 5 of the
   refresh above:

   ```bash
   uv run --with anki==26.9.3 latinitas-cards managed capture after.anki2 \
     --selection selection.json --closed-backup --interval-confirmed > after.json
   uv run latinitas-cards managed observe observation.json --state baseline.json --interval-confirmed
   ```

   `Confirmed` means: each approved card exists once, is new and has no reviews, and nothing else
   about the note changed. That covers its other cards, their schedule and reviews, GUID, tags,
   Personal Notes, deck options, styling and backs. Study again only when the output says so; until
   then another change is not confirmed.

**If the result is `Not confirmed`, do not import the file again.** If you captured too early or
the wrong copy, capture again and repeat `managed observe`. If you never imported the file, run
`managed reconcile` with a fresh capture, then plan and approve again. Otherwise look at the cards:

- **All approved cards are there, and you only studied or edited since the import.** Do not restore the
  backup, because that deletes these reviews. [Reconcile](#after-studying-or-editing) with a new
  capture. The next plan does not offer the cards again. The output says "All approved cards are
  there" if the fields, tags, cards and earlier reviews fit, and says so if Personal Notes changed. If
  you did not edit them, the import replaced them because a column was mapped to them. Copy your text
  back from the backup, opened in a separate Anki profile, before you capture.
- **Approved cards are missing, there are extra cards, or an earlier card is gone** that you did not
  remove yourself. Restore the backup from step 1, capture the restored collection and reconcile it before you plan again. This deletes
  every review and edit since step 1.
- **A field has other text than you approved.** If you edited it, reconcile as in the first case. If the
  import put it there, restore the backup.

A plan does not offer a card if:

- its form is withheld in the new export
- the review stored in the note cannot be read, for example after an edit of its HTML, and the new
  export does not contain an acceptance of the form
- the note or its journal contains the rejection of an earlier form in the same place, and the new
  export does not contain an acceptance. Only decisions on the form itself count, not those on its
  segmentation or translation
- the note has or would get the tag `latinitas::retired`, or one of its cards is recorded as retired
- you keep one of the card's fields as your own, or its text is still in the note although the
  card is switched off, which means that someone switched it off in Anki. If you emptied all three
  fields, removed the card and reconciled, nothing shows that anymore, and the card is offered as new
- the card is switched on but missing in Anki
- the same proposal would take away another card of the note; switching cards off is unsupported

A rejection counts even if a source change made it stale or a later update replaced the note's list
of forms. The tool no longer knows it if you start a new journal after such an update. It also forgets a
rejection that no emitted plan of the journal recorded, if you delete the stored review from the note in
Anki, or change its decision, and then reconcile or replace the list of forms. Then the card is offered
again if the new export contains it, and still needs your approval.

Suspended cards do not matter: they block nothing and stay suspended. In the tested import, Anki
put the new cards into the deck that holds the note's other cards, not into the deck named in the file.

This works for verbs and for [nouns and adjectives](nominal-cards.md), with inline, disclosure
and your own backs. It was checked with Anki 26.9.3 through its import API, see
[the native evidence](managed-csv-native-verification.md#new-cards-for-disabled-slots). Anki's import dialog and
newer Anki versions are not checked. The other managed note types use the same rules without
such a check. The tool never installs or changes card templates.

Plans that could add a card have version 2. An earlier version of this tool refuses them and asks
for a new approval. Older plans and approvals keep working, but offer no new cards. A journal gets
an additional `additions` entry only if you approved a card. For such a plan, `managed observe` of an
earlier version ends with an error and never confirms the new cards; use this version to observe them.

### After studying or editing

The journal describes your collection at the last recorded capture. What happens if you plan without
reconciling depends on what you did since:

- **After any review**, also of another note type in another deck, `managed plan` stops, because Anki
  changes its decks with every review. The same happens after you create or change a deck.
- After you suspend, flag or remove a card of a managed note, `managed plan` names the notes whose new
  cards it could not check.
- After you edit only the text of a note, such as Personal Notes, planning and approving still work,
  but `managed emit` may stop before it writes anything.
- After you add notes of the managed note type, neither this journal nor `managed reconcile` accepts the
  new set. Add the notes to `selection.json`, capture, and
  [adopt](#explicit-ownership-review-and-adoption) the capture into a new journal. Pass the new file as
  `--state` in every later command, also in the printed ones.

In the other cases capture the collection and write `reconciliation.json` with `binding`, that capture as
`snapshot`, `ownership` and `review`. `ownership` has the format of
[`ownership.json`](#explicit-ownership-review-and-adoption) and must cover every tag, so add a tag of
your own, and Anki's `leech`, to `keep_tags`. Then run:

```bash
uv run latinitas-cards managed reconcile reconciliation.json --state baseline.json
```

Put the updated `baseline.json` into `request.json` and plan. If an emitted plan is still open, observe
it first, with the `plan_id` that the message names, unless `managed observe` already told you to reconcile. Reconciling closes the plan without a
confirmation.

**Reconciling accepts your edits of managed fields as the new starting point.** A later plan lists such
a field as an ordinary change instead of a conflict. To keep your text, add the field to `keep_fields`,
or do not approve that change.

### When Anki changed the text of a field

Anki's editor rewrites the markup of a note as soon as it shows the note. If the text then differs from
the journal and from the export, `managed plan` reports an `unresolved conflict` and names the note and the field.
[Reconcile](#after-studying-or-editing) as above, then plan again.

**Copy the source fields from the snapshot.** The editor also rewrites quotes in `Source Scope` and `Source ID`, for
example `&quot;` to `"`. The proposal from the CSV then blocks this note. Copy both fields from the note in the
snapshot into the proposal, and do so for every later plan, because the export always writes them in its own way.

**A moved CSV row changes `Source Location`.** After you insert, remove or sort rows of the source, each later
`managed plan` lists this field for the moved notes with `supported: false`, because no update writes it. Nothing is
blocked by it: approve the other operations as usual.

**Avoid decomposed letters.** Anki stores text in composed form (Unicode NFC): one character for `ā`, not `a` and a
separate macron. `managed capture` refuses the whole note type while a source ID or scope has decomposed letters, and
`managed observe` never confirms a field that has them. Convert the source deck to composed form before the first
export. If you convert an ID later, the note gets a new `LatinitasID`, so an import adds a new note without the
learning progress of the old one.

**Avoid non-breaking spaces in source IDs.** An import keeps them, but the editor can turn them into `&nbsp;`.
`managed capture` then refuses the note and shows both texts. A normal CSV import of the unchanged export writes the
text back; capture again before you open the note in the editor.

## Executable sanitized walkthrough

From the checkout, run the whole sequence on a disposable collection:

```bash
work=$(mktemp -d)
uv run --with anki==26.9.3 python scripts/check-managed-capture.py \
  --output-dir "$work/evidence"
```

The disposable collection carries a customized CSS and Completion Present back, an
APKG-sourced note with an empty Source Scope, an emptied custom-study deck and a
review log of a deleted card. The new output directory contains generated selection/ownership/request/handoff/
observation files, snapshots and the baseline, CSV and native import report.
`commands.json` records the exact installed CLI invocations. The recipe reuses the
existing native fixture provisioning/import code, takes only its own disposable paths,
and uses production capture/adoption for both backups. It checks baseline advancement
only after observation, full surviving card/log/model/deck rows, Personal Notes and
manual tags. No user collection is opened. This is native API evidence, **not a Desktop
dialog, AnkiMobile, or general structural-transport claim**. For real imports follow
the [full file-transport checklist](destination-snapshots-and-file-transport.md).
