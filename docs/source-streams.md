# Several exports of one collection

By default, Latinitas keeps the export checkpoint and your review decisions next to each
exported file. If you export your collection again under another name, nothing connects the
two files: the new export needs `--approve-fresh-import`, and no earlier decision counts.

A **source stream** is your recorded statement that several files are exports of one
collection. They then share one checkpoint and one decision file. Streams are optional.
Without one, every command works as before.

## Start a stream and add the next export

```bash
# Collection-A.apkg has a checkpoint and decisions next to it. Copy them into a new stream.
latinitas-cards streams confirm --input Collection-A.apkg --profile profile.json \
  --new "School Latin" --confirmed-by "Your name" --adopt-state

# Later you export the collection again. Say once that this file belongs to it.
latinitas-cards streams confirm --input Collection-B.apkg --profile profile.json \
  --continue "School Latin"

# No fresh-import approval is needed.
latinitas-cards generate --input Collection-B.apkg --profile profile.json --output cards.csv
```

Before you confirm, the command shows how many notes are shared, missing and changed. **This
is information, not proof.** Equal note GUIDs, file names or package metadata never connect
two files; only you can. Your name is recorded and not checked. Use `--confirm` to skip the
prompt.

Unchanged notes keep their decisions. A changed form needs a new decision, and `claims`
commands report the old one as stale. If the change takes away a card that you already
exported, the whole note stays out of the CSV until the card is back.

A package belongs to a stream by its exact content, so confirm every new package once. A CSV
belongs to it by its committed source scope, so you can edit it freely. Export it once with
`--approve-scope` before you confirm it.

`streams list --profile profile.json` shows the streams, their files and any damage.

## Where the files are

Streams are stored next to the profile, in `profile.json.streams/<stream-id>/`: `stream.json`,
`checkpoint.json`, `nominal-checkpoint.json` and `claims.json`. **Back up this directory
together with the profile.** `streams` commands never change the checkpoints and decisions
next to an export.

If you rename the profile, rename the directory to match, before you start a new stream. Until
then, runs with sources of its streams stop with `stream_profile_missing`, because rejections
stored only there would stop counting. If the file really is another collection, add
`--separate-collection` to `--new`.

After you change the note type or the source identity in the profile, start a new stream with
`--new`. Nothing is copied from the old one.

## Files next to an export

`streams confirm` stops with `state_choice_required` if it finds a checkpoint or decisions
next to the input that you have not decided about yet. Choose one option:

| Option | Effect |
| --- | --- |
| `--adopt-state` | Copies the files into the stream. Refused if the stream already has different ones. |
| `--replace-state` | Copies them, and keeps each replaced file in the stream directory under its hash. |
| `--ignore-adjacent-state` | Records that these files do not count. |

Each option can name `checkpoint`, `nominal-checkpoint` or `claims` and then covers only these
files, also ones you decided about earlier. Files are never merged. If a file next to an
export changes later, commands stop with `checkpoint_conflict` or `review_state_conflict`
until you run `streams confirm` again and choose.

## Another checkpoint path

`preview` and `generate` accept `--checkpoint PATH` and, for nouns and adjectives,
`--nominal-checkpoint PATH`. For a CSV without a stream, the file must have the source scope
of the CSV; for the first export of a CSV, it must not exist yet. In a stream, it must name
that stream. A package needs a stream for these options. The path must not lie in a
`*.streams` directory, except for the stream's own file. To take over a checkpoint from
another path, give the same option to `streams confirm`.

## When a command stops

`--approve-fresh-import` lifts none of these refusals. Each message names the file and the next
step.

| Code | Next step |
| --- | --- |
| `source_stream_unconfirmed` | Run `streams confirm` for this file |
| `source_stream_conflict` | The file, scope or name already belongs to a stream, or the profile changed. The message says whether to use `--continue`, another name or `--new` |
| `stream_profile_missing` | Rename the `*.streams` directory to match the profile, or restore the profile name. If the profile already has a directory, move the `stream-…` directories into it |
| `stream_incomplete` | A write was interrupted: run `streams recover`, then repeat the command |
| `stream_recovery_conflict` | A file changed after the interruption: move the named file away, then recover again |
| `stream_corrupt` | Restore `stream.json` from a backup |
| `stream_state_differs` | The stream already has another file: use `--replace-state` or `--ignore-adjacent-state` |
| `checkpoint_conflict`, `review_state_conflict` | Choose what happens to the file next to the export |
| `checkpoint_scope_mismatch`, `checkpoint_stream_mismatch` | The file of `--checkpoint` belongs to another source or stream, or already exists although the CSV has no scope yet |
| `checkpoint_corrupt`, `checkpoint_incompatible`, `checkpoint_lost` | Restore a file or continue without it, as below |
| `review_state_corrupt`, `review_state_lost` | Restore a file or continue without it, as below |

To restore a damaged or lost file, copy a good one with `--replace-state`. `--input` names the
export that the good file lies next to. Exports and decisions made after that file was
written are missing from it. If several files are damaged, name all of them in one command:

```bash
latinitas-cards streams confirm --input Collection-A.apkg --profile profile.json \
  --continue "School Latin" --replace-state checkpoint
```

To continue without it, use `--without-state checkpoint`; the next export then needs
`--approve-fresh-import`. **After `--without-state claims`, earlier rejections no longer
count.** A damaged file is kept in the stream directory under its hash.

## After an interruption

If a command that writes into a stream is killed, the files are unchanged, completely written,
or marked as incomplete. In the last case every command stops with `stream_incomplete`:

```bash
latinitas-cards streams recover --profile profile.json --name "School Latin"
```

This restores the files from before the interrupted command, including the generated CSV files
and the identity file of a CSV source. Then repeat the command. You can also repeat an
interrupted recovery.
