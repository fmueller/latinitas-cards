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
next to an export. A command that creates a file or folder you name refuses to put it into a
stream directory, also into that of another profile. Names ending in `.streams` are reserved for
these directories: no other command creates a folder in a directory with such a name, even if it
holds no stream. This does not cover what a command continues: the managed state (`managed emit
--state`, `observe`, `reconcile`), an existing `--delegation` directory (`extend`, `revoke`) and an
existing pipeline `--run` directory. `setup` also saves no profile below a `*.streams` directory.
Hard links are recognized only in part, see
[Files that no output replaces](deterministic-csv-export.md#files-that-no-output-replaces).

**If you move the profile to another folder, move its `*.streams` directory with it.** If you
forget it and the directory lies next to the export, or in a `.latinitas` folder there, commands
that read the export stop with `stream_profile_missing` and say where to move it. **Nothing is
detected in these cases, and rejections stored only in the streams stop counting without a
message:**

- The directory lies in none of these folders: that of the profile, that of the export, and a
  `.latinitas` folder next to the export. Or one of these folders cannot be opened.
- You moved the export too.
- You copied the profile, and the original still exists.
- You left a link to the profile at its old place, and use the new path. Move the `*.streams`
  directory next to the profile too, and match its name if you renamed the profile. Both paths then
  find the streams. Or keep using the old path. If you already exported with the new path, commands
  first ask what to do with the files next to the export, which lack decisions kept in the streams.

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

**Decisions that you once left out stay out**, also next to a later export. If the stream has no
decisions and such a file has rejections, `streams confirm` says that they do not count. `preview` and
`generate` say it too, and still export, unless you left these decisions out for an export with this
file name and have not taken them over since. The message shows how to bring the decisions back and,
after an export without them, the checkpoints too. To keep them out for this file as well, use
`--ignore-adjacent-state claims`.

A CSV with the same file name in another folder counts as the same file, so `generate` says nothing.
Run `streams confirm` for it to see what counts.

## Another checkpoint path

`preview` and `generate` accept `--checkpoint PATH` and, for nouns and adjectives,
`--nominal-checkpoint PATH`. For a CSV without a stream, the file must have the source scope
of the CSV; for the first export of a CSV, it must not exist yet. In a stream, it must name
that stream. A package needs a stream for these options. The path must not lie in a stream
directory, except for the stream's own file, which works after an export into the stream has
written it. Directly after `--adopt-state`, leave the option out. To take over a checkpoint from
another path, give the same option to `streams confirm`.

In a stream, an export with such an option is recorded **only in the named file**. The stream's
own file does not learn of it, so a later run without the option cannot report that one of
these cards is missing. `preview` and `generate` warn about this and show the command that
copies the named file into the stream. That command replaces the stream's own file, so exports
that only this file knows are then missing. The old file is kept under its hash.

## When a command stops

`--approve-fresh-import` lifts none of these refusals. Each message names the file and the next
step.

| Code | Next step |
| --- | --- |
| `source_stream_unconfirmed` | Run the `streams confirm` command that fits your case; the message shows only those that can work for this file |
| `source_stream_conflict` | The file, scope or name already belongs to a stream, or the profile changed. The message says whether to use `--continue`, another name or `--new` |
| `stream_profile_missing` | A `*.streams` directory next to the profile or the export, or in a `.latinitas` folder next to the export, has no profile. Rename or move it to match the profile, or restore the old name or place of the profile. If the profile already has a directory, move the `stream-…` directories into it; if they are links, create new links there. If several directories are named, one can be an old copy: keep the current one |
| `stream_incomplete` | A write was interrupted: run `streams recover`, then repeat the command |
| `stream_recovery_conflict` | A file changed after the interruption: move the named file away, then recover again. If a folder is missing, closed or read-only, see [below](#if-the-project-was-moved-or-copied) |
| `stream_corrupt` | Restore `stream.json` from a backup. If the message names a link to a missing folder, bring that folder back |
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

If a file in the stream directory is a link and its target is gone, restore the target, or use
`--replace-state` or `--without-state`. They replace or remove the link and write nothing to its old
target.

**If the `*.streams` directory or a `stream-…` directory in it is a link and its target is missing**,
for example because a disk is not connected, `preview`, `generate`, `claims` and `streams` commands
with this profile stop with `stream_corrupt` and write nothing. Bring the folder back, or let the link
lead to its new place. Beside a dead `stream-…` link, `streams recover` still works for another
stream. After you rename or move the profile, such a link in place of its old `*.streams` directory is
not noticed, and rejections stored only there do not count, also later if you start a new stream in the
meantime. So connect the disk before you rename or move the profile.

## After an interruption

If a command that writes into a stream is killed, the files are unchanged, completely written,
or marked as incomplete. In the last case every command stops with `stream_incomplete`:

```bash
latinitas-cards streams recover --profile profile.json --name "School Latin"
```

This restores the files from before the interrupted command, including the generated CSV files
and the identity file of a CSV source. Then repeat the command. You can also repeat an
interrupted recovery.

### If the project was moved or copied

An interrupted write records full paths for files outside the stream directory. Run
`streams recover` before you move, rename or copy the project.

- **Moved or renamed:** if a file has to be restored in a folder that no longer exists,
  `streams recover` stops and names the folder. Move the project back, recover there, and then
  move it again. If you deleted only an output folder, create it again and repeat the command.
  If a folder is closed or read-only, restore the access to it and repeat the command.
  If the interrupted export was the first to create a CSV, recovery only says that it could not
  check that file. Do not import it from the moved project; repeat the export.
- **Copied:** do not run `streams recover` in the copy. It changes the generated CSV files and
  the identity file of the **original** project, even if you have finished that export there
  since. Recover the original and copy it again.
