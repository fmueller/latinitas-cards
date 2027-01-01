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
| `<source>.latinitas.json` and `<source>.latinitas-cards.json` | They hold the note IDs and the checkpoint of the last export. If you export a CSV with `--manifest ids.json`, copy that file instead of `<source>.latinitas.json` |
| Every pipeline run directory, with the CSV files it exported | `pipeline resume`, `stage` and `run` write into the run |
| The state files (`--state`) of managed updates, with their snapshots | They belong to the state of your collection at that time |

Also back up your Anki collection before you import anything that the new version generated.
Restoring files on disk does not undo an import.

## What to do after the upgrade

**A deck without pipeline cards** needs nothing. Its decisions and its checkpoint keep counting, and
no approval option is needed. The changelog names the few cases in which an unchanged profile now
gives other cards.

**Human reviews of pipeline cards must be made again**, because `pipeline review` binds a decision to the
program version. The cards are withheld with `binding_mismatch` until then. That does not mean that they are wrong.

**A new review releases a card only if the run has not exported it yet.** An exported card stays out of every later
CSV of its run, and `pipeline handoff` keeps listing it, after the new review as `acceptance_or_rendering_changed`.
If the card is in Anki and you still agree with it, you need no new CSV. If you want one, start a new run and
review the cards there. Its rows have the same `LatinitasID` as your notes, so **do not simply import them over these
notes**: follow the [manual workflow](pipeline-export-handoff.md#manual-destination-workflow).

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

**Keep v0.5.1 installed until step 7.** Only v0.5.1 can read your newer decisions, so save them first. If
several decks use the profile, do steps 1, 2, 5, 6, 8 and 9 for the latest export of each, and keep the lists of
each deck in a folder of its own. Do not export between steps 6 and 9.

1. **Save your decisions before you change any setting.** Use the profile as it is now:

   ```bash
   latinitas-cards claims list source.csv --profile profile.json --json > decisions.json
   ```

   The list has the decisions that count now, also those stored in a source stream. You need it from before
   step 4, because a decision can stop counting when you turn a setting off: without `--usage-notes`, a
   rejection of `dictum` is stale, because the form is then `dictum + Dat.`

   If you export a CSV with `--manifest ids.json`, copy that file to `<source>.latinitas.json` first; the `claims`
   commands look only there. If another file is already at that place, rename it before. **If `claims` in the list
   is empty** and `diagnostics` names `source_scope_unconfirmed`, this file is missing. Do not go on with an
   empty list.

   **If `stale_rejections` in the list is not 0**, this list lacks some of your rejections. The `stale` messages
   under `diagnostics` give the causes:

   - Rows moved after you rejected a card with v0.5.0. v0.5.1 exports the card again. Put the rows back in their old
     order, with new rows at the end, or reject the card again. The message does not name the card. A rejection made
     with v0.5.0 gives this same message for every cause. Putting the rows back shows the card in the list only if moved
     rows were the cause.
   - The text of the note or a setting changed. Reject the card again if you still do not want it.
   - A new setting makes v0.5.1 skip the note. Do nothing here; step 5 deals with these rejections. If you rejected the
     card with v0.5.0, the message is the same as for moved rows.
   - No note has this identity now. If you removed the note, do nothing. If its ID or the identity file changed, reject
     the card again.

   If you changed something, repeat this step. If you reject a card again, the number stays as it is, because the old
   entry remains in the file.

   **Do not repeat this step after step 4.** It would replace `decisions.json` with a list that lacks decisions.

2. If the source belongs to a [source stream](source-streams.md), copy the checkpoint of the stream next to
   the source. `streams list` shows the ID of the stream. If a checkpoint is already there, rename it first:

   ```bash
   cp profile.json.streams/STREAM_ID/checkpoint.json source.csv.latinitas-cards.json
   ```

   Without a stream, leave the checkpoint next to the source as it is.

3. If a plan for a managed update is still open, finish it with `managed observe` or `managed reconcile`. Keep the
   current state file: an older copy no longer matches the collection after an import.

4. Put the copy of your profile back. If you have none, turn the new settings off while v0.5.1 is still
   installed. This gives a profile that v0.5.0 reads:

   ```bash
   latinitas-cards setup --input source.csv --profile profile.json --reconfigure \
     --meaning-front show --meaning-back inline --withheld-analysis placeholders \
     --no-usage-notes --no-compound-pipes --no-deponent-layouts --no-nominal \
     --non-interactive --confirm
   ```

5. **Save a second list**, now with the profile for v0.5.0. A new setting can make v0.5.1 skip a whole note. Your
   decisions on such a note are not in the first list, and v0.5.1 does not always report them:

   ```bash
   latinitas-cards claims list source.csv --profile profile.json --json > decisions2.json
   ```

   **Look at `stale_rejections` in this list too.** If it is not 0, go through the `stale` messages. **Skip every
   message that says `It accepted`**, because it is not about a rejection. Messages about decisions from v0.5.0 do not
   say which kind they are. `claims archive-stale source.csv --profile profile.json` shows the `status` of an entry
   under the digest that the message gives after `entry`; skip it if the status is `accepted`. If the command lists
   entries and this one is not there, a setting leaves its note out, so do nothing. If the command stops with an error
   and lists nothing, for example because a row has no ID, fix the error first. Without `--all` or `--entry` this
   command changes nothing.

   - The message says that the note is skipped now. Do nothing.
   - It says that no note has this identity now. If you removed the note, do nothing. Otherwise reject the card again
     now, unless you already did so in step 1.
   - It names a note and gives another cause. Search `decisions.json` for `"identity": "ID"`, with the ID from the
     message (`latinitas-v2-…`) in place of `ID`. If you find it, do nothing. If not, v0.5.1 skipped the note in step 1
     and **neither list has this rejection**. Reject the card again now. Do not search for the ID alone, because
     messages in the file contain it too.
   - It names no note, and the `status` is `withheld`. You rejected the card with v0.5.0. If you did not
     already reject it again in step 1, put the rows back. If that does not help, or you changed the text of the note,
     reject the card again now. If v0.5.1 has no claim for the card because a separator cuts the markup of its note,
     you cannot reject it now. In step 8, **rename the copy too, even if there is nothing to record**, and repeat
     step 8. Then reject the card with v0.5.0. If neither version makes cards for the note, do nothing.

   If you changed something, repeat this step once. The number and the messages stay after you reject a card again, so
   do that only once for each message.

6. If `<source>.claims.json` exists, **rename it and keep it**, for example as `<source>.claims.v051.json`. Then put
   the copy from before the upgrade in its place. If you have no copy, because you had made no decisions
   or used another file name then, leave the place empty. Step 8 records the decisions again.

7. Install the old version, for example with `uv tool install latinitas-cards==0.5.0`.

8. Record your decisions again. v0.5.0 gives some claims another fingerprint, so list them once more:

   ```bash
   latinitas-cards claims list source.csv --profile profile.json --json > v050.json
   ```

   Save this script as `transfer.py` next to the three lists and put your name into it. It
   compares them by note, role and kind:

   ```python
   import json

   REVIEWER = "Your name"


   def claims(path):
       with open(path, encoding="utf-8") as file:
           return {(c["identity"], c["feature"], c["kind"]): c for c in json.load(file)["claims"]}


   first, second, current = claims("decisions.json"), claims("decisions2.json"), claims("v050.json")
   batch, lost = [], set()
   for key in first | second:
       found = [c for c in (first.get(key), second.get(key)) if c and c["review_status"] != "open"]
       rejected = [c for c in found if c["review_status"] != "accepted"]
       status = "withheld" if rejected else "accepted"
       new = current.get(key)
       # v0.5.0 takes no acceptance for a role whose form it cannot read; its label then has no value.
       label = current.get((*key[:2], "label"))
       readable = label is not None and label["value"] is not None
       if new is None:
           usable = []
       else:
           # A rejection in either list counts more than an acceptance.
           usable = rejected or [c for c in found if readable and c["form"] == new["form"]]
       for c in found:
           if c not in usable:
               word = "accepted" if c["review_status"] == "accepted" else "rejected"
               lost.add(f"Not transferred: {word} {c['kind']} {c['feature']} {c['form']!r} (note {key[0]})")
       if not usable:
           continue
       old = usable[0]
       same_value = all(new[k] == old[k] for k in ("value", "selected_sense"))
       if new["review_status"] == status and (same_value or rejected):
           continue
       entry = {"fingerprint": new["fingerprint"], "status": status, "reviewer": REVIEWER, "reason": old["reason"]}
       if not rejected and not (same_value and new["review_status"] == "open"):
           entry |= {k: old[k] for k in ("value", "evidence", "selected_sense")}
       batch.append(entry)
   for line in sorted(lost):
       print(line)
   with open("batch.json", "w", encoding="utf-8") as file:
       json.dump(batch, file, ensure_ascii=False, indent=2)
   print(len(batch), "decisions to record")
   ```

   Run it, look through `batch.json`, and record the decisions. If there are none to record, skip the last command:

   ```bash
   python3 transfer.py
   latinitas-cards claims record source.csv --profile profile.json --batch batch.json
   ```

   The command records all decisions or none. If it reports `conflict` or `stale`, **nothing was recorded**: the
   copy from step 6 contradicts a newer decision, or its entries no longer fit, for example because rows moved.
   Rename the copy too, and repeat step 8. If it reports `invalid`, nothing was recorded either, and the message
   names the cause. `item` is the position of the entry in `batch.json`, counted from 0. Delete that entry, run only
   the second command again, and then decide on this claim by hand.

   To record a single decision by hand, use `--fingerprint` from the new list with `--status withheld` or
   `accepted`. **An accepted suggestion for a split or an explanation also needs `--value` and
   `--evidence`**, because v0.5.0 makes no suggestions. A translation needs `--selected-sense` too. The script
   takes all of them from the lists.

9. Export, and compare the CSV with your last one before you import it. Every card whose rejection is in one of
   the lists must be missing.

10. For pipeline cards, put the old `policy.id` and `policy.sha256` back, and use the copied run directory at its
    old path. For a policy, start a new run.

**Some things cannot be kept.** v0.5.0 makes no cards for nouns and adjectives. If your profile has four roles, it
makes none for three-part deponent entries either. It skips some verbs with usage text or `|` in their forms. The
script lists decisions on all of these as not transferred. It also lists an acceptance if v0.5.0 reads the form
differently or not at all, or if the other list has a rejection of the same claim. Check such a form and decide again.

The lists do not contain who made a decision, so all get the name in the script. They also lack your reason if you
rejected a claim for which the program had no suggestion, such as a translation or a form that it could not read. The
new entry then has a standard sentence. The renamed file still has both. Keep it and the lists, in case you upgrade
again.

**If you renamed the copy in step 8**, decide again on notes whose markup is cut by a separator, as in
`amāre;<b>amō</b>; …`. v0.5.1 never reads these notes, so neither list has decisions on them, and v0.5.0 makes
cards from them again.

Your notes in Anki are not changed by any of these steps. If you replaced card backs or added cards with
v0.5.1, they stay in the collection. To undo that too, restore the backup of the collection; this also
removes every review since then. Then restore the copy of the managed state file that belongs to that backup.
