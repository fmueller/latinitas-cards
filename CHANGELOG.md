# Changelog

Notable user-facing changes to Latinitas Cards are documented here.

## [Unreleased]

### Added

- `delegation create` lets you ask agents to review pipeline cards within a named scope.
  `pipeline review-request` prints the exact input for a reviewer and `pipeline
  record-delegated` stores the answers. Accepted cards can be exported and are marked as
  `agent-delegated`, never as human or automatic. A scope with an unknown recipe name is refused.
  See `docs/delegated-review.md`.
- **Agents can also review authored cards.** `authored review-request` and `authored record-delegated`
  work like the pipeline commands. With `--delegated`, `authored preview` shows the review state of each
  card and `authored export` writes only accepted ones. Both list what needs manual work in Anki. See
  `docs/delegated-authored-review.md`.
- `delegation extend`, `revoke`, `show` and `reauthorize` manage these mandates. These
  commands never contact a model or change Anki.
- `--meaning-front hide` in `setup`, `preview` and `generate` leaves the source meaning
  out of completion and recognition fronts. Answers still show it.
- `--meaning-back disclosure` in the same commands asks for card backs that hide the meaning
  behind a control. Replace the ten backs in Anki by hand; see `docs/reference-note-type.md`.
- `setup --withheld-analysis neutral` or `hide` shortens cards whose analysis still waits for
  review, and leaves withheld forms out of the forms field. It accepts nothing and adds no card.
- `setup --terminology user` saves German or English grammatical terms for answers; `latin` returns to Latin.
  Interactive setup asks. `--terminology` in `preview` and `generate` still overrides it for one run.
- `managed capture` names the card backs it found on stderr, and `managed plan` reports
  backs that differ from the profile. Content updates work with any backs.
- `setup --usage-notes` separates usage text such as `+ Dat.` from the forms, so these notes
  can make cards. A note with text that no rule recognizes, or with `-` beside a form as in
  `- / fuī`, is skipped and the text is named. It makes no cards until you correct its text.
- `setup --compound-pipes` reads `|` inside a word, as in `ab|sūmere`, as a compound marker.
- `setup --deponent-layouts` reads three-part deponent and semi-deponent entries such as
  `loquī, loquor, locūtus sum`. They make cards once you accept their verb class.
- `setup` also gets `--pipe-alternatives` and `--trailing-poet-hint`.
- Before saving, `setup` lists notes that usage notes, compound pipes or deponent layouts would
  skip, and rejections that would stop counting, also for a new profile next to an existing
  decision file. See `docs/principal-part-parsing.md`.
- `preview --json`, `--report-table` and `--report-csv PATH` show what became of every source
  note: productive, fully skipped or out of scope, with the reasons, the refused or separated
  text and whether the new parsing settings changed the result. The normal preview now says
  how many notes it leaves out.
- **Cards for nouns and adjectives** in a CSV file of their own, once `setup` knows your word-class tags
  or field. Notes without a word class are then skipped. See `docs/nominal-cards.md`.
- **Review claims in a spreadsheet** with `claims export-review` and `claims import-review`, which
  records all your decisions or, if a row has a problem, none. See `docs/reviewed-claim-cli.md`.
- **The review sheet suggests splits and explanations for regular verbs like `laudāre`**, with a dictionary entry
  and grammar sections as evidence. Nothing counts until you accept it. For other verbs, `claims export-review`
  says why there is no suggestion. See `docs/reviewed-claim-cli.md`.
- `claims archive-stale` lists stale and duplicate deck decisions and archives those you choose. Stale
  rejections must be named one by one.
- **Keep your checkpoint and decisions when you export a collection under a new name.** `streams
  confirm` records that several files are one collection; `streams list` and `streams recover`
  show the stored files and undo an interrupted write. See `docs/source-streams.md`.
- `preview` and `generate` accept `--checkpoint` and `--nominal-checkpoint` for a checkpoint
  stored elsewhere. A package needs a source stream for them.
- **`reference-setup` prints the note type to create in Anki**, for verbs or for nouns and adjectives, as
  instructions or JSON. See `docs/reference-note-type.md`.
- `inspect` and `preview --profile` tell you whether the card templates and styling in a package are the published ones,
  an older published styling or your own. They see only that file, not your installed collection.
- **Add missing cards to notes you already study**, such as the two PPP cards of a verb whose PPP you
  accepted later. `managed plan` lists each new card, and you approve each one. Existing cards keep their
  schedule and reviews. v0.5.0 refuses such plans. See `docs/managed-capture-and-adoption.md`.
- `managed emit` refuses an update if the target deck does not exist in Anki, because its result could not be
  confirmed. `managed plan` warns about it, and also says what to do if you studied since the journal's last
  capture.
- `setup --reconfigure --no-include-source-tag` removes a saved source-tag filter.
- Commands that report stale deck, phrase or form-parsing decisions now count stale
  rejections separately; such rejections do not withhold cards. `preview` and `generate`
  also count matching decisions that v0.5.0 would treat as stale.

### Changed

- **Decisions on a CSV deck survive inserted, removed and sorted rows** while the note keeps its ID and its text.
  This holds for new decisions; those from v0.5.0 still depend on the row. A returning rejection can hold back a
  note that you already exported.
- **v0.5.0 cannot read a deck's decision file after your first new decision or archived entry.** Keep a copy of
  `<source>.claims.json` if you may go back. Make decisions that are newer than the copy again in v0.5.0;
  otherwise it can leave their notes out of the export or bring rejected cards back.
- **Stale decisions no longer block new ones** in deck, phrase and form-parsing files, nor phrase
  selection and generation. They stay in the file and are still reported.
- `setup` and `terminology upgrade` warn before saving a profile under a suffix other than `.json`,
  because profiles are JSON. Existing files with other names still load.
- `preview`, `generate` and `form-parsing` name the source of the terminology: `source: profile` or
  `source: override` replaces `override: …`.
- `setup --reconfigure` keeps every saved value that still fits the source and shows
  where a new proposal differs. It used to reset language, roles, deck, tags and recipes.
- Principal-part decisions stay valid when you change recipes, the source-tag filter,
  `pipe_alternatives` or `trailing_poet_hint` and the form stays the same. New decisions
  also survive another generated note type, deck or tags. Decisions from v0.5.0 can still
  become stale when you replace or remove a tag filter, or change deck, tags or note type.
- **Decisions that v0.5.0 ignored can count again.** Accepted cards return and rejected
  ones are withheld. If a returning rejection covers a card you already exported, its
  whole note stops exporting, and `--approve-fresh-import` does not release it. To
  release it, accept the claim with its current value as `--value` and your own
  `--evidence`.
- **v0.5.0 refuses a profile that uses a new setting, and cannot export or hand off a pipeline run that exported a
  card with a delegated review.** `docs/upgrade-v0.5.1.md` lists what to copy before you upgrade and how to go back.
- **A lone `-` is never a form.** You can no longer accept it, and an earlier acceptance is
  ignored and reported.
- If `-` was the only approved form beside another one, the completion card of that other form disappears
  too, because it has no context left. Its recognition card stays.
- If you exported cards that show `-`, their whole note stops exporting, also with
  `--approve-fresh-import`.
- **A note makes no cards while a separator cuts its markup open and changes its visible text**, as
  `; ` does in `amāre;<b>amō</b>; …`, which gave the form `b>amō`. To get cards again, replace
  a reference that is cut with its character, or `&nbsp;` with a space, and write the whole
  separator, including its spaces, outside tags and character references.
- After you correct such a note, make every decision on it again. Its earlier rejections no longer
  count, so rejected forms can get their cards back.
- If you exported cards of such a note, the whole note stops exporting, and an earlier acceptance on
  it becomes stale; see `docs/principal-part-parsing.md`.
- A rejection keeps withholding its role when a new parsing setting changes the form, until
  you decide on the new form. An acceptance of the old form becomes stale. A rejection
  recorded with usage notes, compound pipes or `pipe_alternatives` on can stop counting when
  you change one of these again; `setup` warns first.
- If two decisions match one principal-part claim, a rejection now wins, and two
  acceptances with different values both stop counting.
- **Form-parsing cards can be withheld after the upgrade.** A rejection in the input or the
  decision file now wins over an acceptance of the same claim. To release a card, accept the
  claim with `claims record --value` and new `--evidence`, or correct a rejection in the input.
- For such inputs, a rejected optional feature disappears from the answer, and a rejected
  alternative no longer blocks an accepted one. `claims record` can refuse an acceptance, and
  `claims inspect --check` can exit 1, also for a stale rejection in the input. See
  `docs/contextual-form-parsing.md`.
- A malformed second entry for a form-parsing proposal now stops `form-parsing export` for
  the whole input if it is a rejection or that proposal is rejected. The message names the
  entry.
- A new decision can store another claim fingerprint in the hidden review data. Cards,
  visible text and identities do not change.
- **Pipeline cards now answer `mī`, `fīliābus` and `deābus`** instead of `mee`, `fīliīs` and `deīs`, without a
  stem line. Caveats that you wrote for these cells stay on the card, and explanations too unless the pipeline
  profile has version 3 or 4. Check that they still fit.
- v0.5.0 ignored forms that your phrase input lists for such a cell. The card now uses one, such as `filiis`. If
  only `meus`, or a `deis` that your source fields lack, is listed, the card disappears; `preview` says why.
- A card accepted with an old form needs a new review. If you exported it, correct or suspend the old card in Anki
  by hand. Its run lists it in `pipeline handoff` and no longer exports the note.
- A new run can export the new form after a new review, but it does not list the old card. Its row has the same
  `LatinitasID`, so do not import it over the old note; see `docs/pipeline-export-handoff.md`.
- Human `pipeline review` decisions must be renewed after this upgrade.
- Saved profiles that name an automatic approval from v0.5.0 need the new one; see [the guide](docs/upgrade-v0.5.1.md).
- `claims inspect` accepts packages with any published set of card backs.

### Fixed

- **Managed updates work if a source ID contains `&`, `<`, `>` or quotes.** One such note used to stop them for its
  whole note type. `claims inspect --artifact` no longer reports such an ID in a new export as changed.
- **Source decks exported in Anki's newer file format work without "Support older Anki versions"**, for example in
  `setup`, `preview`, `generate` and `split`. The same deck gives the same notes, cards and CSV files in both formats,
  and your decisions keep counting.
- A damaged package gives one message with the name of the file. `inspect`, `split`, and `preview`, `generate` and
  `validate` with `--usfx` used to end with a traceback, and `inspect` now exits 2. `preview --profile --json` reports
  a source or profile that it cannot use as JSON on standard error, as `setup` does.
- `inspect` shows control characters and markup in names and field values as plain text. Such a deck could change the
  terminal or stop the command.
- A package whose collection unpacks to more than 512 MiB is refused. A crafted file could use up the memory.
  Packages compressed with bzip2 or LZMA are refused too; Anki does not write them.
- `split --output-format apkg` and `generate --usfx` keep an existing package when they cannot write the new one,
  except in a folder where they may not create files. They and `split` to CSV refuse the source deck as output, which
  they used to destroy. Both package commands replace an existing output, so another hard link to it keeps the old
  content.
- `setup` keeps a symbolic link given as `--profile` and saves to the profile behind it. It used to replace the
  link, so the profile kept its old values and rejections in its source streams stopped counting.
- Line breaks in a source cell no longer stop `setup` with "principal-part separators must not be empty". Forms on
  separate lines still cannot be separated; before saving, `setup` warns about a field that may hold some.
- When `generate` cannot use a checkpoint or an identity file, the message names the file, says whether it is missing or
  cannot be used, and gives the safe step before the approval. It used to say only "Checkpoint unusable". For a file
  of another kind, such as a verb checkpoint given as `--nominal-checkpoint`, it says what the file is.
- If the identity file of a CSV is missing, `preview` and the `claims` commands name it and tell you to restore it first.
  The `claims` commands used to send you to `--approve-scope`, which gives every card a new ID. `claims list` and
  `claims inspect` showed an empty deck without a reason, and `claims inspect --check` could pass; now it fails.
- `preview` names the checkpoint that an export waits for, also with `--json`, `--report-csv` and `--report-table`, where
  the message goes to the error output. Only the text preview does not name a missing verb checkpoint of a CSV.
- Errors about a missing or unusable checkpoint or identity file have a line for each situation, the most common first.
  They say what an approval really costs: a fresh import keeps the IDs, but `generate` can no longer notice missing cards.
- If `generate --approve-scope` withholds the nominal CSV, the message says which new files to rename before you restore
  those of an earlier export.
- For an export under a new name, `generate` now shows the way that also keeps your decisions. Its earlier advice took over
  only the checkpoint, so rejected cards came back without a message. For a copied CSV it says which file to copy.
- The steps in these messages work when you follow them as printed, also with `--approve-scope` or a file named by an
  option. Printed `streams` commands can be pasted and contain `--manifest`, `--checkpoint` or `--nominal-checkpoint` if
  the run needed it.
- **A fresh-import approval no longer replaces recorded decisions** that lie at the place of a checkpoint, nor managed
  state, a mandate or an identity file there. `generate` stops before it writes and says which file to rename.
- **For decks with noun and adjective cards, `generate` no longer exports rejected cards if your decision file lies at the
  place of the nominal checkpoint.** It stops before it writes and says where the file belongs, as does `streams confirm`.
  If both files are missing, a run without a nominal approval warns you and shows how to bring them back together with
  the verb checkpoint. For a deck without these cards, `generate` still does not notice a decision file at that place.
- **Rejections of a source stream no longer stop counting without a message.** If its `claims.json` is a link whose
  target is gone, commands stop with `review_state_lost`; if its `stream-…` or the `*.streams` directory is such a
  link, with `stream_corrupt`. If decisions that no longer count lie next to an export, `streams confirm`, `preview` and
  `generate` say so and how to bring them back.
- **`generate --approve-scope` no longer replaces the older identity file beside another CSV**, such as
  `a.csv.latinitas.json` beside `a.csv`, if `--manifest` names it. It stops before it writes and says how to use a copy.
- **A new interactive `setup` suggests the meaning field that it recognized.** Enter keeps it and `-` saves none. Enter
  used to save a profile without a meaning, so the cards had none. Control characters in field names are shown as text.
- The help of `generate --approve-fresh-import` no longer says that all cards get new scheduling. The option starts a
  new checkpoint and changes no ID.
- Messages about a damaged decision file name the file and the next step, also for one that cannot be opened.
- **No command replaces recorded decisions or another state file because you named it as an output.** `split`,
  `annotate`, `cloze`, `generate`, `preview --report-csv`, `authored export`, `phrases`, `corpus normalize` and
  `corpus-cards select --report` used to overwrite decisions, checkpoints, managed state, mandates and review records
  without a message. They now stop, whatever the file is called and whichever deck it belongs to, and also refuse
  names and folders that are reserved for such files. See `docs/deterministic-csv-export.md#files-that-no-output-replaces`.
- Commands refuse a new output path that leads into a source stream; `split` or `pipeline export` could damage or
  lock one. Directory names ending in `.streams` are reserved for source streams.
  All commands also refuse the folder with the mandates for delegated review, and `setup` saves no profile below a
  `*.streams` directory.
- With position-specific separators such as `; `, one entry like `ōdī&nbsp;(Perf.)` no longer
  stops `setup`, `preview` and `generate` for the whole deck. Only that entry is skipped.
- An entry such as `dedī (selten<br>Perf.)<div>poet.</div>` no longer stops the whole deck with
  `trailing_poet_hint`. Only that note is skipped, and it makes no cards until you correct its text.
- `pipeline resume` reuses the matching reconciled export and its manual handoffs
  instead of writing duplicate cards or failing on the existing CSV.
- When `managed capture` refuses a note, it names the note and the cause. If a field changed in Anki, `managed plan`
  names the field and tells you to run `managed reconcile`. If only quotes in the source fields differ, it names the note
  and says which fields to copy from the snapshot.
- `managed capture` keeps your own CSS and card backs, such as left alignment or a
  collapsible meaning, and observation fails if an import replaced them. Changed
  fields, template names, ordinals or fronts are still rejected.
- **`claims inspect` reads whole-collection exports (`.colpkg`)** made with "Support older Anki versions". It used to
  find no card in them, because Anki adds its own cloze note types even if you never use them. If a package has cloze
  notes, it now says so in plain words and still shows your other cards; `--check` still fails.
- `managed capture` reads Anki 26.x collections with newer SQLite, empty custom-study
  decks and review logs of deleted cards, and binds notes from `.apkg`/`.colpkg`
  sources with an empty source scope.
- A meaning that contains only spaces now counts as no meaning. It used to stop `claims`
  for the whole deck, and `preview` and `generate` once a decision file existed.
- `corpus-cards export` no longer leaves a new CSV behind when it reports an error.

### Limitations

- Noun and adjective entries must spell out every form. Abbreviated endings such as `bonus, -a, -um`
  are skipped, and so are some correct entries, such as `Iuppiter, Iovis m.`.
- For a package of generated cards, `claims inspect` needs an export with "Support older Anki versions" turned on.
  So does the comparison of its note types in `inspect` and `preview`, unless `anki` 26.9.3 is installed.
- New cards for existing notes are checked with the import API of Anki 26.9.3, not with its import dialog.
  Taking cards away stays unsupported.
- `velle`, `nōlle`, `mālle` and `posse` make no cards. The skip report lists them as `not_a_verb_entry`.
- The keys of the control that hides the meaning were tried only in Anki Desktop 26.09.3 on Linux. While it has the
  focus, a key typed with Shift may have to be pressed again, such as `@`, or `1` to `4` on a French keyboard.
- While *Warum diese Antwort?* on a pipeline card has the focus, also after a click, Anki ignores `1` to `4`. Press
  Escape first.
- The review sheet suggests splits and explanations only for regular verbs like `laudāre`. No suggestion counts
  until you decide on it, and accepting one accepts no other. The program never accepts these suggestions by itself,
  because no qualified judge has tested them on independent examples.

## [0.5.0] - 2026-12-05

### Added

- German automatic export requires accepted evidence for each exact card;
  unsupported or unresolved claims remain withheld.
- `pipeline` previews evidence-gated German/English form and controlled-phrase cards,
  with opt-in production drills and PPP cards. Real CLTK observations retain
  disagreements; exact references can resolve supported claims without erasing them.
- `pipeline run`/`resume` retain inspectable stages, scoped hosted permissions and
  bounded attempts. Reports separate deferred, failed, withheld and exported work.
- `pipeline export` supports receipt-bound batches and reconciliation; `pipeline handoff`
  lists manual actions. CSV export and omission never apply or retire cards in Anki.
- `pipeline review` records your attested decision on one complete card shown by
  `pipeline review-packet`; review files lead with card sides and required actions.
- `curated` previews rule, formation, component and opt-in mnemonic cards; export
  requires exact human content and rendered-card approvals, not model agreement.
- Saved `grammar-study` selections and an offline walkthrough cover production,
  curated review and CSV handoffs. Opt-in answers show collapsible evidence and origin.

### Fixed

- `pipeline run` retains rule-derived forms, cues and layout, rejects malformed
  model answers, and requires fresh permission when changed requests invalidate reuse.
- Focused answer-evidence disclosures in Anki Desktop use Enter/Space to toggle
  without grading the card; ordinary review shortcuts outside them are unchanged.
- German cards render withheld-status explanations, blank markers and reference
  headings in German instead of mixing in English.
- Principal-part generation withholds non-verb entries instead of enabling verb
  cards from positional splits; parenthetical notes no longer become forms.
- `setup --include-source-tag Verb` confirms an optional exact source-tag filter
  for principal-part generation from mixed decks.

### Limitations

- Automatic acceptance is scope-specific, not general linguistic validation.
  CLTK disagreements remain visible; supported claims require accepted evidence.
- Broader English, phrase and hosted-provider workflows and human-reviewed or
  curated Anki cards require further qualification. Source-error and same-note
  sibling handling in Anki remain unqualified. No Mobile, sync or personal-collection claim.
- Guaranteed hosted accounting needs a proven input-token bound; estimated mode is
  opt-in, not a guaranteed billing cap or export authority. Runtime dispatch needs requalification.
- Historical hosted runs with superseded request formats need a new run and permission.
  Template replacement and installed-card invalidation remain explicit manual operations.

## [0.4.0] - 2026-11-01

### Fixed

- `corpus-cards select` candidate reports include matching known-lemma deck source
  identities and scopes, as previews do, without changing card fields or deck files.
- `annotations import-translations` rejects source corpora not labeled Latin with
  `unsupported_language` (exit 3), without changing output or review state.
- `corpus normalize --adapter tei --allow-unknown` rejects unknown elements in
  omitted empty passages instead of silently dropping them.
- `generate --recipe` and `preview --recipe` keep existing claim reviews when filtering
  output recipes. Editing recipes in a saved profile still requires renewed reviews.
- Corpus phrase candidate reports omit exact word-token glosses, which remain available
  to lexical cards. Malformed phrase spans still appear as `invalid_span` entries.
- Corpus commands report validation errors for deeply nested JSON instead of failing
  with an internal error.

### Added

- Corpus cards show German/English author, work and passage citations with expandable
  labeled source details, nested lossless technical provenance, and verified Perseus
  links for Caesar BG 1.1.1 and Aeneid 1.11.
- Profiles with `user` terminology accept English (`en`) language tags and render
  grammatical answer labels on principal-part, phrase and form-parsing cards in English.
- English profiles also render phrase prompts and answers, principal-part front labels
  and comparison text in English. Latin-first prompts and other tags are unchanged.
- Reviewed form translations and phrase references can be English. A phrase reference in
  a language other than the card's is withheld, even when accepted.
- `corpus-cards profile validate` checks a corpus-generation profile, which names the
  corpora, target language, recipes with budgets, reading, limits and ranking weights.
- `corpus-cards select` ranks reviewed corpus exercises, keeps earlier selections and
  fills free budgets; its candidate report explains scores, filters and exclusions.
- `corpus-cards deselect` records a reason and keeps exercises out of future selections;
  `--restore` returns them, requiring confirmation if their context has changed.
- `corpus-cards preview`, `export` and `inspect --check` show reviewed selected exercises,
  create an initial Anki CSV and detect stale, unreviewed or changed exported cards.
- `corpus-cards plan` hands reviewed corrections to managed CSV updates, preserves
  withheld notes and reports explicit deselections as blocked manual retirements.
- `corpus normalize --adapter tei` imports one Perseus/EpiDoc TEI edition with its own
  citations, header provenance and an optional `--work` ID. Notes, apparatus readings and
  `choice` alternatives stay with each passage, inline and editorial markup is kept as
  spans, gaps warn, and `--allow-unknown` keeps unknown elements in passage text in
  `source_extra`.
- `annotations import-translations` turns a translation corpus aligned by citation into a
  patch of passage translations to plan, approve and apply; it reports unmatched passages.

### Limitations

- Switching a profile's language tag makes all of its reviewed claims stale; review them
  again in the new language.
- `preview --help` and `generate --help` still describe `--terminology user` as German.
- Corpora the TEI adapter writes are rejected by v0.3.0 releases.

## [0.3.0] - 2026-10-20

### Fixed

- `annotations plan` rejects output and output-lock hardlinks to nested default
  manifest locks as aliases, even while the normalizer holds the reservation.
- `annotations apply` rejects output and output-lock aliases to reserved writer
  locks, including symlinked default-manifest DATA locks, before creating files
  or reporting a held lock as busy.
- Corpus claim readers retain live accepted or withheld reviews regardless of where
  stale copied bindings appear, while still ignoring genuine duplicate live reviews.
- `corpus show`, `corpus validate` and `annotations inspect --claims` report
  duplicate review decisions instead of internal errors, leaving those claims open.
- `annotations segment` rejects outputs aliasing corpus, claims and default manifest
  locks, including symlinked default-manifest DATA locks, before writing or reporting
  contention; ordinary sidecar output remains unchanged.

### Added

- `corpus show`, `corpus validate` and `annotations inspect` accept `--claims`
  to join explicit annotation reviews and report stale decisions without writing inputs.
- PyPI installation and upgrade guidance for the planned v0.3.0 release, with optional annotation extras.
- `corpus config` reports effective versions, paths, digests and value origins
  without modifying inputs; setup now reports missing flags instead of prompting
  when no terminal is available.
- `annotations apply` atomically appends planned automatic and reviewed proposals,
  reports pending reviews, skips applied records, and requires re-planning when
  pending operations' decisions, dependents, conflicts or validity change.
- `annotations plan` classifies patches with whole-patch safety facts, and
  `annotations approve` records explicit operation reviews without changing sidecars.
- `policy validate FILE [--json]` checks versioned sidecar-write policies,
  rejecting unknown fields and automatic supersede/retract permissions.
- `annotations inspect` and `corpus validate --annotations` report outdated anchors;
  `corpus show` provides bounded passage views with only current, live annotations.
- `annotations segment` writes reproducible sentence/token sidecars, preserves
  existing proposals, and safely skips byte-identical reruns without a timestamp.
- `cloze` reads normalized JSONL corpora with source citations and optional
  language-selected translations, including alongside XML, text and CSV inputs.
- `corpus normalize --adapter usfx` preserves markup, notes and headings in citable
  JSONL, rejects unsafe/oversized/deep XML, and can retain unknown markup with a warning.
- `corpus normalize --adapter text` creates validated JSONL with stable reviewed
  passage refs or labeled citations, and safely resumes interrupted manifest writes.
- `corpus validate CORPUS [--json]` checks normalized corpus records, identities,
  ordering and canonical text without modifying the input, reporting all findings.

### Changed

- Legacy Vulgate commands reject XML with DTDs/entities, over 64 MiB of input,
  or element depth above 64, without writing output.

### Limitations

- Publication is maintainer-gated; annotation extras remain experimental, and
  corpus/sidecar formats may change before 1.0. No new native Anki evidence is claimed.

## [0.2.1] - 2026-10-14

### Fixed

- Principal-part answer context and plain Personal Notes remain readable in
  Desktop night mode with manually installed reference CSS v4, independently of panel appearance.
- `claims record` rejects structurally invalid authored phrase references before
  saving any batch decisions, preserving previous reviewed answers.
- `phrases export` and `claims inspect --check` reject unsafe generated field controls
  while preserving tab/CR/LF and valid literal text; CSV checks retain embedded CR bytes.
- `phrases` applies the configured palette and light/dark/auto appearance to both
  translation and recognition cards using the manually installed reference CSS v4.
- `claims inspect` preserves escaped literal angle-bracket prose and following
  context in generated-card text for workspace, CSV and supported package inspection.

### Added

- Morphology profiles accept `appearance: auto` with manually installed reference
  CSS v4; light/night toggles are verified in isolated Linux Anki Desktop collections.
- Principal-part answers show individually reviewed German form translations for
  both recipes, with explicit sense/provenance and no added front-side hints.
- Generated principal-part and form-parsing answers offer Latin (default) or German
  grammatical terminology, with preview overrides and explicit legacy profile upgrades.
- `phrases` inspects and saves reviewed deck vocabulary, sense, form and bounded
  pattern selections, then previews explicit translation/self-assessment or form-recognition
  recipes with stable exercise identities, separate combination/answer approvals and offline
  claim inspection, deterministic approved CSV export and managed retained-slot updates.
- `managed` supports separately approved answer/presentation updates on retained
  principal-part, parsing and phrase cards; creation and retirement still require manual resolution.

### Limitations

- Phrase generation is bounded to reviewed preposition–noun, noun–genitive,
  verb–noun and adjective–noun patterns; uncertain readings stay withheld.
- CSV installs no templates/CSS and omission never withdraws cards. Initial import,
  old-layout setup and blocked withdrawal need reviewed manual resolution.
- Native verification is synthetic Linux Desktop only; Mobile, macOS/Windows,
  sync and live collections remain unverified. Optional annotation has unresolved dependency advisories.

## [0.2.0] - 2026-10-08

### Added

- `managed` updates notes you already imported without losing their review history:
  `capture` reads a closed backup, `adopt` records reviewed ownership, `plan` shows
  what would change, `approve` picks individual changes, `emit` writes an
  update CSV for Anki's import, and `observe`/`reconcile` record what Anki actually did.
- Principal-part answers can show individually reviewed German explanations and a
  comparison of the principal parts in a muted or monochrome style, light or dark.
  Choose it in the profile's `morphology` section and paste the reference CSS into Anki.
- `form-parsing` previews and exports reviewed parsing exercises (case, tense, and
  similar) for a separate note type; nothing is accepted automatically.

### Changed

- Profiles can opt in to keeping `|` alternatives and a trailing `poet.` hint from your
  source; forms that stay ambiguous are left off the cards instead of guessed.
- Previews list skipped entries separately from generated entries with warnings.
- Principal-part previews count accepted reviewed and withheld assessed claims separately
  from roles missing claim assessments, with sample denominators and no accuracy claim.
- `managed` refuses decks built with older pre-release note layouts or IDs.

### Fixed

- `managed` rejects unsafe active controls such as NUL before CSV handoff and
  reports backup/freshness attestations and the manual import boundary explicitly.
- `managed plan` flags previously adopted notes missing from a complete destination
  as conflicts requiring review, rather than proposing to create them again.
- `setup --reconfigure` preserves hand-edited morphology settings; explicit morphology
  sections without a version now fail with instructions instead of assuming one.
- `managed approve` can select reviewed keep-destination decisions and tag-ownership
  changes even when the exported text and tags stay unchanged.
- Principal-part previews and answers distinguish linguistic review from unresolved
  source evidence, and count unreviewed fourth roles as generated-entry warnings.
- `managed` JSON output escapes hidden terminal control characters without changing
  the actual text.

### Limitations

- `managed` content and tag-only updates passed Anki Desktop 26.09.3's import dialog
  on test data with [specific settings](docs/managed-csv-desktop-verification.md), not
  arbitrary clients/collections. Skipped effects stay unresolved after observation.
- No command yet exports your current Anki state for `managed plan`; you build that
  JSON from a closed full backup ([guide](docs/destination-snapshots-and-file-transport.md)).
- `managed` cannot change card front/back text, so cards already in study don't get the
  new explanations or themes that way.
- Reviewing explanations and fourth-form (PPP vs. supine) labels currently needs the
  Python API; decks built only with the CLI leave both out.
- Explanation, theme, and `form-parsing` cards passed display checks only on Anki
  Desktop 26.09.2 and AnkiMobile 25.09 with test notes; the static comparison stays
  the default.
- Experimental annotation extras still include urllib3 2.7.0 with two high and one
  moderate network advisories; avoid untrusted downloads or proxy-sensitive use.

## [0.1.1] - 2026-10-04

### Added

- Validate and preview authored JSONL notes without changing files, with whole-file
  diagnostics, duplicate merging, and filters by kind, section, reference, and tag.
- Export selected authored vocabulary, form, and QA notes as repeatable Anki CSVs;
  edits retain note identity and Personal Notes stays unmapped on re-import.
- Extract Markdown study notes with the repository agent skill; review stable keys,
  preserved skip decisions, and new/changed/missing items in a validated preview.

### Fixed

- CSV exports preserve existing output and state files when temporary staging
  fails, including disk-full errors before all files have been staged.
- Authored Anki cards preserve CRLF, CR, and LF line breaks in content and
  citations, including after import and edited re-import.
- Authored validate, preview, and export diagnostics and successful export paths
  display terminal controls as visible escapes without changing file destinations.
- Authored imports reject lone Unicode surrogates with line and field diagnostics
  before selection or export, while preserving valid non-BMP Unicode.

### Limitations

- Import into Anki is manual; back up before updates and leave Personal Notes
  unmapped. Forced termination, power loss, and concurrent exports are not protected.
- Anki may normalize Unicode and remove NUL characters; authored grammar and
  translations need human review. This release is on GitHub, not PyPI.
- Experimental annotation extras lock urllib3 2.7.0, affected by two high and one
  moderate security advisories; the default authored-note workflow does not install it.

## [0.1.0] - 2026-10-02

First release: turn an existing Latin deck into German principal-part study cards
and export them for import into Anki, without modifying the source.

### Added

- Inspect CSV, APKG, and COLPKG sources and save reusable profiles with assisted
  field suggestions and explicit confirmation of uncertain mappings.
- Preview and generate principal-part completion and recognition cards, grouped
  under one note with shared personal notes and independently scheduled cards.
- Export repeatable Anki-import CSVs with stable note identities for matching on
  reimport; source files stay unchanged and `Personal Notes` stays unmapped.
- Review skipped or ambiguous entries and missing forms before export; withhold
  affected notes when regeneration would remove previously exported cards.
- Set up Anki using reference templates and first/repeat import guidance;
  pre-release note models require explicit review rather than silent conversion.

### Limitations

- Import into Anki is manual. Back up before updating: imports that change managed
  content can replace destination-only tags; there is no live collection merging.
- Legacy splitting/APKG mutation, annotation, Ollama analysis, and corpus cloze
  workflows remain experimental. This release is available on GitHub, not PyPI.

[Unreleased]: https://github.com/fmueller/latinitas-cards/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/fmueller/latinitas-cards/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/fmueller/latinitas-cards/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/fmueller/latinitas-cards/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/fmueller/latinitas-cards/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/fmueller/latinitas-cards/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/fmueller/latinitas-cards/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/fmueller/latinitas-cards/releases/tag/v0.1.0
