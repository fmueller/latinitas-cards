---
id: T-211-propose-cited-morphology-and-reuse-reviewed
title: Propose cited morphology and reuse reviewed calibrations
status: completed
priority: high
spec_ref: specs/v0.5.1.md#evidence-proposals-and-reviewed-calibration
dependencies:
    - T-210-round-trip-individually-attested-claim-review
    - T-213-retain-checkpoints-and-valid-reviews-across
    - T-291-approve-calibration-reference-and-evaluation
    - T-188-check-mapped-deck-evidence-with-latin-rules-and
    - T-190-gate-complete-card-assertions-on-accepted-evidence
updated_at: "2026-12-27T15:45:02Z"
---

# T-211-propose-cited-morphology-and-reuse-reviewed Propose cited morphology and reuse reviewed calibrations

## Description

Deliver FR-2's cited proposals through v0.5.0 rules and evidence adapters, using the
reference or user-supplied schema approved in T-291. No second store. Nothing becomes
accepted in this task; T-293 owns calibration.

## Acceptance

- Propose segmentation, explanation and form translation with citable source locator,
  version/checksum, value and applicability binding. Missing coverage stays
  unsupported; proposals never imply acceptance.
- Proposals appear in the review sheet from T-210 and can be accepted or rejected
  individually there. Translations need their own evidence.
- Irregular, out-of-scope, contradictory and reference-missing fixtures show no
  proposal, with a reason.
- Source or reference changes invalidate affected proposals and decisions only;
  `claims inspect --check` fails closed.
- T-291 approved the reference and scope in decisions 2 to 4 of
  `docs/v0.5.1-calibration-plan.md`. Apply its strict rule, pattern and fixed explanation
  texts: Lewis & Short and Bennett, regular verbs like `laudāre` with long marks. A PPP is
  explained only if the dictionary marks the verb as transitive.
- Translations stay unsupported, with the reason, because the reference has no German
  meanings.
- Role-name claims keep their evidence and fingerprints, so existing decisions stay valid.
  Where a learner has already decided on a split or an explanation, suggest nothing.
- The verb table is a separate file with the licence, credit and extract note that the plan
  lists under "Rights". It can be built again from the pinned source and gives 1,185 verbs.

## Verification Notes

Use approved references and contrasting positive/negative fixtures; inspect provenance
and drift.
Run the mandatory ruff → mypy → pytest chain. Follow the spec's compatibility,
evidence and permission requirements.

## Implementation Notes

Delivered 2026-12-27: suggestions only. Calibration stays off, as T-291 decided; nothing of
decisions 5 to 8 or of the "Receipt path" additions was built.

- `references/lewis-short-verbs.tsv` holds the 1,185 verbs with their entry numbers and the
  licence header. `scripts/build-verb-table.py SOURCE --check` compares it with the pinned
  source. The first build gave 1,180, because five headwords such as `rē̆-clāmo` have a hyphen
  after a vowel with two marks; reading such headwords was corrected, the rule was not.
- `cited_morphology.py` applies the rule and gives the splits and explanations, or a reason.
  The evidence names the entry with the source digest, and each section of Bennett with the
  digest of that section.
- `principal_review` keeps the empty claims with their fingerprints and shows a suggestion in
  their place if no stored entry names the claim. A decision on a suggestion is stored under
  the fingerprint of the suggestion. No stored format changed.
- If a parsing setting changes another form of the verb, a decided suggestion stays. If both
  the empty claim and the suggestion are decided, a rejection counts; `claims record` refuses
  an acceptance that would not count.
- `claims record`, `import-review` and `archive-stale` now read the deck under the lock of the
  decision file, because the file decides which claims a deck shows.
- `claims export-review` reports the number of suggestions and the reasons. With `--json` it
  has the new keys `suggested`, `without_suggestion` and `translations`, and `nominals` and
  `stale_rejections` where they apply. Decks with nouns and adjectives only keep their output.

Known limits, in the guide: a stale entry does not record its claim (contract D23), so a
suggestion can appear where a stale rejection, or a stale text that does not name the verb,
was meant. A stale text holds back a verb whose stem is also another word in it, such as
`para`; archiving the text releases the verb.

### Follow-up after the independent check

Changed 2026-12-27, after 493288b:

- `VERB_TABLE_SHA256` checks the whole table, so a table that is cut off is damaged and not merely
  shorter. `scripts/build-verb-table.py` writes the table and this digest. The digest is not part
  of the evidence, so one changed row still affects only its verb.
- While a reference that the suggestions of a deck need is missing or damaged,
  `claims archive-stale` lists the stale entries but archives none. This command, `generate`,
  `claims inspect --check` and `claims export-review` name the cause (`reference_unavailable`).
- An entry that only the tag filter, the word class or disabled nominal cards hide no longer holds
  a suggestion back, because `archive-stale` does not list it. `export-review` no longer counts
  such rejections. `readings` moved to `review_adapters.py`, which needs it for this.
- If two acceptances cancel each other, so that an accepted suggestion or a rejection from before
  a parsing setting changed counts instead, `archive-stale` refuses to archive only one of them
  and names the entries to archive together.
- The guide says which text an archived entry keeps, that some claims of a verb can still have a
  suggestion, that a stale rejection needs `--entry`, and that the dictionary can be wrong.

Review of the follow-up, again at the high tier with an independent verifier: no blocking
finding. Fixed: the cause was not named for verbs that a setting hides or refuses; the notes were
read twice; archiving one of two cancelled acceptances could replace an earlier rejection; and a
custom `--manifest` was ignored. The last two fixes were checked by the review coordinator only.
Left as it was: two own texts on a claim without a suggestion can still be archived one by one,
also below an earlier rejection. The note of the entry warns, and the guide says so.

Checks of the follow-up on its final code, Python 3.14: Ruff and mypy pass; 2,991 cases passed
in the files listed under "Checks"; with terminal colours on, the 79 cases of the two changed
test files passed; `scripts/check-dist.sh` and `build-verb-table.py --check` passed. The guide was
reworded after that run; no test reads it. The full suite is left to CI. On 1,185 verbs with a
stale entry, `claims export-review` still takes 22 s. With a tag filter and stale entries,
`generate` and `export-review` take about twice as long as before (300 verbs: 13 s and 11 s).

### Review

Independent `conventional-review` at the high risk tier: a coordinator, five specialists and
an adversarial verifier on the final code, who refuted none of seven claims. Fixed: a decision
on a suggestion was lost if a setting changed another form; `claims record` reported success
for a decision that did not count; an old rejection won over a newer decision on the current
form; the deck was read before the lock; stale texts were matched too widely and too
narrowly; and a message recommended `donāre` where the table has `dōno`. No blocking finding
is open. The comment-hygiene pass was skipped because `uncomment` is not installed.

### Checks

On the final code, Python 3.14. The full suite did not run locally, as the maintainer decided
for this loop; it is left to CI, also for Python 3.13.

- `uv run ruff check` and `uv run mypy` pass.
- 2,978 cases passed: all unit tests and 37 integration and E2E files, among them the golden
  replays, the nominal, verb parsing, stream, checkpoint, sheet and relationship tests, and
  `interaction_test.py`, `corpus_output_test.py` and `cli_test.py`.
- With terminal colours on, the 109 cases of the three changed test files passed.
- `scripts/check-dist.sh` passed; the wheel contains the table.
- Every command of the new guide section ran as printed. Front and back of the `laudāvī` card
  were rendered in German and English from the CSV and inspected.
- On 1,185 regular verbs, `claims export-review` takes 9.2 s (9.0 s before), and 23 s (20 s
  before) if the file holds a stale entry.
- 2026-12-27T15:45:01Z: verification pass
