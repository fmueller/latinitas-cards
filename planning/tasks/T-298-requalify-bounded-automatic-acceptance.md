---
id: T-298-requalify-bounded-automatic-acceptance
title: Requalify bounded automatic acceptance
status: in_progress
priority: medium
spec_ref: specs/v0.5.1.md#delivery-and-acceptance-plan
dependencies:
    - T-216-accept-deck-follow-up-workflows-with-linguistic
updated_at: "2026-12-31T21:00:38Z"
---

# T-298-requalify-bounded-automatic-acceptance Requalify bounded automatic acceptance

## Description

Restore v0.5.0's bounded German automatic acceptance on the final v0.5.1 code. Its three
enabled policies name the v0.5.0 package digest, so every later code change withholds
those cards by design. Keep the same nine cards, recipes and scope; this is not a wider
qualification. Recompute the member commitments, which include the package digest, and
show that only their code-derived parts changed.

## Acceptance

- Start only after T-216 accepts the final code. Repeat the affected checks that
  `specs/v0.5.0.md#bounded-german-practical-acceptance` requires after an executable
  change: contract review, green exact-head CI, exact binding, and independent ordinary
  export and refusal checks.
- Obtain the maintainer's explicit authorization for the exact new implementation digest
  and policy digests. The 2026-12-22 decision to requalify is not that authorization.
  Block this task until the maintainer answers.
- Change only `acceptance_registry.py` in the package. Add new policy revisions with
  `supersedes: null` and keep the existing records unchanged; the validator accepts
  `supersedes` only for the same policy digest. Do not rewrite old hashes.
- The nine previously eligible cards export again in a fresh ordinary run, and E10 stays
  refused. Unrelated decisions and output are unchanged. Import them once natively with
  T-297's kit, because they were withheld while T-216 ran.
- Tell users that saved profiles naming the old policy revision need the new one.
- If evidence, private inputs or library resources are unavailable, or authorization is
  refused, leave the cards withheld, record why and give T-217 the limitation text. That
  result completes this task. A defect introduced by v0.5.1 does not: return it to the
  owning task and rerun T-296, T-216 and this task as affected.

## Verification Notes

Follow `docs/v0.5.0-bounded-acceptance.md`. Use disposable installed copies for
withdrawal and invalidation probes. Any later code change makes this evidence stale.
Run the mandatory ruff → mypy → pytest chain. Follow the spec's compatibility,
evidence and permission requirements.

## Implementation Notes

**The nine cards are accepted automatically again.** The maintainer approved the exact digests and the new IDs on
2026-12-31, and commit `f4178ed` installs the records. The task stays open until CI on that commit is green.

### Result

- Candidate `04f8ea6bbfcef30432bdf18b2fdcc5d05f2cc06f`, implementation digest
  `0ab98ed6c576f1ec7765615ea6cce5be36c9793d953732f7cc5d56e159c76cea`, green in
  <https://github.com/fmueller/latinitas-cards/actions/runs/52832456764>. The kit commit `5315dcd` changes only
  the acceptance kit, its test and its guide.
- Without new records the candidate withholds all ten cases with `stale_evidence` and exports nothing.
- With a package built from `f4178ed`, a fresh ordinary run exports exactly the nine cards.
  E10 (`magnīs`) stays refused with `unsupported_policy_scope`, as in v0.5.0. A repeated export returns the same
  receipt; a new export of one card per policy wrote the same bytes.
- For each of the nine cards one value in the commitment differs from v0.5.0: the digest of the presentation
  configuration. It names the analyzer configuration, which contains the package digest. German prompt, answer and
  learning content, assertions, evidence and scope cells are the same. The exported rows differ only in the fields
  Acceptance Data and Acceptance Receipt.
- Unrelated output: 15 commands on synthetic decks and delegated decisions gave the same output with and without the
  new records, except for the time, ID and path of one new export receipt.

### Authorized records

| Policy ID, revision 1 | Policy SHA-256 | Cards |
| --- | --- | --- |
| `v051-bounded-de-20261231-noun_declension` | `868b7b7cb2d5971f30e7f55e37427a7d9e1db5d9a2ebe29aaabb3c1043599e32` | 6 |
| `v051-bounded-de-20261231-verb_production` | `0c2ff5edd68bc095057e820fd031ba0f976e22c0ebb7cf5830570a1a1f71c20b` | 2 |
| `v051-bounded-de-20261231-adjective_declension` | `f0bae867562611863a5c45634daa027a8c40b6f30d687fa580fb460b89e5c4ef` | 1 |

- Evaluation report `d4593f8633533cf7524571c2c20b493336575e463e758d1b30aa83b1a32f9255`, cohort manifest
  `0900bbf520bff4b682e654e5b0e037e5785fed66c05dae9e731a2e31da82202f`, criteria
  `8938201c0d60c97758cb7ba8615a2ca46ae3f8f952ff36cf3d014a4b98b367b6`.
- Against the v0.5.0 records, the ID and the digests for checker, comparison, versions, criteria and members differ.
  Scope, support registry and the contract text in the criteria are the same. The four existing records stay as they are.
- **The records have new IDs with revision `1`; the acceptance text above asked for new revisions.** The maintainer
  approved this. `deck_evidence.py` always looks a policy up with revision `1`, so revision `2` stops runs of profiles
  that have phrase recipes, with `unknown_policy`. Profiles with only form recipes, such as those of the nine cards,
  do not reach that lookup and also work with revision `2`. This was run for E01–E05; for the others it follows from
  the code. Changing the lookup would change the package digest and make T-296 and T-216 stale. It
  has to change before anyone raises the revision of a policy that phrase profiles name; no task exists for it.
- The bound evaluation report says that every profile policy is looked up under revision `1`. That sentence is too broad
  for the same reason. The report stays as it is, because the authorized records contain its digest.
- Authorization: the maintainer wrote on 2026-12-31 at 20:59:16 UTC "I approve the three fingerprints and the new names,
  install them", in answer to a question that listed the three policy digests and the implementation digest.
  `approved_by` names this instruction and the coordinator's binding. It claims no personal review of cards or Latin.
- `acceptance_registry.py` is the only changed file of the package. Its change only adds lines; the four existing records
  are byte-identical. The new records differ from the reviewed proposal only in `approved_by` and `approved_at`.

### Refusals

Run with the package built from `f4178ed`. E01 is a noun, E07 a verb, E09 the adjective.

| Change | Cards | Result |
| --- | --- | --- |
| Records withdrawn, in a disposable copy | E01, E07, E09 | `policy_withdrawn`, 0 cards exported |
| A comment added to one package file, in a disposable copy | E01, E07, E09 | `binding_mismatch`, 0 cards exported; exported again after restoring the file |
| Source file changed after the run | E01, E07, E09 | The command stops and names the changed file |
| Source changed without a new input binding | E07 | The run stops with `stale phrase input binding` |
| The card's own source record changed, with a new binding | E01, E07, E09 | `unsupported_policy_scope` |
| Objective evidence changed | E01, E07, E09 | `unsupported_policy_scope` |
| Target changed: number, number, gender | E01, E07, E09 | `unsupported_policy_scope` |
| Presentation changed | E07 | `unsupported_policy_scope` |
| Macron removed from the cue in the source, with a new binding | E01 | `unsupported_policy_scope` |
| Stored decision, analysis or a cited artifact changed; cited artifact missing | E01, E07, E09 | `stale_evidence`, and the export stops |
| Model file changed; missing | E07; E09 | The run stops and names the file |
| `--analysis-config` file of v0.5.0 | E09 | The run stops: the configuration does not match |
| Profile names the v0.5.0 policy | E01, E07, E09 | `stale_evidence` |

The unchanged E01, E07 and E09 were exported as controls. For the first two rows, a run that was already exported
refuses a further export until it is reconciled. With its saved selection removed, the export writes a CSV without cards.
After a new row for another word, the existing run stops as well. With a new binding and a new run each of the three cards
is accepted again, because the commitment covers only the card's own source record, as in v0.5.0. Artifacts and stage records of
intermediate stages that the decision does not cite can change without effect on the card.

### What users must know

T-217 owns the guide, the release notes and these steps:

- A saved profile that names a v0.5.0 policy still loads, but its cards stay withheld with `stale_evidence`. **The report
  then advises to resume or rerun, which does not help.** The user has to:
  1. replace `policy.id` and `policy.sha256` in the profile with the values of the table above;
     `policy.version` stays `1`;
  2. run `pipeline confirm-layout --installed` again if the profile has a new path;
  3. start a new run. Reviews belong to their run and do not carry over.
- A saved `--analysis-config` file from v0.5.0 is refused, because it contains the old package digest. Leave the option
  out, or create the file again.
- Going back: v0.5.0 refuses a profile that names a `v051-…` policy with `unknown_policy`. Put the
  old `policy.id` and `policy.sha256` back and start a new run.
- Human and delegated review do not depend on these records.
- Documents that T-217 has to correct: `docs/agent-cli-contract.md:487` names only `v050-disabled` as installed, and
  `docs/provider-boundary.md:6` has the same gap. `docs/grammar-pipeline.md:9-14`,
  `docs/v0.5.0-workflows.md:3-7` and `docs/pipeline-export-handoff.md:68-70` send readers to the v0.5.0 digests.

### Native import

N1–N4 of the kit ran in Anki Desktop 26.09.3 with a new kit whose candidate is `f4178ed` and with the nine CSV files of
the fresh run above. Scripts operated the import dialog and the reviewer.

- N1–N3: each import added one new note and updated none. `nine` printed `PASS`.
- N4: front and back of all nine cards match the guide's table in the light and the dark theme, compared by script and
  from pictures. No front shows the answer or the panel. The panel is closed until it is clicked. For the opened panel
  only that it opens and does not overflow was checked, because its text is private.

### Checks

- Ruff and mypy passed. The 34 test files that read the registry, list its policies, compute the package digest or scan
  the package sources passed: 1550 tests, none skipped. No test had to change. In this loop CI replaces the local full suite.
- Independent review of the registry commit: no blocking finding. It recomputed all digests, and only the nine
  commitments gain authority. The coordinator's own fresh run and refusal checks before the authorization agreed.

### Still open

**CI on `f4178ed` is pending**: <https://github.com/fmueller/latinitas-cards/actions/runs/53044311048>. The task is
completed only after that build is green.

