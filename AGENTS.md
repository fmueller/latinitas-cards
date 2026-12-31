# Repository Guidelines

## Project Overview

Latinitas Cards is a Typer CLI for Latin Anki workflows. It supports deck profiles,
principal-part card generation, authored-note import, managed CSV updates, reviewed
form parsing, and experimental deck inspection, splitting, annotation, and corpus-based
cloze generation for CSV + Anki package inputs.

Current command set:
- `inspect`: inspect note types/fields in `.apkg`/`.colpkg`
- `split`: split multi-form notes into one-note-per-form
- `annotate`: add CLTK-based annotations
- `cloze`: generate corpus-based cloze examples from text or parallel corpora
- `preview`: preview principal-part cards (`--profile`) or experimental Vulgate clozes (`--usfx`)
- `generate`: export principal-part CSV (`--profile`) or experimental Vulgate clozes (`--usfx`)
- `validate`: validate corpus/input integrity
- `setup`: inspect a source and confirm a reusable deck profile
- `reference-setup`: print the note type to create in Anki by hand
- `claims {list,record,export-review,import-review,archive-stale,inspect}`: review claims, one by one or
  in a spreadsheet, and check exported cards
- `streams {confirm,list,recover}`: one checkpoint and decision file for several exports of a collection
- `authored {validate,preview,export,review-request,record-delegated}`: import authored JSONL notes
- `managed {capture,adopt,plan,approve,emit,observe,reconcile}`: offline managed CSV update handoff,
  including approved cards for disabled slots
- `form-parsing {preview,export}`: reviewed contextual form-parsing exercises
- `phrases {inspect,select,generate,recipes,preview,export,plan}`: reviewed phrase exercises
- `pipeline {validate,adapt,run,resume,stage,cancel,reconcile-call,campaign,report,preview,export,handoff}`:
  grammar cards from an evidence store
- `pipeline {review-packet,review,review-request,record-delegated}`: human and delegated review of those cards
- `pipeline {migration-plan,confirm-layout}`: optional answer layout with acceptance details
- `delegation {create,extend,revoke,show,reauthorize}`: mandates for delegated agent review
- `curated {validate,preview,review,export}`: curated cards that always need a person's approval
- `corpus {normalize,validate,show,config}`: normalized corpora
- `annotations {segment,inspect,plan,approve,apply,import-translations}`: corpus annotation sidecars
- `policy validate`: validate an annotation routing policy
- `corpus-cards {select,deselect,preview,export,inspect,plan}` and `corpus-cards profile validate`: cards
  from reviewed corpus annotations
- `terminology upgrade`: upgrade a legacy profile without terminology

## Architecture

Code lives in `src/latinitas_cards/`.

- `cli.py` contains shared/domain logic and the Typer app instance.
- `commands/` contains one module per command. Older commands (`inspect`, `split`,
  `annotate`, `cloze`, `validate`) are thin re-exports of a `*_impl` callback in
  `cli.py`; `preview` and `generate` re-export theirs from `principal_parts.py`, which
  also holds the `--profile` helpers and calls `cli.py` for USFX input; newer command
  groups implement Typer sub-apps (`authored.py`, `managed.py`, `form_parsing.py`) or
  re-export a domain module (`setup.py`).
- Domain modules (`cards.py`, `profile.py`, `sources.py`, ...) sit beside `cli.py`.
- `__main__.py` is the CLI entry module.

### Refactoring Direction

Don't grow `cli.py` further: put new command implementations and domain helpers in
focused modules, and move an existing `*_impl` out of `cli.py` when you
substantially change it.

## Runtime Prerequisites

Some features need runtime resources beyond package installation:

- `annotate` depends on CLTK/Stanza Latin resources. CLTK ships in the optional
  `annotate` extra (`uv sync --extra annotate`, CPU-only PyTorch) or the highly
  experimental conflicting `annotate-gpu` extra (CUDA PyTorch). The default dev
  environment and CI run without either, so tests must not import CLTK.
- Optional LLM/Ollama analysis requires a running endpoint when enabled.

If a command fails due to missing runtime resources, treat it as an environment/setup
issue first, not necessarily a code regression.

## Project Structure

- `src/latinitas_cards/`: application package
- `src/latinitas_cards/cli.py`: shared parsing/input/annotation/cloze logic
- `src/latinitas_cards/commands/`: command callback modules
- `tests/unit/`: unit tests
- `tests/integration/`: in-process CLI and multi-component workflow tests
- `tests/e2e/`: real CLI subprocess workflows and golden replays
- `data/`: sample corpora/deck artifacts
- `specs/`: versioned release specs (`specs/vX.Y.Z.md`, index in `specs/README.md`)
- `planning/`: Taskrail tracked work (`STATE.md`, `tasks/`, `artifacts/`)
- `scripts/check-*.sh`: commit policy guards, each with its own `*-test.sh` suite
- Root configs: `pyproject.toml`, `mise.toml`, `lefthook.yml`, `.github/workflows/*.yml`

## Tracked Work (Taskrail)

Planning and task state live in the repo, managed by the `taskrail` CLI.

- `specs/` — versioned specs. Releases through v0.5.0 are complete;
  `specs/v0.5.1.md` is active for nominal cards, claim review sheets, verb parsing,
  stable checkpoints, meaning presentation and delegated review. Activate later
  specs through Taskrail.
- `planning/STATE.md` — current focus, blockers, next action.
- `planning/tasks/` — one file per task, each linked to a spec heading via `spec_ref`.
- `planning/artifacts/` — verification artifacts, gitignored.

The v0.5.1 loop follows the approved spec and its design/acceptance prerequisites.
T-207 records the maintainer's approval of the exact shared contracts drafted in T-206
(`docs/v0.5.1-contract-proposal.md`); changing them needs a new maintainer decision.
T-291 records the maintainer's decision on `docs/v0.5.1-calibration-plan.md`: cited
suggestions are approved, calibration is not evaluable and stays off. T-298 records the
maintainer's authorization of 2026-12-31 for exact policy digests. Only the maintainer
decides these. Activation does not authorize publication, and v0.5.1 has no publication task yet.
Preserve v0.4.0's Fixed Contracts and exclusions for existing workflows;
German deck-first output stays byte-identical to the T-154 characterization goldens.

```bash
taskrail status                 # current snapshot (read-only)
taskrail next                   # deterministic next eligible task
taskrail start <task-id>        # mark active (one task at a time)
taskrail verify <task-id>       # write verification artifacts
taskrail complete <task-id>     # mark implemented
taskrail block <task-id>        # record a blocker
taskrail validate               # check structure and state
taskrail coverage               # spec coverage / orphan / drift signals
```

Do not hand-edit `planning/STATE.md`; go through the CLI. New work needs a task
(`taskrail task new --title ... --area <spec-anchor>`) so no change bypasses a spec heading.
Run `taskrail verify`/`complete` only after the mandatory ruff/mypy/pytest chain passes
(or, inside an integration-owned package, the focused gates described under Local
Validation), and never paste a concrete `planning/artifacts/...` path into a committed
note — `validate` rejects committed references to gitignored artifact paths; cite the
verify run timestamp.

Repo-agnostic tracked-work skills are installed under `.claude/skills/` and `.agents/skills/`
(`taskrail init --with-skills`).

## Build, Test, and Development Commands

Use uv for environment and task execution. `mise.toml` pins the rest of the toolchain.

- `mise run setup` (pinned tools, `uv sync --locked --dev`, `lefthook install`)
- `mise run check` (full local gate, mirrors CI)
- `uv sync --locked --dev`
- `uv run pytest -v`
- `uv run pytest -v tests/unit`
- `uv run pytest -v tests/integration`
- `uv run pytest -v tests/e2e`
- `uv run pytest tests/integration/cli_test.py`
- `uv run pytest -k "test_name"`
- `uv run ruff check`
- `uv run ruff check --fix`
- `uv run ruff format`
- `uv run mypy`
- `uv run latinitas-cards --help`

## Coding Style & Naming Conventions

- Python target: `>=3.13,<3.15`; keep 3.13 compatibility.
- Ruff rules: `E, F, UP, B, SIM, I`; line length `120`.
- Format with `ruff format` and sort imports via ruff's `I` rule; this project does not use black or isort.
- mypy strict mode; type public functions and non-trivial internals explicitly.
- Use snake_case for functions/variables and lowercase module names.
- Keep modules focused and composable.
- Test files must be named `*_test.py`.

## Testing Guidelines

- Framework: `pytest`. `pytest-cov` is not a dependency, so don't pass `--cov`; no custom
  markers (e.g. `pytest.mark.unit`) are registered, so don't add them.
- Put isolated parser/model/helper tests in `tests/unit/`, in-process CLI and
  multi-component workflows in `tests/integration/`, and full CLI subprocess
  workflows in `tests/e2e/`. Classify mixed modules by their broadest boundary;
  a subprocess testing only a utility or import contract is integration, not E2E.
- CI runs unit → integration → E2E on Python 3.13 and 3.14; a failed stage blocks
  later stages. `uv run pytest -v` still runs all three locally once.
- E2E tests use disposable inputs, exercise the real CLI, and check output content
  and input preservation. Browser rendering and live Anki acceptance require
  optional tooling and are not guaranteed by the offline E2E job.
- Add regression coverage for:
  - USFX parsing and normalization,
  - APKG/COLPKG import/export behavior,
  - split heuristics,
  - annotation fallback/error paths,
  - cloze difficulty/translation-column handling,
  - CLI command registration and option behavior.

### TDD Requirement for Refactors

For non-trivial refactors (especially module splits), use red/green TDD:

1. Add/adjust a test that demonstrates the target structure/behavior (`RED`).
2. Implement the smallest refactor to make it pass (`GREEN`).
3. Clean up while keeping tests green (`REFACTOR`).

### Local Validation During Development And Before Delivery

During implementation and review fixes, run the affected tests and relevant lint,
type or guard checks first. Do not rerun the whole suite after every edit,
simplification pass, review comment or commit.

Before declaring code changes ready to commit/push or running Taskrail
`verify`/`complete`, run this exact chain on the final code state:

1. `uv run ruff check`
2. `uv run mypy`
3. `uv run pytest -v`

If any command fails, fix it, run the affected checks, then rerun the **full chain
from the start**. Later code, test, dependency or executable configuration changes
invalidate that final result. Commit metadata and documentation/planning-only edits
do not require repeating the full gate when its executable inputs are unchanged,
but changed documentation/data consumed by tests invalidates those test results:
rerun the affected contract tests before reusing the remaining evidence.
Record which final code state was tested and distinguish passed from skipped checks.

Exception for a spec-named package with an integration owner, such as the
rules-first package T-258–T-265 (see `specs/v0.5.0.md#whole-spec-acceptance-and-final-checks`):
each worker uses implementing-changes with focused tests, relevant lint/type/guard
checks, simplification and independent review, then commits, verifies and
completes on that evidence with integrated acceptance recorded as pending. The
integration owner (T-265 for that package) runs the full chain above on the
final combined code and owns exact-head CI; workers do not rerun the whole
suite or wait for per-task CI. Every push gets a CI subscription, and package-caused
red CI is assigned to an owner immediately; a dependent worker on the same files
must not treat its baseline as sound while that failure is unowned. Hooks stay
installed and are never bypassed. For package workers this exception overrides the
installed implementing-changes push-time widening to the full suite; do not edit
the synced skill. Example receipt: "Focused checks passed on
<revision>; integrated Ruff → mypy → pytest and exact-head CI pending with T-265."

Documentation/planning-only work needs relevant structural checks and affected
documentation/spec contract tests, not the entire Python suite. Run
`git diff --check` and `taskrail validate` when planning, specs or Taskrail config
changes. Changes to executable examples, fixtures, packaging or runtime inputs
are not documentation-only merely because of their location.

Pre-commit retains staged-file ruff/format checks, whole-project mypy for Python
changes, Taskrail validation and policy guards. Pre-push checks attribution and
author identity only; it does not rerun pytest. CI validates direct pushes to
`main`, but runs after the push and does not replace the final local code gate.

## Commit & Pull Request Guidelines

- Coding agents must run `mise run setup` (or `lefthook install`) before creating
  their first commit in a worktree; do not assume the hooks are already installed.
- Use Conventional Commits with imperative subjects. Types: `feat fix refactor
  docs test chore build perf ci`.
- Include a descriptive body after the subject, wrap body lines at 72 characters,
  and suffix tracked-task subjects with the short key, for example `(T-001)`.
- Never add attribution trailers: no co-authorship line, no agent session or
  thread trailer, and no session link. `scripts/check-attribution.sh` is the one
  policy the `commit-msg` and `pre-push` hooks both apply.
- Commit under the maintainer's git identity. `scripts/check-author.sh` refuses
  an agent author in `pre-commit` and again in `pre-push`.
- Keep commits focused and atomic (code + tests together).
- PRs should include:
  - concise behavior summary,
  - linked issue(s) when applicable,
  - validation evidence (`ruff`, `mypy`, `pytest`).
- If CLI output changes, include a short before/after example.

## Changelog Guidelines

- Keep `CHANGELOG.md` user-focused: describe what users can do, what changed for
  them, or which observable problem was fixed. Lead with the command or capability.
- Use short, one- or two-line bullets and fold related changes into one entry.
  Omit internal refactors, tests, CI/toolchain work, dependency noise, task IDs,
  verification evidence, and implementation mechanics; keep those in task notes,
  focused docs, or commit messages.
- Use `Added`, `Changed`, `Fixed`, and `Limitations` sections only when useful.
  Include practical safety limits, but do not duplicate the spec's exclusions.
- Put pending changes under `[Unreleased]`. At release time, move them under
  `## [<version>] - YYYY-MM-DD`, leave an empty `[Unreleased]` section, and update
  release/comparison links. GitHub release notes should follow the same concise style.
