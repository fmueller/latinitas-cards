# Mutation testing

Latinitas Cards uses mutmut to check whether tests notice changes in Python
behavior. It is an on-demand development aid. It supplements ruff, mypy and
pytest, and no CI job or release depends on it.

## When to use it

Run it when you change logic in a module that unit tests cover, or when you want
to know whether a specific guard is tested. Read each surviving mutant and add a
test only when it shows a missing observable check. There is no score target.

## Commands

```bash
# Mutate source modules changed from main, tested by tests/unit.
mise run test:mutate

# Compare with another ref.
BASE=origin/main mise run test:mutate
```

The run uses the merge base, maps changed files to exact module names and ignores
unrelated cached outcomes. One changed module with 252 mutants took 13 minutes on
two CPUs, including preparation. The command removes `mutants/mutmut-stats.json`
first, so that mutmut rebuilds its map from tests to mutants without discarding
other results. Unchecked, interrupted or unknown outcomes fail the command.
Survivors do not.

`tool.mutmut` selects `tests/unit` and mutates only lines those tests execute.
A module without such lines reports missing results, which is not evidence about
its tests. For modules covered by integration tests, select the few tests that own
the behavior in a disposable copy. [The scoped adapter](../mutation/setup.md) has a
worked example.

`tool.mutmut.also_copy` lists repository files that tests read inside mutmut's
sandbox. Keep it in sync with `tests/unit/mutation_config_test.py`. Copy
directories rather than nested files, because mutmut does not create parents.

## Why there is no full campaign

Until December 2026 a weekly workflow mutated every module against the whole
suite in eight shards. It was retired because its cost outgrew its use:

- Of its last 12 scheduled runs, one succeeded.
- The complete run on 2026-10-24 left 5,655 of 24,501 mutants undetected. No task
  followed up on them. Fixing the campaign itself took several.
- By 2026-12-22 the code had 60,299 covered mutants. Small random samples put a
  full run at roughly 1,100 four-core hours. The eight shards had about 20 left
  after their baselines.

Scoped runs did pay off: a 10-minute run of one reader found a missing rejection
test. Reconsider a scheduled run only if its results have an owner and it fits in
an hour.
