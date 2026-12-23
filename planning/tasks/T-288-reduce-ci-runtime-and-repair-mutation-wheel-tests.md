---
id: T-288-reduce-ci-runtime-and-repair-mutation-wheel-tests
title: Reduce CI runtime and repair mutation wheel tests
status: todo
priority: medium
spec_ref: specs/v0.5.0.md#whole-spec-acceptance-and-final-checks
dependencies: []
updated_at: "2026-12-12T21:05:21Z"
---

# T-288-reduce-ci-runtime-and-repair-mutation-wheel-tests Reduce CI runtime and repair mutation wheel tests

## Description

Reduce integration wall time for the whole-spec checks and keep mutation testing
at a cost its results justify. Keep the same tests in ordinary CI and both Python
versions. Leave application and layout code alone.

The task first aimed to restore the weekly full campaign. On 2026-12-22 the
maintainer delegated the cost decision, and the campaign was retired in favour of
on-demand runs. `docs/mutation-testing.md` records the reasons.

## Acceptance

- Exercise the isolated wheel under instrumentation and with ordinary runtime
  dependencies. Keep all reference integrity checks and isolated imports.
- Remove the weekly campaign with its sharding and summary code. `mise run
  test:mutate` stays, uses the unit tests and still fails on interruption,
  unchecked mutants or missing results.
- Compare integration timings and test identities on Python 3.13 and 3.14.
  Confirm the full build on hosted runners.

## Verification Notes

- Base 8a54767. In run 47739957226, generation took 78 to 103 minutes.
  Six shards exhausted the two-hour job limit while gathering statistics.
  Shards 5 and 6 failed because the isolated wheel lacked mutmut.
- Reproduced the missing import locally. With the fix, the wheel test passed
  statistics and clean checks in disposable copies using the same 18 files
  per shard as jobs 5 and 6. One selected canonical mutant survived and one
  identity mutant was killed. These probes are not full-shard results.
- On two local CPUs, 16 integration cases (public controlled families, drills,
  disabled authority, preset CLI and mutation sharding) passed with identical
  node IDs. Changing pytest from two loadfile workers to four load workers
  took 30.25 to 25.32 seconds on 3.13 and 26.17 to 23.23 seconds on 3.14.
  A smaller ten-case sample without the six family cases slowed from 21.62
  to 23.23 seconds and 20.70 to 21.74 seconds respectively.
- Replaying per-worker log intervals from 47753434471 through xdist's load
  scheduler assigned all 3,243 cases exactly once per Python version. Actual
  four-core hosted timings and the complete weekly campaign remain unverified.
- The four-worker run covering providers, CLTK isolation, full USFX, the wheel
  and mutation infrastructure passed 249 tests on each version with the same
  22 stock-resource skips. No cases were added, removed or newly skipped.
- After rebasing onto ef8d252, Ruff, mypy, workflow guards, Taskrail validation
  and 156 focused checks covering both CI and destination updates passed.
  Independent review and Taskrail completion remain outstanding.
- Run 50718632985 on 3fdc377 failed in every shard. Shards 0 to 6 stopped
  while gathering statistics because the translation comparison guard counted
  mutmut's function copies. Shard 7 hit the 345-minute step limit with 1,100
  of 4,042 mutants unchecked; its baselines alone took 202 minutes.
- Diagnostic run 50934482184 kept going after failures. It found one more
  guard with the same fault, the expat parser guard in shard 4. Its other
  failures came from the diagnostic's own PYTHONPATH; those tests pass on
  instrumented code when run the way mutmut runs them.
- Both guards now count each original function once under mutmut. Their
  expected inventories and ordinary runs are unchanged. Independent review
  confirmed this over all modules and found that the new regression test
  failed under mutmut; that test is corrected.
- Eight shards cannot finish at the current cost. Random samples of 24 to 224
  mutants per shard project roughly 26 to 470 four-core hours per shard and
  about 1,100 in total, against about 2.4 available per shard after the
  baselines. Samples are small and still-running mutants were cut off, so
  these are rough and probably low. Of 4,419 tests, 66 take 63% of test time.
- The build for 9f6ce2f passed on both Python versions (run 50973130605).
- After retiring the campaign, ruff, mypy and the full suite passed locally: 4,477
  passed, 29 skipped.

## Implementation Notes

The old two workers finished within 14 seconds of each other. Four workers
can use the public runner's extra cores only if they can split large files.
Report the slowest cases to check this against the next full build. The
mutation step gets 345 minutes inside a 360-minute job. Per-mutant timeouts,
covered lines, source assignment and scoring stay unchanged.
