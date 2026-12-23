---
id: T-288-reduce-ci-runtime-and-repair-mutation-wheel-tests
title: Reduce CI runtime and repair mutation wheel tests
status: completed
priority: medium
spec_ref: specs/v0.5.0.md#whole-spec-acceptance-and-final-checks
dependencies: []
updated_at: "2026-12-23T21:32:37Z"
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
  scheduler assigned all 3,243 cases exactly once per Python version. The
  hosted comparison is below.
- The four-worker run covering providers, CLTK isolation, full USFX, the wheel
  and mutation infrastructure passed 249 tests on each version with the same
  22 stock-resource skips. No cases were added, removed or newly skipped.
- After rebasing onto ef8d252, Ruff, mypy, workflow guards, Taskrail validation
  and 156 focused checks covering both CI and destination updates passed.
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
  passed, 29 skipped. The later script fix below made this result stale.
- `docs/mutation-testing.md` times one module with 252 mutants. That was
  `source_extraction` on 9f6ce2f plus the retirement diff: 213 killed, 39
  survived, 12 minutes 52 seconds.

Closing check on 2026-12-23, on bf11665 plus the fix below:

- Hosted integration, pytest seconds, for a selection of successful builds. Runs
  up to ef8d252 used two loadfile workers, later runs four load workers.

  | Commit | Run | 3.13 | 3.14 |
  | --- | --- | --- | --- |
  | 46ae1ec | 47407088030 | 2,313 | 1,934 |
  | 670f407 | 47480173326 | 3,002 | 2,024 |
  | f08359d | 47485796034 | 1,747 | 2,280 |
  | a8481f9 | 47490802927 | 2,078 | 1,873 |
  | 84ca188 | 47753434471 | 3,034 | 1,659 |
  | ef8d252 | 49019129040 | 3,023 | 1,663 |
  | 64bb30e | 49027629264 | 1,347 | 1,689 |
  | 3fdc377 | 49038638455 | 2,433 | 2,389 |
  | 9f6ce2f | 50973130605 | 2,038 | 1,685 |
  | bf11665 | 51217123195 | 2,016 | 1,328 |

  The median fell from 2,657 to 2,027 seconds on 3.13 and from 1,904 to 1,687
  on 3.14. The slower job, which E2E waits for, took 2,078 to 3,034 seconds
  before and 1,689 to 2,433 after. The ranges overlap and runner speed varies, so
  these runs suggest a gain but do not prove one.
- Test identities and outcomes match between 3.13 and 3.14 on the six commits
  compared, 84ca188 and everything below it in the table. From ef8d252 to
  64bb30e no case was added, removed or changed on either version.
  9f6ce2f added one case and e3874bf removed the 20 shard and summary cases.
  The full build for bf11665 passed on both versions.
- The wheel test passed under a real mutmut run and killed mutants. Its version
  before 64bb30e failed there with `No module named 'mutmut'`. Ordinary hosted
  runs pass without mutmut, and the integrity checks and `-I` import are unchanged.
- `mise run test:mutate` ran for real on `canonical`: 22 of 29 mutants killed.
  Missing results failed it. An interrupted rerun did not: mutmut exits 0 after
  Ctrl-C and keeps earlier verdicts. Run directly in a terminal, the script
  printed a complete old report and exited 0 in four of four attempts. Under
  `mise run` it printed the same report and exited 130.
- `scripts/mutate-diff.sh` now drops the cached mutants of the changed modules
  first. The same interruption exits 1 with 13 incomplete mutants. The regression
  case failed before the fix.
- Independent review at high risk covered all three commits and the fix: general,
  tests and CI, instrumentation, failure paths, claims and prose, then five
  adversarial checks. The interruption was the only finding that broke an
  acceptance criterion. Inaccurate documentation and stale references were
  corrected with it.
- Ruff, mypy and the full suite passed locally on the final code with Python
  3.14: 4,477 passed, 29 skipped. Only this note, `planning/STATE.md` and one
  sentence in `docs/mutation-testing.md` changed after the run started. No test
  reads them.
- The hosted build passed on bf11665. It is still pending for the commit with the
  script fix and is dispatched after the push.

## Implementation Notes

The old two workers finished within 14 seconds of each other. Four workers
can use the public runner's extra cores only if they can split large files.
The build reports the 20 slowest cases.

Left for later, outside this task:

- `test_http_timeout_is_bounded_and_unknown` and similar tests in
  `providers_test.py` and `hosted_agent_test.py` give a spawned process one second
  to start. They can fail on a busy machine. They passed in the 12 hosted
  integration jobs checked.
- mutmut ignores a test failure that happens only while it collects coverage, so
  such a run could cover fewer mutants without saying so.
- 2026-12-23T21:32:37Z: verification pass
- 2026-12-23T21:32:37Z: Completed with the mutate-diff interruption fix. Hosted build of the fix commit is dispatched after the push.
