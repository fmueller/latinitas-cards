#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fail() {
  printf 'FAIL: %s\n' "$*" >&2
  exit 1
}

grep -F '"mutmut==3.8.1"' "$root/pyproject.toml" >/dev/null || fail 'mutmut development dependency is not pinned'
grep -F '[tool.mutmut]' "$root/pyproject.toml" >/dev/null || fail 'mutmut configuration is missing'
grep -F 'source_paths = ["src/latinitas_cards/"]' "$root/pyproject.toml" >/dev/null || fail 'mutation source path is wrong'
grep -F '"data/",' "$root/pyproject.toml" >/dev/null || fail 'mutation sandbox omits the bundled corpus'
grep -F 'testpaths = ["tests"]' "$root/pyproject.toml" >/dev/null || fail 'pytest collection is not bounded'
grep -F 'name = "mutmut"' "$root/uv.lock" >/dev/null || fail 'mutmut is absent from the lock'

grep -F '[tasks."test:mutate"]' "$root/mise.toml" >/dev/null || fail 'differential mutation task is missing'
grep -F 'run = "bash scripts/mutate-diff.sh"' "$root/mise.toml" >/dev/null || fail 'mutation task bypasses the fail-closed wrapper'
grep -F 'bash scripts/check-mutation-results-test.sh' "$root/mise.toml" >/dev/null || fail 'result checks are absent from the ordinary gate'
grep -F 'bash scripts/check-mutation-config-test.sh' "$root/mise.toml" >/dev/null || fail 'configuration checks are absent from the ordinary gate'

grep -F 'pytest_add_cli_args_test_selection = ["tests/unit"]' "$root/pyproject.toml" >/dev/null || fail 'mutation runs must default to the unit tests'

build_workflow="$root/.github/workflows/build.yml"
grep -F 'bash scripts/check-mutation-results-test.sh' "$build_workflow" >/dev/null || fail 'result checks are absent from CI'
grep -F 'bash scripts/check-mutation-config-test.sh' "$build_workflow" >/dev/null || fail 'configuration checks are absent from CI'

policy="$root/docs/mutation-testing.md"
[ -f "$policy" ] || fail 'mutation policy documentation is missing'

printf 'mutation configuration checks passed\n'
