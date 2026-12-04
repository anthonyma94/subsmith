#!/usr/bin/env bash
# subsmith check. Exit 0 pass, 1 the work is wrong, 3 the check could not run.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 3

tests_only=0
[ "${1:-}" = "--tests-only" ] && tests_only=1

missing=()
for tool in ruff mypy pytest; do
  command -v "$tool" >/dev/null 2>&1 || missing+=("$tool")
done
if [ "${#missing[@]}" -gt 0 ]; then
  printf 'check: cannot run, missing: %s\n' "${missing[*]}" >&2
  exit 3
fi

rc=0
dirs=()
[ -d src ] && dirs+=(src)
[ -d tests ] && dirs+=(tests)

if [ "$tests_only" -eq 0 ] && [ "${#dirs[@]}" -gt 0 ]; then
  echo "== ruff format"
  ruff format --check "${dirs[@]}" || rc=1
  echo "== ruff check"
  ruff check "${dirs[@]}" || rc=1
  echo "== mypy"
  mypy "${dirs[@]}" || rc=1
fi

echo "== pytest"
if [ -d tests ] && [ -n "$(find tests -name 'test_*.py' -print -quit 2>/dev/null)" ]; then
  pytest -q || rc=1
else
  echo "pytest: no tests collected yet"
fi

if [ "$rc" -eq 0 ]; then
  echo "check: pass"
else
  echo "check: fail"
fi
exit "$rc"
