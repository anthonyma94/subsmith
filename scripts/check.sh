#!/usr/bin/env bash
# subsmith check. Exit 0 pass, 1 the work is wrong, 3 the check could not run.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 3

mode=check
case "${1:-}" in
  --tests-only) mode=tests ;;
  --integration) mode=integration ;;
  --slow) mode=slow ;;
  "") ;;
  *)
    echo "check: unknown option: $1" >&2
    exit 3
    ;;
esac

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

if [ "$mode" = "check" ] && [ "${#dirs[@]}" -gt 0 ]; then
  echo "== ruff format"
  ruff format --check "${dirs[@]}" || rc=1
  echo "== ruff check"
  ruff check "${dirs[@]}" || rc=1
  echo "== mypy"
  mypy "${dirs[@]}" || rc=1
  if [ -f scripts/test_hygiene.py ] && command -v python >/dev/null 2>&1; then
    echo "== test hygiene"
    python scripts/test_hygiene.py --quiet || rc=1
  fi
fi

pytest_args=(-q --durations=25)
if [ -n "${PYTEST_JUNITXML:-}" ]; then
  pytest_args+=("--junitxml=${PYTEST_JUNITXML}")
fi

echo "== pytest"
if [ -d tests ] && [ -n "$(find tests -name 'test_*.py' -print -quit 2>/dev/null)" ]; then
  case "$mode" in
    check|tests)
      pytest "${pytest_args[@]}" || rc=1
      ;;
    integration)
      pytest "${pytest_args[@]}" -m 'integration and not slow' || rc=1
      ;;
    slow)
      pytest "${pytest_args[@]}" -m 'slow and not integration' tests \
        --ignore=tests/test_packaging.py || rc=1
      ;;
  esac
else
  echo "pytest: no tests collected yet"
fi

if [ "$rc" -eq 0 ]; then
  echo "check: pass"
else
  echo "check: fail"
fi
exit "$rc"
