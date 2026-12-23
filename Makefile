.PHONY: check fmt test test-integration test-slow

# 0 = everything passes, 1 = the work is wrong, 3 = the check could not run
check:
	@bash scripts/check.sh

fmt:
	@command -v ruff >/dev/null 2>&1 || { echo "fmt: ruff is not installed" >&2; exit 3; }
	@ruff format src tests 2>/dev/null || true
	@ruff check --fix src tests 2>/dev/null || true

test:
	@bash scripts/check.sh --tests-only

test-integration:
	@bash scripts/check.sh --integration

test-slow:
	@bash scripts/check.sh --slow
