.PHONY: issues issues-preview bench bench-save

issues:
	@python3 tools/issues.py

# What the GitHub issues will look like; sends nothing.
issues-preview:
	@python3 tools/sync_issues.py --dry-run

# Compare libtorch, NumPy and the pure Python Matrix class.
# make bench                 every case in bench/
# make bench F=matmul        one function (or several: F="matmul dot")
# make bench-save            also writes bench/resultats.md
bench:
	@python3 bench/compare.py $(F) 2>/dev/null

bench-save:
	@python3 bench/compare.py $(F) --out bench/resultats.md 2>/dev/null
