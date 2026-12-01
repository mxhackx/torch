.PHONY: issues issues-preview

issues:
	@python3 tools/issues.py

# What the GitHub issues will look like; sends nothing.
issues-preview:
	@python3 tools/sync_issues.py --dry-run
