# Changed-file Ruff policy

Ruff enforcement applies to changed Python files. The repository contains
pre-existing lint debt, which is reported as measured rather than hidden by
repository-wide ignores, per-file ignores, or suppressions.

Measure the current repository-wide debt with:

```bash
python -m ruff check . --statistics
```

T8 baseline measured on 2026-12-02 with Ruff 0.17.2. The preceding full scan
reported 6,837 findings. Reproduce the count and category breakdown with the
command above in the same checkout and Ruff version. This is the current
worktree's measurement, not a claim that the plan's 251-finding estimate was
reproduced.

For normal changes, run `python scripts/lint_changed.py --staged` before
committing. To check changes against a base ref, run
`python scripts/lint_changed.py --base main`.
