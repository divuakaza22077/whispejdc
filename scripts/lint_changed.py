#!/usr/bin/env python3
"""Run Ruff against changed Python files without masking existing debt."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path


def _git_paths(root: Path, *arguments: str) -> list[str]:
    result = subprocess.run(
        ["git", *arguments],
        cwd=root,
        capture_output=True,
        check=True,
    )
    return [path.decode("utf-8", errors="surrogateescape") for path in result.stdout.split(b"\0") if path]


def _existing_python_paths(root: Path, paths: Sequence[str]) -> list[Path]:
    selected = {
        Path(path)
        for path in paths
        if Path(path).suffix.lower() == ".py" and (root / Path(path)).is_file()
    }
    return sorted(selected, key=lambda path: path.as_posix().casefold())


def select_staged_files(root: Path) -> list[Path]:
    """Select existing Python paths changed in the index."""
    paths = _git_paths(
        root,
        "diff",
        "--cached",
        "--name-only",
        "--diff-filter=ACMRT",
        "-z",
    )
    return _existing_python_paths(root, paths)


def select_base_files(root: Path, base: str) -> list[Path]:
    """Select existing Python paths changed since the base merge point."""
    paths = _git_paths(
        root,
        "diff",
        "--name-only",
        "--diff-filter=ACMRT",
        "-z",
        f"{base}...HEAD",
    )
    return _existing_python_paths(root, paths)


def select_explicit_files(root: Path, files: Sequence[str]) -> list[Path]:
    """Select existing Python paths supplied directly by the caller."""
    return _existing_python_paths(root, files)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--staged", action="store_true", help="lint staged changes")
    mode.add_argument("--base", metavar="REF", help="lint changes since REF...HEAD")
    mode.add_argument("--files", nargs="+", metavar="PATH", help="lint explicit paths")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None, *, repo_root: Path | None = None) -> int:
    args = parse_args(argv)
    root = (repo_root or Path.cwd()).resolve()

    if args.staged:
        files = select_staged_files(root)
    elif args.base:
        files = select_base_files(root, args.base)
    else:
        files = select_explicit_files(root, args.files)

    if not files:
        print("No changed Python files to lint.")
        return 0

    command = [sys.executable, "-m", "ruff", "check", *(path.as_posix() for path in files)]
    print(f"Running: {shlex.join(command)}")
    completed = subprocess.run(command, cwd=root, check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
