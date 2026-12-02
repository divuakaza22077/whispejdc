#!/usr/bin/env python3
"""Run each discovered test file in a separate, sequential pytest process."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

CACHE_DIRECTORIES = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
FAST_MARKER_EXPRESSION = "not slow and not gated_model and not e2e and not integration"
# These legacy diagnostic scripts execute model/audio work at module scope, so
# pytest marker filtering cannot make collection safe or lightweight.
FAST_EXCLUDED_FILES = {
    "tests/diagnostic_param_variation_test.py",
    "tests/diagnostic_raw_faster_whisper_test.py",
    "tests/diagnostic_single_param_test.py",
    "tests/diagnostic_task_override_mutation_test.py",
    "tests/diagnostic_whisperjav_pipeline_test.py",
    "tests/diagnostic_workarounds_test.py",
    "tests/reference_transcription_test.py",
}


@dataclass(frozen=True)
class FileResult:
    path: str
    returncode: int
    seconds: float

    @property
    def status(self) -> str:
        if self.returncode == 0:
            return "PASS"
        if self.returncode == 5:  # pytest: no tests collected/selected in this file
            return "SKIP"
        return "FAIL"


def discover_test_files(root: Path, *, fast: bool = False) -> list[Path]:
    """Return deterministic test paths relative to *root*."""
    tests_dir = root / "tests"
    if not tests_dir.is_dir():
        return []

    discovered: list[Path] = []
    for path in tests_dir.rglob("*.py"):
        relative = path.relative_to(tests_dir)
        if any(part in CACHE_DIRECTORIES for part in relative.parts[:-1]):
            continue
        if path.name.startswith("test_") or path.name.endswith("_test.py"):
            test_file = Path("tests") / relative
            if fast and test_file.as_posix() in FAST_EXCLUDED_FILES:
                continue
            discovered.append(test_file)
    return sorted(discovered, key=lambda item: item.as_posix())


def run_test_file(root: Path, test_file: Path, pytest_args: tuple[str, ...] = ()) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-m", "pytest", test_file.as_posix(), *pytest_args]
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return subprocess.run(
        command,
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def print_summary(results: list[FileResult]) -> None:
    print("\nPer-file results")
    print("STATUS  EXIT  FILE")
    for result in results:
        print(f"{result.status:<6}  {result.returncode:>4}  {result.path}")
    passed = sum(result.returncode == 0 for result in results)
    skipped = sum(result.returncode == 5 for result in results)
    failed = sum(result.returncode not in (0, 5) for result in results)
    print(f"Total: {len(results)} | Passed: {passed} | Skipped: {skipped} | Failed: {failed}")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Extra pytest arguments may be forwarded after --, for example: --fast -- -k translation",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help=f"exclude tests marked slow, gated_model, e2e, or integration (-m {FAST_MARKER_EXPRESSION!r})",
    )
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw_args:
        separator = raw_args.index("--")
        runner_args = raw_args[:separator]
        extra_pytest_args = tuple(raw_args[separator + 1 :])
    else:
        runner_args = raw_args
        extra_pytest_args = ()
    args = parser.parse_args(runner_args)

    root = Path.cwd()
    test_files = discover_test_files(root, fast=args.fast)
    if not test_files:
        print("No test files discovered under tests/.")
        print_summary([])
        return 0

    results: list[FileResult] = []
    pytest_args = ("-m", FAST_MARKER_EXPRESSION) if args.fast else ()
    pytest_args += extra_pytest_args
    try:
        for test_file in test_files:
            print(f"Running {test_file.as_posix()}", flush=True)
            started = time.monotonic()
            completed = run_test_file(root, test_file, pytest_args)
            result = FileResult(test_file.as_posix(), completed.returncode, time.monotonic() - started)
            results.append(result)
            print(f"{result.status}: {result.path} (exit {result.returncode})", flush=True)
            if completed.returncode not in (0, 5):
                if completed.stdout:
                    print("--- child stdout ---")
                    print(completed.stdout, end="" if completed.stdout.endswith("\n") else "\n")
                if completed.stderr:
                    print("--- child stderr ---")
                    print(completed.stderr, end="" if completed.stderr.endswith("\n") else "\n")
    except KeyboardInterrupt:
        print("Interrupted by user.", file=sys.stderr)
        print_summary(results)
        return 130

    print_summary(results)
    return 1 if any(result.returncode not in (0, 5) for result in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
