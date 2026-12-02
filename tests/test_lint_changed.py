"""Focused tests for changed-file lint selection and invocation."""

import importlib.util
import subprocess
import sys
from pathlib import Path

LINT_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "lint_changed.py"
SPEC = importlib.util.spec_from_file_location("whisperjav_lint_changed", LINT_SCRIPT)
assert SPEC is not None and SPEC.loader is not None
lint_changed = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = lint_changed
SPEC.loader.exec_module(lint_changed)


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def _repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "tests@example.invalid")
    _git(tmp_path, "config", "user.name", "Tests")
    return tmp_path


def _write(root: Path, relative: str, content: str = "value = 1\n") -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _commit(root: Path, message: str) -> None:
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", message)


def test_staged_selection_filters_deleted_and_non_python_files(tmp_path):
    root = _repo(tmp_path)
    _write(root, "existing.py")
    _write(root, "deleted.py")
    _write(root, "notes.md")
    _commit(root, "baseline")

    _write(root, "existing.py", "value = 2\n")
    _write(root, "added.py")
    _write(root, "notes.md", "updated\n")
    (root / "deleted.py").unlink()
    _git(root, "add", "-A")

    selected = lint_changed.select_staged_files(root)

    assert [path.as_posix() for path in selected] == ["added.py", "existing.py"]


def test_base_diff_uses_merge_base_and_filters_deletions(tmp_path):
    root = _repo(tmp_path)
    _write(root, "tracked.py")
    _write(root, "removed.py")
    _commit(root, "baseline")
    base = _git(root, "rev-parse", "HEAD")

    _write(root, "tracked.py", "value = 2\n")
    _write(root, "new.py")
    (root / "removed.py").unlink()
    _commit(root, "changes")

    selected = lint_changed.select_base_files(root, base)

    assert [path.as_posix() for path in selected] == ["new.py", "tracked.py"]


def test_empty_python_selection_is_a_successful_noop(tmp_path, monkeypatch, capsys):
    root = _repo(tmp_path)
    monkeypatch.setattr(lint_changed, "select_staged_files", lambda _: [])

    status = lint_changed.main(["--staged"], repo_root=root)

    assert status == 0
    assert "No changed Python files" in capsys.readouterr().out


def test_lint_invokes_interpreter_module_and_propagates_status(tmp_path, monkeypatch, capsys):
    selected = [Path("src/a.py"), Path("src/b.py")]
    monkeypatch.setattr(lint_changed, "select_staged_files", lambda _: selected)
    monkeypatch.setattr(
        lint_changed.subprocess,
        "run",
        lambda command, cwd, check: subprocess.CompletedProcess(command, 7),
    )

    status = lint_changed.main(["--staged"], repo_root=tmp_path)
    output = capsys.readouterr().out

    assert status == 7
    assert "-m ruff check src/a.py src/b.py" in output
    assert "src/a.py" in output
    assert "src/b.py" in output


def test_explicit_file_selection_filters_extensions_and_missing_files(tmp_path):
    _write(tmp_path, "ok.py")
    _write(tmp_path, "notes.md")

    selected = lint_changed.select_explicit_files(
        tmp_path, ["ok.py", "notes.md", "missing.py"]
    )

    assert [path.as_posix() for path in selected] == ["ok.py"]


def test_cli_requires_exactly_one_selection_mode():
    try:
        lint_changed.parse_args([])
    except SystemExit as error:
        assert error.code == 2
    else:
        raise AssertionError("expected argparse to reject an unspecified mode")
