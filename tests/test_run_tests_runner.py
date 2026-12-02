"""Focused behavioral tests for scripts/run_tests.py using tiny pytest suites."""

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "scripts" / "run_tests.py"


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _run_runner(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    assert RUNNER.is_file(), "scripts/run_tests.py must exist"
    return subprocess.run(
        [sys.executable, str(RUNNER), *args],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )


def _output(result: subprocess.CompletedProcess[str]) -> str:
    return f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_runner_discovers_both_patterns_recursively_and_uses_separate_processes(tmp_path):
    tests_dir = tmp_path / "tests"
    pid_log = tmp_path / "pids.txt"
    source = (
        "import os\n"
        "from pathlib import Path\n"
        f"with open({str(pid_log)!r}, 'a', encoding='utf-8') as stream:\n"
        "    stream.write(str(os.getpid()) + '\\n')\n"
    )
    _write(tests_dir / "test_first.py", source + "\ndef test_first():\n    assert True\n")
    _write(tests_dir / "nested" / "second_test.py", source + "\ndef test_second():\n    assert True\n")
    _write(tests_dir / "__pycache__" / "test_cached.py", "def test_cached():\n    assert False\n")

    result = _run_runner(tmp_path)

    assert result.returncode == 0, _output(result)
    pids = pid_log.read_text(encoding="utf-8").splitlines()
    assert len(pids) == 2
    assert len(set(pids)) == 2
    assert str(os.getpid()) not in pids
    assert "Per-file results" in result.stdout
    assert "test_first.py" in result.stdout
    assert "second_test.py" in result.stdout
    assert "test_cached.py" not in result.stdout
    assert "Total: 2" in result.stdout
    assert "Passed: 2" in result.stdout
    assert "Failed: 0" in result.stdout


def test_runner_continues_after_failure_and_preserves_diagnostic_output(tmp_path):
    tests_dir = tmp_path / "tests"
    later_marker = tmp_path / "later-ran.txt"
    _write(
        tests_dir / "test_a_failure.py",
        "def test_intentional_failure():\n"
        "    print('日本語の失敗 diagnostic')\n"
        "    assert False, 'intentional runner failure'\n",
    )
    _write(
        tests_dir / "test_b_later.py",
        "from pathlib import Path\n"
        f"Path({str(later_marker)!r}).write_text('ran', encoding='utf-8')\n"
        "def test_later():\n"
        "    assert True\n",
    )

    result = _run_runner(tmp_path)

    assert result.returncode != 0, _output(result)
    assert later_marker.is_file(), "the runner stopped before the later file"
    assert "intentional runner failure" in result.stdout
    assert "日本語の失敗 diagnostic" in result.stdout
    assert "test_a_failure.py" in result.stdout
    assert "test_b_later.py" in result.stdout
    assert "Total: 2" in result.stdout
    assert "Passed: 1" in result.stdout
    assert "Failed: 1" in result.stdout


def test_runner_fast_mode_excludes_heavy_markers(tmp_path):
    tests_dir = tmp_path / "tests"
    expression_file = tmp_path / "marker-expression.txt"
    _write(tmp_path / "pytest.ini", "[pytest]\nmarkers =\n    slow: slow\n    gated_model: gated\n    e2e: e2e\n    integration: integration\n")
    _write(
        tests_dir / "test_markers.py",
        "from pathlib import Path\n"
        "import pytest\n"
        f"def test_expression(request):\n"
        f"    Path({str(expression_file)!r}).write_text(request.config.getoption('markexpr'), encoding='utf-8')\n"
        "@pytest.mark.slow\n"
        "def test_slow():\n"
        "    assert False\n"
        "@pytest.mark.gated_model\n"
        "def test_gated_model():\n"
        "    assert False\n"
        "@pytest.mark.e2e\n"
        "def test_e2e():\n"
        "    assert False\n"
        "@pytest.mark.integration\n"
        "def test_integration():\n"
        "    assert False\n",
    )

    result = _run_runner(tmp_path, "--fast")

    assert result.returncode == 0, _output(result)
    assert expression_file.read_text(encoding="utf-8") == "not slow and not gated_model and not e2e and not integration"
    assert "Passed: 1" in result.stdout
    assert "Failed: 0" in result.stdout


def test_runner_forwards_pytest_arguments_after_separator(tmp_path):
    tests_dir = tmp_path / "tests"
    selected_marker = tmp_path / "selected.txt"
    other_marker = tmp_path / "other.txt"
    _write(
        tests_dir / "test_selection.py",
        "from pathlib import Path\n"
        "def test_translation_selected():\n"
        f"    Path({str(selected_marker)!r}).write_text('ran', encoding='utf-8')\n"
        "    assert True\n",
    )
    _write(
        tests_dir / "test_other.py",
        "from pathlib import Path\n"
        "def test_unselected():\n"
        f"    Path({str(other_marker)!r}).write_text('ran', encoding='utf-8')\n"
        "    assert True\n",
    )

    result = _run_runner(tmp_path, "--fast", "--", "-k", "translation")

    assert result.returncode == 0, _output(result)
    assert selected_marker.is_file()
    assert not other_marker.exists()


def test_runner_sets_child_streams_to_utf8(tmp_path):
    tests_dir = tmp_path / "tests"
    encoding_file = tmp_path / "encoding.txt"
    _write(
        tests_dir / "test_encoding.py",
        "import sys\n"
        "from pathlib import Path\n"
        f"Path({str(encoding_file)!r}).write_text(sys.stdout.encoding or '', encoding='ascii')\n"
        "def test_encoding():\n"
        "    assert True\n",
    )

    result = _run_runner(tmp_path)

    assert result.returncode == 0, _output(result)
    assert encoding_file.read_text(encoding="ascii").lower().replace("-", "") == "utf8"


def test_runner_returns_conventional_status_on_keyboard_interrupt(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("whisperjav_run_tests", RUNNER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _write(tmp_path / "tests" / "test_interrupted.py", "def test_never_runs():\n    assert True\n")
    monkeypatch.chdir(tmp_path)

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(module.subprocess, "run", interrupt)

    assert module.main([]) == 130
