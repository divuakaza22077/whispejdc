"""T7: exercise the shipped GUI collector, argv builder, parser, and dump path."""

from __future__ import annotations

import ast
import json
import os
import queue
import shutil
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import patch

import pytest

from whisperjav.webview_gui.api import WhisperJAVAPI

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_JS = REPO_ROOT / "whisperjav/webview_gui/assets/app.js"
INDEX_HTML = REPO_ROOT / "whisperjav/webview_gui/assets/index.html"
MAIN_PY = REPO_ROOT / "whisperjav/main.py"
API_KEY = "t7-test-key-do-not-log"

QWEN1 = {
    "aligner_backend": "qwen3",
    "aligner_id": "Qwen/Qwen3-ForcedAligner-0.6B",
    "timestamp_mode": "aligner_vad_fallback",
    "assembly_cleaner": "passthrough",
    "stepdown": True,
    "stepdown_initial_group": 4.5,
    "stepdown_fallback_group": 2.5,
    "chunk_threshold_ms": 1250,
}
QWEN2 = {
    "aligner_backend": "qwen3",
    "aligner_id": "test/second-aligner",
    "timestamp_mode": "vad_only",
    "assembly_cleaner": "qwen3",
    "stepdown": False,
    "stepdown_initial_group": 6.0,
    "stepdown_fallback_group": 3.0,
    "chunk_threshold_ms": 2000,
}

# This is only a non-rendering DOM/browser stub. All settings and collection logic
# executed below comes from the shipped app.js; no lifecycle callback is invoked.
NODE_HARNESS = r"""
const fs = require('fs');
const vm = require('vm');
const request = JSON.parse(fs.readFileSync(0, 'utf8'));
const logs = [];
const elements = new Map();
for (const desc of request.controls) {
    const element = {
        id: desc.id,
        checked: Boolean(desc.checked),
        disabled: false,
        dataset: {},
        style: {},
        classList: {
            add() {}, remove() {}, toggle() {}, contains() { return false; }
        },
        addEventListener() {}, removeEventListener() {},
        appendChild() {}, removeChild() {}, remove() {},
        setAttribute() {}, getAttribute() { return null; },
        querySelector() { return null; }, querySelectorAll() { return []; },
        focus() {}, click() {}, dispatchEvent() { return true; },
        options: [], children: [], files: []
    };
    Object.defineProperty(element, 'value', {
        get() { return element._value; },
        set(value) { element._value = String(value); }
    });
    element.value = desc.value || '';
    elements.set(desc.id, element);
}
const activeTab = {
    dataset: { tab: 'tab3' },
    classList: { add() {}, remove() {}, contains() { return true; } }
};
const document = {
    getElementById(id) { return elements.get(id) || null; },
    querySelector(selector) { return selector === '.tab-button.active' ? activeTab : null; },
    querySelectorAll() { return []; },
    addEventListener() {}, removeEventListener() {},
    createElement() {
        return { style: {}, dataset: {}, classList: { add() {}, remove() {} },
            appendChild() {}, addEventListener() {}, querySelectorAll() { return []; } };
    },
    body: { appendChild() {}, classList: { add() {}, remove() {} } }
};
const storage = new Map();
const localStorage = {
    getItem(key) { return storage.has(key) ? storage.get(key) : null; },
    setItem(key, value) { storage.set(key, String(value)); },
    removeItem(key) { storage.delete(key); }
};
const api = new Proxy({}, { get() { return async () => ({ success: true }); } });
const window = {
    addEventListener() {}, removeEventListener() {},
    pywebview: { api }, api,
    matchMedia() { return { matches: false, addEventListener() {} }; },
    location: { href: '', reload() {} },
    localStorage
};
const consoleStub = {
    log(...args) { logs.push(args.map(v => JSON.stringify(v)).join(' ')); },
    warn(...args) { logs.push(args.map(v => JSON.stringify(v)).join(' ')); },
    error(...args) { logs.push(args.map(v => JSON.stringify(v)).join(' ')); }
};
const context = {
    document, window, localStorage, console: consoleStub,
    pywebview: window.pywebview,
    navigator: { clipboard: { writeText: async () => {} } },
    location: window.location,
    setTimeout, clearTimeout, setInterval, clearInterval,
    URL, Blob, Event, CustomEvent,
    FileReader: class FileReader {},
    crypto: { randomUUID() { return '00000000-0000-4000-8000-000000000000'; } },
    alert() {}, confirm() { return true; }, prompt() { return ''; }
};
vm.createContext(context);
vm.runInContext(fs.readFileSync(request.appJs, 'utf8'), context, { filename: request.appJs });
const objects = vm.runInContext(
    '({AppState, EnsembleManager, TranslateIntegrationManager, TranslationSettingsModal, ConsoleManager})',
    context
);
objects.ConsoleManager.log = () => {};

function setValues(values) {
    for (const [id, value] of Object.entries(values || {})) {
        if (elements.has(id)) elements.get(id).value = String(value);
    }
}
function prepareTranslation(request) {
    objects.TranslationSettingsModal.settings = {
        ...objects.TranslationSettingsModal.settings,
        ...(request.translation || {})
    };
    setValues(request.values);
    objects.AppState.selectedFiles = ['test-input.wav'];
    const checkbox = elements.get('ensembleTranslateAfter');
    if (checkbox) checkbox.checked = true;
}

(async () => {
    let result;
    if (request.operation === 'defaults') {
        result = objects.TranslationSettingsModal.settings;
    } else if (request.operation === 'collect' || request.operation === 'capture') {
        prepareTranslation(request);
        objects.EnsembleManager.state.pass1 = {
            ...objects.EnsembleManager.state.pass1,
            customized: true, params: request.qwen1, framer: 'full-scene'
        };
        objects.EnsembleManager.state.pass2 = {
            ...objects.EnsembleManager.state.pass2,
            enabled: true, pipeline: 'qwen', isQwen: true, isAnimeWhisper: false,
            customized: true, params: request.qwen2, framer: 'vad-grouped'
        };
        if (request.operation === 'collect') {
            result = objects.EnsembleManager.collectConfig();
        } else {
            objects.TranslateIntegrationManager.captureSettingsOnStart();
            result = { logs };
        }
    } else if (request.operation === 'modal') {
        prepareTranslation(request);
        const modal = objects.TranslationSettingsModal;
        await modal.save();
        const afterFirstSave = modal.getFullSettings();
        modal.settings = { ...modal.settings, maxRetries: 5, gpuLayers: 0, maxBatchSize: 11 };
        modal.populateForm();
        const populated = {
            translationMaxRetries: document.getElementById('translationMaxRetries')?.value ?? null,
            translationGpuLayers: document.getElementById('translationGpuLayers')?.value ?? null,
            translationMaxBatchSize: document.getElementById('translationMaxBatchSize')?.value ?? null
        };
        await modal.save();
        result = { afterFirstSave, populated, afterSecondSave: modal.getFullSettings() };
    } else {
        throw new Error('unknown operation: ' + request.operation);
    }
    process.stdout.write(JSON.stringify(result));
})().catch(error => {
    console.error(error.stack || String(error));
    process.exit(1);
});
"""


class ControlParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.controls = {}
        self._select_id = None
        self._select_has_value = False
        self._option = None

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        control_id = values.get("id")
        if tag == "select" and control_id:
            self._select_id = control_id
            self._select_has_value = False
            self.controls[control_id] = {
                "id": control_id,
                "tag": tag,
                "value": values.get("value", ""),
                "checked": False,
                "attrs": values,
            }
        elif tag == "option" and self._select_id:
            self._option = {
                "value": values.get("value", ""),
                "selected": "selected" in values,
                "text": "",
            }
        elif tag in {"input", "textarea"} and control_id:
            self.controls[control_id] = {
                "id": control_id,
                "tag": tag,
                "value": values.get("value", ""),
                "checked": "checked" in values,
                "attrs": values,
            }

    def handle_data(self, data):
        if self._option is not None:
            self._option["text"] += data

    def handle_endtag(self, tag):
        if tag == "option" and self._option is not None and self._select_id:
            if self._option["selected"] or not self._select_has_value:
                self.controls[self._select_id]["value"] = (
                    self._option["value"] or self._option["text"].strip()
                )
                self._select_has_value = True
            self._option = None
        elif tag == "select":
            self._select_id = None
            self._select_has_value = False
            self._option = None


@pytest.fixture(scope="module")
def html_controls():
    parser = ControlParser()
    parser.feed(INDEX_HTML.read_text(encoding="utf-8"))
    return parser.controls


def run_node(operation, html_controls, **request):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable; shipped app.js execution requires it")
    payload = {
        "operation": operation,
        "controls": list(html_controls.values()),
        "appJs": str(APP_JS),
        **request,
    }
    completed = subprocess.run(
        [node, "-e", NODE_HARNESS],
        input=json.dumps(payload),
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=30,
        cwd=REPO_ROOT,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def translation_request(max_batch=7, max_retries=5, gpu_layers=0):
    return {
        "translation": {
            "provider": "local-json",
            "model": "test-model",
            "modelOverride": "test-override",
            "apiKey": API_KEY,
            "targetLang": "english",
            "tone": "contextual",
            "movieTitle": "Test Movie",
            "actress": "Test Actress",
            "plot": "Test Plot",
            "maxBatchSize": max_batch,
            "maxRetries": max_retries,
            "gpuLayers": gpu_layers,
            "customEndpoint": "http://127.0.0.1:9999/v1",
        },
        "values": {
            "ensembleTranslateProvider": "local-json",
            "ensembleTranslateModel": "test-model",
            "ensembleTranslateModelOverride": "test-override",
        },
        "qwen1": QWEN1,
        "qwen2": QWEN2,
    }


def collect_gui_config(html_controls, **numbers):
    return run_node("collect", html_controls, **translation_request(**numbers))


def expected_translation_payload(config):
    keys = (
        "translate",
        "translate_provider",
        "translate_target",
        "translate_tone",
        "translate_model",
        "translate_api_key",
        "translate_title",
        "translate_actress",
        "translate_plot",
        "translate_endpoint",
        "translate_max_batch_size",
        "translate_max_retries",
        "translate_gpu_layers",
    )
    return {key: config[key] for key in keys}


def assert_gui_translation_payload(config, max_batch, max_retries, gpu_layers):
    assert expected_translation_payload(config) == {
        "translate": True,
        "translate_provider": "local-json",
        "translate_target": "english",
        "translate_tone": "contextual",
        "translate_model": "test-override",
        "translate_api_key": API_KEY,
        "translate_title": "Test Movie",
        "translate_actress": "Test Actress",
        "translate_plot": "Test Plot",
        "translate_endpoint": "http://127.0.0.1:9999/v1",
        "translate_max_batch_size": max_batch,
        "translate_max_retries": max_retries,
        "translate_gpu_layers": gpu_layers,
    }


def build_args(config):
    api = WhisperJAVAPI.__new__(WhisperJAVAPI)
    api.default_output = str(REPO_ROOT / "output")
    return api._build_twopass_args(config)


def parse_real_argv(argv):
    # main.py performs an import-time GPU check unless a bypass flag is present.
    # Bypass only the import, then parse the exact constructed argv.
    with patch.object(sys, "argv", ["whisperjav.main", "--dump-params", os.devnull]):
        from whisperjav.main import parse_arguments

    with patch.object(sys, "argv", ["whisperjav.main", *argv]):
        return parse_arguments()


def dump_command(argv, dump_path):
    return [
        sys.executable,
        "-X",
        "utf8",
        "-m",
        "whisperjav.main",
        "--dump-params",
        str(dump_path),
        *argv,
    ]


def run_dump(argv, tmp_path, env=None):
    dump_path = tmp_path / "params.json"
    child_env = os.environ.copy()
    child_env["PYTHONIOENCODING"] = "utf-8"
    child_env["PYTHONUTF8"] = "1"
    child_env["WHISPERJAV_NO_CONSOLE"] = "1"
    if env:
        child_env.update(env)
    completed = subprocess.run(
        dump_command(argv, dump_path),
        cwd=REPO_ROOT,
        env=child_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
    )
    return completed, dump_path


def expected_dump_translation(args):
    return {
        "enabled": bool(args.translate),
        "provider": args.translate_provider,
        "target_language": args.translate_target,
        "tone": args.translate_tone,
        "model": args.translate_model or None,
        "api_key_provided": bool(args.translate_api_key),
        "endpoint": args.translate_endpoint or None,
        "max_batch_size": args.translate_max_batch_size,
        "max_retries": args.translate_max_retries,
        "gpu_layers": args.translate_gpu_layers,
        "temperature": args.translate_temperature,
        "top_p": args.translate_top_p,
        "stream": bool(args.stream),
        "title": args.translate_title or None,
        "actress": args.translate_actress or None,
        "plot": args.translate_plot or None,
    }


def test_real_modal_defaults(html_controls):
    settings = run_node("defaults", html_controls)
    assert settings["maxBatchSize"] == 30
    assert settings["maxRetries"] == 3
    assert settings["gpuLayers"] == -1


@pytest.mark.parametrize(
    ("control_id", "default", "minimum", "maximum"),
    [
        ("translationMaxRetries", "3", "0", "20"),
        ("translationGpuLayers", "-1", "-1", None),
        ("translationMaxBatchSize", "30", "1", "100"),
    ],
)
def test_translation_controls_exist(html_controls, control_id, default, minimum, maximum):
    control = html_controls[control_id]
    assert control["tag"] == "input"
    assert control["attrs"]["type"] == "number"
    assert control["attrs"]["value"] == default
    assert control["attrs"]["min"] == minimum
    if maximum is not None:
        assert control["attrs"]["max"] == maximum


def test_translation_control_help_documents_local_limits():
    html = INDEX_HTML.read_text(encoding="utf-8").lower()
    assert "local/local-json" in html
    assert "ignored when a custom endpoint" in html
    assert "cap of 8" in html


def test_real_modal_save_and_populate_preserve_zero_and_negative_one(html_controls):
    result = run_node(
        "modal",
        html_controls,
        values={
            "translationMaxBatchSize": "7",
            "translationMaxRetries": "0",
            "translationGpuLayers": "-1",
            "translationApiKey": API_KEY,
            "translationTargetLang": "english",
            "translationTone": "contextual",
            "translationMovieTitle": "Test Movie",
            "translationActress": "Test Actress",
            "translationPlot": "Test Plot",
            "translationCustomEndpoint": "http://127.0.0.1:9999/v1",
        },
    )
    assert result["afterFirstSave"]["maxBatchSize"] == 7
    assert result["afterFirstSave"]["maxRetries"] == 0
    assert result["afterFirstSave"]["gpuLayers"] == -1
    assert result["populated"] == {
        "translationMaxRetries": "5",
        "translationGpuLayers": "0",
        "translationMaxBatchSize": "11",
    }
    assert result["afterSecondSave"]["maxRetries"] == 5
    assert result["afterSecondSave"]["gpuLayers"] == 0
    assert result["afterSecondSave"]["maxBatchSize"] == 11


def test_real_modal_rejects_non_finite_numbers(html_controls):
    result = run_node(
        "modal",
        html_controls,
        values={
            "translationMaxBatchSize": "not-a-number",
            "translationMaxRetries": "not-a-number",
            "translationGpuLayers": "",
        },
    )
    assert result["afterFirstSave"]["maxBatchSize"] == 30
    assert result["afterFirstSave"]["maxRetries"] == 3
    assert result["afterFirstSave"]["gpuLayers"] == -1


@pytest.mark.parametrize(
    ("max_batch", "max_retries", "gpu_layers"),
    [(7, 5, 0), (9, 0, -1)],
)
def test_real_gui_collector_forwards_local_json_settings(
    html_controls, max_batch, max_retries, gpu_layers
):
    config = collect_gui_config(
        html_controls,
        max_batch=max_batch,
        max_retries=max_retries,
        gpu_layers=gpu_layers,
    )
    assert_gui_translation_payload(config, max_batch, max_retries, gpu_layers)


def test_gui_capture_log_does_not_expose_api_key(html_controls):
    result = run_node("capture", html_controls, **translation_request())
    assert result["logs"]
    assert all(API_KEY not in line for line in result["logs"])


@pytest.mark.parametrize(
    ("payload_key", "flag", "value"),
    [
        ("translate_provider", "--translate-provider", "local-json"),
        ("translate_model", "--translate-model", "test-model"),
        ("translate_endpoint", "--translate-endpoint", "http://127.0.0.1:9999/v1"),
        ("translate_api_key", "--translate-api-key", API_KEY),
        ("translate_max_batch_size", "--translate-max-batch-size", 7),
        ("translate_max_retries", "--translate-max-retries", 0),
        ("translate_tone", "--translate-tone", "contextual"),
        ("translate_gpu_layers", "--translate-gpu-layers", -1),
    ],
)
def test_real_argv_builder_forwards_every_translation_setting(tmp_path, payload_key, flag, value):
    config = {"inputs": ["input.wav"], "output_dir": str(tmp_path), "translate": True, payload_key: value}
    argv = build_args(config)
    assert argv.count(flag) == 1
    assert argv[argv.index(flag) + 1] == str(value)


@pytest.mark.parametrize(
    ("max_batch", "max_retries", "gpu_layers"),
    [(7, 5, 0), (9, 0, -1)],
)
def test_real_parser_accepts_constructed_gui_argv(html_controls, max_batch, max_retries, gpu_layers):
    config = collect_gui_config(
        html_controls,
        max_batch=max_batch,
        max_retries=max_retries,
        gpu_layers=gpu_layers,
    )
    args = parse_real_argv(build_args(config))
    assert args.translate_provider == "local-json"
    assert args.translate_model == "test-override"
    assert args.translate_endpoint == "http://127.0.0.1:9999/v1"
    assert args.translate_api_key == API_KEY
    assert args.translate_max_batch_size == max_batch
    assert args.translate_max_retries == max_retries
    assert args.translate_tone == "contextual"
    assert args.translate_gpu_layers == gpu_layers


def test_customized_qwen_controls_reach_both_real_argv_objects(html_controls):
    config = collect_gui_config(html_controls)
    argv = build_args(config)
    expected = []
    for number, source, framer in ((1, QWEN1, "full-scene"), (2, QWEN2, "vad-grouped")):
        packed = json.loads(argv[argv.index(f"--pass{number}-qwen-params") + 1])
        expected.append(packed)
        for key in (
            "aligner_backend",
            "aligner_id",
            "timestamp_mode",
            "assembly_cleaner",
            "stepdown",
            "stepdown_initial_group",
            "stepdown_fallback_group",
        ):
            assert packed[key] == source[key]
        assert packed["framer"] == framer
        assert packed["chunk_threshold"] == source["chunk_threshold_ms"] / 1000.0
        assert "chunk_threshold_ms" not in packed
    args = parse_real_argv(argv)
    assert json.loads(args.pass1_qwen_params) == expected[0]
    assert json.loads(args.pass2_qwen_params) == expected[1]


def test_cohere_none_aligner_invariant_is_packed_for_both_passes(tmp_path):
    config = {
        "inputs": ["input.wav"],
        "output_dir": str(tmp_path),
        "pass1": {
            "pipeline": "cohere",
            "isQwen": True,
            "isCohere": True,
            "customized": True,
            "params": {"aligner_backend": "none", "timestamp_mode": "aligner_vad_fallback", "stepdown": True},
        },
        "pass2": {
            "enabled": True,
            "pipeline": "cohere",
            "isQwen": True,
            "isCohere": True,
            "customized": True,
            "params": {"aligner_backend": "none", "timestamp_mode": "aligner_vad_fallback", "stepdown": True},
        },
    }
    argv = build_args(config)
    for number in (1, 2):
        packed = json.loads(argv[argv.index(f"--pass{number}-qwen-params") + 1])
        assert packed["generator_backend"] == "cohere"
        assert packed["aligner_backend"] == "none"
        assert packed["timestamp_mode"] == "vad_only"
        assert packed["stepdown"] is False


def test_all_three_runtime_translation_calls_forward_numeric_settings():
    tree = ast.parse(MAIN_PY.read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "translate_with_config"
    ]
    assert len(calls) == 3
    expected = {
        "max_batch_size": "getattr(args, 'translate_max_batch_size', 30)",
        "max_retries": "getattr(args, 'translate_max_retries', 3)",
        "n_gpu_layers": "getattr(args, 'translate_gpu_layers', -1)",
    }
    for call in calls:
        keywords = {keyword.arg: ast.unparse(keyword.value) for keyword in call.keywords}
        for name, expression in expected.items():
            assert keywords.get(name) == expression


def test_settings_bridge_round_trip_preserves_zero_negative_one_and_unrelated_keys(tmp_path, monkeypatch):
    from whisperjav.translate import settings as settings_module

    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(settings_module, "get_settings_path", lambda: settings_path)
    existing = dict(settings_module.DEFAULT_SETTINGS)
    existing["instructions_files"] = {"keep": {"hash": "abc"}}
    existing["unrelated"] = {"keep": True}
    assert settings_module.save_settings(existing)

    api = WhisperJAVAPI.__new__(WhisperJAVAPI)
    saved = api.save_translation_settings(
        {"maxBatchSize": 7, "maxRetries": 0, "gpuLayers": -1, "tone": "contextual"}
    )
    assert saved["success"] is True
    raw = json.loads(settings_path.read_text(encoding="utf-8"))
    assert raw["max_batch_size"] == 7
    assert raw["max_retries"] == 0
    assert raw["gpu_layers"] == -1
    assert raw["instructions_files"] == {"keep": {"hash": "abc"}}
    assert raw["unrelated"] == {"keep": True}

    loaded = api.get_translation_settings()
    assert loaded["success"] is True
    assert loaded["settings"]["maxBatchSize"] == 7
    assert loaded["settings"]["maxRetries"] == 0
    assert loaded["settings"]["gpuLayers"] == -1

    assert api.save_translation_settings({"maxRetries": 5, "gpuLayers": 0})["success"] is True
    loaded = api.get_translation_settings()["settings"]
    assert loaded["maxRetries"] == 5
    assert loaded["gpuLayers"] == 0
    assert loaded["maxBatchSize"] == 7


def test_settings_bridge_supplies_defaults_for_older_files(tmp_path, monkeypatch):
    from whisperjav.translate import settings as settings_module

    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(settings_module, "get_settings_path", lambda: settings_path)
    older = dict(settings_module.DEFAULT_SETTINGS)
    older.pop("max_retries", None)
    older.pop("gpu_layers", None)
    assert settings_module.save_settings(older)
    loaded = WhisperJAVAPI.__new__(WhisperJAVAPI).get_translation_settings()["settings"]
    assert loaded["maxRetries"] == 3
    assert loaded["gpuLayers"] == -1


def test_twopass_display_redacts_secret_but_execution_argv_keeps_it(tmp_path, monkeypatch):
    import whisperjav.webview_gui.api as api_module

    api = WhisperJAVAPI.__new__(WhisperJAVAPI)
    api.process = None
    api.log_queue = queue.Queue()
    monkeypatch.setattr(api, "_compute_expected_outputs", lambda *args, **kwargs: [])

    popen_calls = []

    class FakeProcess:
        pass

    def fake_popen(command, **kwargs):
        popen_calls.append(command)
        return FakeProcess()

    class FakeThread:
        def __init__(self, **kwargs):
            pass

        def start(self):
            pass

    monkeypatch.setattr(api_module.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(api_module.threading, "Thread", FakeThread)
    result = api.start_ensemble_twopass(
        {
            "inputs": ["input.wav"],
            "output_dir": str(tmp_path),
            "translate": True,
            "translate_provider": "local-json",
            "translate_api_key": API_KEY,
        }
    )
    assert result["success"] is True
    assert API_KEY in popen_calls[0]
    assert API_KEY not in result["command"]
    assert API_KEY not in api.log_queue.get_nowait()
    assert "--translate-api-key" in result["command"]


def test_integrated_gui_payload_argv_parser_and_dump_match(html_controls, tmp_path):
    config = collect_gui_config(html_controls)
    argv = build_args(config)
    args = parse_real_argv(argv)
    completed, dump_path = run_dump(argv, tmp_path)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    raw_dump = dump_path.read_text(encoding="utf-8")
    dump = json.loads(raw_dump)
    assert dump["translation_config"] == expected_dump_translation(args)
    assert dump["translation_config"]["api_key_provided"] is True
    assert API_KEY not in raw_dump
    assert API_KEY not in completed.stdout
    assert API_KEY not in completed.stderr
    for number in (1, 2):
        assert dump["ensemble_config"][f"pass{number}"]["qwen_params_provided"] is True
        assert dump["ensemble_config"][f"pass{number}"]["qwen_params"] == json.loads(
            getattr(args, f"pass{number}_qwen_params")
        )


@pytest.mark.parametrize("number", [1, 2])
def test_dump_rejects_malformed_qwen_json_with_runtime_message(tmp_path, number):
    argv = [
        "--ensemble",
        "--pass1-pipeline",
        "qwen",
        "--pass2-pipeline",
        "qwen",
        f"--pass{number}-qwen-params",
        "{not-json",
    ]
    completed, dump_path = run_dump(argv, tmp_path)
    assert completed.returncode != 0
    assert f"Invalid JSON in --pass{number}-qwen-params" in completed.stdout + completed.stderr
    assert not dump_path.exists()


def test_dump_does_not_import_model_runtimes(tmp_path):
    guard_dir = tmp_path / "guard"
    guard_dir.mkdir()
    (guard_dir / "sitecustomize.py").write_text(
        "import sys\n"
        "class BlockModelImports:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname.split('.')[0] in {'torch', 'qwen_asr', 'stable_whisper'}:\n"
        "            raise RuntimeError('T7 model import forbidden: ' + fullname)\n"
        "        return None\n"
        "sys.meta_path.insert(0, BlockModelImports())\n",
        encoding="utf-8",
    )
    env = {"PYTHONPATH": os.pathsep.join((str(guard_dir), str(REPO_ROOT)))}
    completed, dump_path = run_dump(
        ["--ensemble", "--pass1-pipeline", "qwen", "--pass2-pipeline", "qwen"],
        tmp_path,
        env=env,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    dump = json.loads(dump_path.read_text(encoding="utf-8"))
    assert dump["translation_config"] == {
        "enabled": False,
        "provider": "deepseek",
        "target_language": "english",
        "tone": "standard",
        "model": None,
        "api_key_provided": False,
        "endpoint": None,
        "max_batch_size": 30,
        "max_retries": 3,
        "gpu_layers": -1,
        "temperature": None,
        "top_p": None,
        "stream": False,
        "title": None,
        "actress": None,
        "plot": None,
    }
    assert dump["ensemble_config"]["pass1"]["qwen_params"] is None
    assert dump["ensemble_config"]["pass2"]["qwen_params"] is None


def test_single_pass_qwen_dump_resolves_vad_and_alignment(tmp_path):
    completed, dump_path = run_dump(
        ["--mode", "qwen", "--qwen-segmenter", "firered-vad",
         "--qwen-timestamp-mode", "aligner_vad_fallback", "--qwen-stepdown-initial-group", "4.5"],
        tmp_path,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    config = json.loads(dump_path.read_text(encoding="utf-8"))["qwen_config"]
    assert config["segmenter_config"]["max_speech_duration_s"] == 4
    assert config["timestamp_mode"] == "aligner_vad_fallback"
    assert config["stepdown_initial_group"] == 4.5


def test_dump_rejects_non_object_qwen_parameters(tmp_path):
    completed, dump_path = run_dump(
        ["--ensemble", "--pass1-pipeline", "qwen", "--pass1-qwen-params", "[1]"],
        tmp_path,
    )
    assert completed.returncode != 0
    assert "--pass1-qwen-params must be a JSON object" in completed.stdout + completed.stderr
    assert not dump_path.exists()


@pytest.mark.parametrize("filter_override", [None, True, False])
def test_two_qwen_passes_preserve_short_replies_by_default(filter_override):
    config = {"inputs": ["input.mp4"]}
    for key in ("pass1", "pass2"):
        config[key] = {
            "enabled": True, "pipeline": "qwen", "isQwen": True,
            "model": "Qwen/Qwen3-ASR-1.7B", "customized": filter_override is not None,
            "params": {"drop_nonverbal_lines": filter_override},
        }
    argv = build_args(config)
    for key in ("pass1", "pass2"):
        packed = json.loads(argv[argv.index(f"--{key}-qwen-params") + 1])
        assert packed["drop_nonverbal_lines"] is bool(filter_override)
        assert packed.get("generator_backend", "qwen3") == "qwen3"
