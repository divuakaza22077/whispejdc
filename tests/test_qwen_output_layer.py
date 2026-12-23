"""Checkpoint tests adapted from meizhong986/WhisperJAV 18d29a5, issue #494."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from whisperjav.modules import qwen_asr
from whisperjav.modules.qwen_asr import INPUT_EMBEDDINGS, OUTPUT_LAYER, QwenASR, _checkpoint_tensor_names
from whisperjav.modules.qwen_errors import PREFIX as UNUSABLE_PREFIX
from whisperjav.modules.qwen_errors import QwenModelUnusable

REPO = Path(__file__).resolve().parent.parent


def _fake_asr(model_id="someone/Qwen3-ASR-fine-tune", vocab=12, hidden=4, head_rows=None, tied=True):
    """A QwenASR whose ``model`` has the attribute chain of the fork's Qwen3ASRModel, with tiny layers."""
    asr = QwenASR.__new__(QwenASR)
    asr.model_id = model_id
    embed = torch.nn.Embedding(vocab, hidden)
    head = torch.nn.Linear(hidden, head_rows or vocab, bias=False)
    thinker = SimpleNamespace(
        lm_head=head,
        get_input_embeddings=lambda: embed,
        config=SimpleNamespace(text_config=SimpleNamespace(tie_word_embeddings=tied)),
    )
    asr.model = SimpleNamespace(model=SimpleNamespace(thinker=thinker))
    asr._standalone_aligner = None
    return asr, head, embed


def _names(monkeypatch, names):
    monkeypatch.setattr(qwen_asr, "_checkpoint_tensor_names", lambda model_id: names)


# ── the copy ──────────────────────────────────────────────────────────────────


def test_a_model_without_an_output_layer_gets_its_input_embeddings(monkeypatch):
    asr, head, embed = _fake_asr()
    _names(monkeypatch, {INPUT_EMBEDDINGS, "thinker.model.norm.weight"})
    asr._ensure_output_layer()
    assert torch.equal(head.weight, embed.weight)


def test_a_model_that_stores_its_output_layer_is_left_as_it_is(monkeypatch):
    asr, head, embed = _fake_asr()
    before = head.weight.detach().clone()
    _names(monkeypatch, {INPUT_EMBEDDINGS, OUTPUT_LAYER})
    asr._ensure_output_layer()
    assert torch.equal(head.weight, before) and not torch.equal(head.weight, embed.weight)


def test_unverified_checkpoint_keeps_loader_weights(monkeypatch):
    asr, head, _ = _fake_asr()
    saved = head.weight.detach().clone()
    _names(monkeypatch, None)
    asr._ensure_output_layer()
    assert torch.equal(saved, head.weight)


def test_a_model_whose_output_layer_equals_its_embeddings_is_left_alone(monkeypatch):
    """The standard Qwen3-ASR models store an output layer byte for byte equal to their input embeddings."""
    _names(monkeypatch, None)
    asr, head, embed = _fake_asr()
    with torch.no_grad():
        head.weight.copy_(embed.weight)
    before = head.weight.data_ptr()
    asr._ensure_output_layer()
    assert torch.equal(head.weight, embed.weight) and head.weight.data_ptr() == before


# ── the stop (owner W491 2) ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    "names, kwargs, reason",
    [
        ({"thinker.model.norm.weight"}, {}, "its file has no input embeddings to make one from"),
        (
            {INPUT_EMBEDDINGS},
            {"tied": False},
            "its settings say the output layer is not the same as the input embeddings",
        ),
        ({INPUT_EMBEDDINGS}, {"head_rows": 5}, "do not fit the output layer"),
    ],
)
def test_a_model_that_cannot_take_the_copy_stops_with_a_plain_message(monkeypatch, names, kwargs, reason):
    asr, _, _ = _fake_asr(**kwargs)
    _names(monkeypatch, names)
    with pytest.raises(QwenModelUnusable) as stop:
        asr._ensure_output_layer()
    text = str(stop.value)
    assert text.startswith("stopped before transcription: the ASR model someone/Qwen3-ASR-fine-tune cannot be used.")
    assert reason in text and "Choose another Qwen3-ASR model, for example Qwen/Qwen3-ASR-1.7B." in text
    assert asr.model is None, "the model is freed before the stop (review 1.5)"


def test_a_model_whose_layers_cannot_be_reached_is_named_as_a_fault_of_whisperjav(monkeypatch):
    asr, _, _ = _fake_asr()
    asr.model = SimpleNamespace(model=SimpleNamespace())
    _names(monkeypatch, {INPUT_EMBEDDINGS})
    with pytest.raises(QwenModelUnusable) as stop:
        asr._ensure_output_layer()
    text = str(stop.value)
    assert text.startswith(UNUSABLE_PREFIX + "someone/Qwen3-ASR-fine-tune could not be checked:")
    assert "This is a fault in WhisperJAV, not in the model; please report it." in text and asr.model is None


def test_both_load_paths_make_the_copy():
    src = (REPO / "whisperjav" / "modules" / "qwen_asr.py").read_text(encoding="utf-8")
    for start, end in (
        ("def load_model(self)", "def transcribe("),
        ("def load_model_text_only(self)", "def load_aligner_only(self)"),
    ):
        body = src[src.index(start) : src.index(end)]
        assert (
            body.index("from_pretrained(")
            < body.index("self._ensure_output_layer()")
            < body.index("self._apply_generation_config()")
        )


# ── reading the model file's tensor names ─────────────────────────────────────


def test_the_names_come_from_one_safetensors_file(tmp_path):
    save_file(
        {INPUT_EMBEDDINGS: torch.zeros(2, 2), "thinker.model.norm.weight": torch.zeros(2)},
        str(tmp_path / "model.safetensors"),
    )
    assert _checkpoint_tensor_names(str(tmp_path)) == {INPUT_EMBEDDINGS, "thinker.model.norm.weight"}


def test_the_names_come_from_the_index_of_a_split_model(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    OUTPUT_LAYER: "model-00002-of-00002.safetensors",
                    INPUT_EMBEDDINGS: "model-00001-of-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    assert _checkpoint_tensor_names(str(tmp_path)) == {OUTPUT_LAYER, INPUT_EMBEDDINGS}


def test_a_folder_without_safetensors_gives_no_names(tmp_path):
    (tmp_path / "pytorch_model.bin").write_bytes(b"")
    assert _checkpoint_tensor_names(str(tmp_path)) is None


def test_a_model_id_not_in_the_cache_gives_no_names():
    assert _checkpoint_tensor_names("nobody-at-all/no-such-model-xyz") is None
