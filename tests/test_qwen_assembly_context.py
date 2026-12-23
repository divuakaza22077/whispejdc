"""Model-free checks for Qwen3 frame context and generation limits."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from whisperjav.modules.subtitle_pipeline.cleaners.passthrough import PassthroughCleaner
from whisperjav.modules.subtitle_pipeline.generators.qwen3 import Qwen3TextGenerator
from whisperjav.modules.subtitle_pipeline.orchestrator import DecoupledSubtitlePipeline
from whisperjav.modules.subtitle_pipeline.types import HardeningConfig, TemporalFrame


@pytest.mark.parametrize("force_batch_retry", [False, True])
def test_frame_context_and_duration_survive_assembly_retries(monkeypatch, force_batch_retry):
    generator = Qwen3TextGenerator()
    asr = Mock()

    def transcribe(**kwargs):
        count = len(kwargs["audio_paths"])
        if count == 2 and force_batch_retry:
            raise RuntimeError("trigger per-frame retry")
        return ["はい。"] * count

    asr.transcribe_text_only.side_effect = transcribe
    generator._asr = asr
    generator._loaded = True
    monkeypatch.setattr(generator, "load", lambda: None)
    monkeypatch.setattr(generator, "unload", lambda: None)
    monkeypatch.setattr(DecoupledSubtitlePipeline, "_safe_cuda_cleanup", lambda self: None)

    context = "人名：田中"
    pipeline = DecoupledSubtitlePipeline(
        framer=SimpleNamespace(),
        generator=generator,
        cleaner=PassthroughCleaner(),
        aligner=None,
        hardening_config=HardeningConfig(),
        context=context,
    )
    frames = [TemporalFrame(0.0, 0.5), TemporalFrame(0.5, 1.5)]
    audio = [np.zeros(8000, dtype=np.float32), np.zeros(16000, dtype=np.float32)]

    assert pipeline._step2_4_generate_and_clean([frames], [audio], [1.5]) == [["はい。", "はい。"]]
    calls = [call.kwargs for call in asr.transcribe_text_only.call_args_list]
    assert [call["contexts"] for call in calls] == (
        [[context, context], [context], [context]] if force_batch_retry else [[context, context]]
    )
    assert [call["audio_durations"] for call in calls] == (
        [[0.5, 1.0], [0.5], [1.0]] if force_batch_retry else [[0.5, 1.0]]
    )


def test_single_frame_can_explicitly_clear_default_context():
    generator = Qwen3TextGenerator()
    generator._asr = Mock()
    generator._asr.transcribe_text_only.return_value = ["はい。"]
    generator._loaded = True
    generator.generate(np.zeros(8000, dtype=np.float32), context="")

    assert generator._asr.transcribe_text_only.call_args.kwargs["contexts"] == [""]


@pytest.mark.parametrize("word", ["気持ちいい", "きもちいい", "気持ち良い", "キモチイイ", "イク", "いく", "逝く"])
def test_official_pass_through_in_japanese_qwen_only(word):
    from whisperjav.modules.assembly_text_cleaner import AssemblyTextCleaner
    from whisperjav.modules.subtitle_pipeline.cleaners.qwen3 import Qwen3TextCleaner

    cleaner = Qwen3TextCleaner()
    cleaner._cleaner._hallucination_set = {word, "偽物"}
    assert cleaner.clean(word) == word
    assert not cleaner.clean("偽物")
    strict = AssemblyTextCleaner()
    strict._hallucination_set = {word}
    assert not strict.clean(word)[0]


def test_passthrough_rejects_loops_and_unrelated_words():
    from whisperjav.modules.qwen_passthrough import spare_sentence

    assert spare_sentence("ｲｸっ！", "ｲｸっ！")
    assert not spare_sentence("イク", "イク、" * 15)
    assert not spare_sentence("イクラ", "イクラ")


def test_upstream_words_are_available_as_translation_hints():
    import json
    from pathlib import Path

    from whisperjav.translate.local_context import DEFAULTS, hints, load_glossary

    terms = Path(__file__).parents[1] / "whisperjav/data/hallucination_filters/passthrough_v01.json"
    glossary = load_glossary(DEFAULTS / "jav.json")
    for word in json.loads(terms.read_text())["japanese"]:
        assert list(hints([SimpleNamespace(content=word)], glossary, []))
