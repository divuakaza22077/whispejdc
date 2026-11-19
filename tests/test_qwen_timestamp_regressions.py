"""Model-free regressions for Qwen/ChronosJAV synthetic timing."""

from whisperjav.modules.subtitle_pipeline.reconstruction import split_frame_to_words


def test_vad_only_synthetic_words_do_not_fill_internal_silence():
    words = split_frame_to_words(
        "一。二。",
        1.0,
        2.2,
        speech_regions=[(1.0, 1.5), (1.8, 2.2)],
    )

    assert words
    assert all(not (1.5 < word["start"] < 1.8) for word in words)
    assert all(not (1.5 < word["end"] < 1.8) for word in words)
    assert words[0]["start"] == 1.0
    assert words[-1]["end"] == 2.2


def test_vad_only_short_text_uses_speech_boundaries():
    words = split_frame_to_words(
        "短句",
        0.0,
        3.0,
        speech_regions=[(0.2, 0.8), (2.0, 2.4)],
    )

    assert words == [{"word": "短句", "start": 0.2, "end": 2.4}]
