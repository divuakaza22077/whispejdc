"""Model-free regressions for Qwen/ChronosJAV synthetic timing."""

import pytest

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


def test_second_chunk_starts_at_next_speech_region_not_silence():
    words = split_frame_to_words("あいうえお。かきくけこ。", 0.5, 3.0,
                                 speech_regions=[(1.0, 1.5), (2.0, 2.5)])
    assert words[1]["start"] >= 2.0          # currently 1.5 → fails before fix
    assert words[0]["end"] == 1.5            # end stays at region end, no silence jump
    assert words[1]["start"] == 2.0


def test_every_chunk_lies_inside_speech_and_has_positive_duration():
    regions = [(1.0, 1.5), (2.0, 2.5), (4.0, 4.2)]
    words = split_frame_to_words("あ。い。う。え。お。か。", 0.5, 5.0, speech_regions=regions)
    for w in words:
        assert w["end"] > w["start"]
        assert any(s <= w["start"] < e for s, e in regions)
    # monotonic, non-overlapping
    for a, b in zip(words, words[1:]):
        assert a["end"] <= b["start"] + 1e-9


def test_overlapping_and_unsorted_regions_are_merged():
    words = split_frame_to_words("あいうえお。かきくけこ。", 0.0, 3.0,
                                 speech_regions=[(2.0, 2.5), (1.0, 1.6), (1.4, 1.8)])
    assert words[0]["start"] >= 1.0 and words[-1]["end"] <= 2.5


def test_min_display_duration_extended_but_never_overlaps_next_chunk():
    words = split_frame_to_words("あ。い。", 0.5, 3.0,
                                 speech_regions=[(1.0, 1.1), (2.0, 2.1)])
    assert len(words) == 2
    assert words[0]["start"] == 1.0
    # 0.1 s chunk extended toward 0.2 s, but never past the next chunk's start
    assert words[0]["end"] == pytest.approx(1.2)
    assert words[0]["end"] <= words[1]["start"]
    assert words[1]["start"] == 2.0
    # last chunk extended toward 0.2 s, capped at frame end
    assert words[1]["end"] == pytest.approx(2.2)
    assert all(w["end"] > w["start"] for w in words)


def test_min_display_duration_yields_to_frame_end_and_next_start():
    # Tiny speech near the frame end: 0.2 s target yields to the caps,
    # but every chunk must still have positive duration.
    words = split_frame_to_words("あ。い。", 0.5, 1.1,
                                 speech_regions=[(1.0, 1.05)])
    assert len(words) == 2
    assert words[0]["end"] <= words[1]["start"] + 1e-9
    assert words[-1]["end"] <= 1.1
    assert all(w["end"] > w["start"] for w in words)


def test_single_chunk_min_display_duration_capped_at_frame_end():
    words = split_frame_to_words("短句", 0.5, 3.0, speech_regions=[(1.0, 1.05)])
    assert len(words) == 1
    assert words[0]["start"] == 1.0
    assert words[0]["end"] == pytest.approx(1.2)
    # Same tiny region, but the frame ends before 0.2 s can be reached
    words = split_frame_to_words("短句", 0.5, 1.1, speech_regions=[(1.0, 1.05)])
    assert words[0]["start"] == 1.0
    assert words[0]["end"] == pytest.approx(1.1)


def test_adjacent_regions_merge_no_silence_jump():
    # Touching regions behave as one (1.0, 2.0) region: a chunk boundary
    # at 1.5 is contiguous speech, not a silence jump.
    words = split_frame_to_words("あいうえお。かきくけこ。", 0.5, 3.0,
                                 speech_regions=[(1.0, 1.5), (1.5, 2.0)])
    assert words[0]["start"] == 1.0
    assert words[0]["end"] == pytest.approx(1.5)
    assert words[1]["start"] == pytest.approx(1.5)
    assert words[-1]["end"] == pytest.approx(2.0)
