"""Model-free regressions for Qwen/ChronosJAV synthetic timing."""

from types import SimpleNamespace

import numpy as np
import pytest

from whisperjav.modules.subtitle_pipeline.reconstruction import split_frame_to_words
from whisperjav.modules.subtitle_pipeline.aligners.qwen3 import Qwen3ForcedAlignerAdapter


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


# ---------------------------------------------------------------------------
# D3 regressions: Qwen3 aligner duration bound + strict positive word durations
# (no model loads — QwenASR is stubbed; real merge_master_with_timestamps runs)
# ---------------------------------------------------------------------------


def make_adapter(durations=None, items=None, epsilon=0.05, master="あいう"):
    adapter = Qwen3ForcedAlignerAdapter(duration_epsilon=epsilon)
    items = items if items is not None else [
        SimpleNamespace(text="あ", start_time=0.0, end_time=0.5),
        SimpleNamespace(text="い", start_time=0.5, end_time=1.0),
        SimpleNamespace(text="う", start_time=1.0, end_time=1.5),
    ]
    stub = SimpleNamespace(
        align_standalone=lambda audio_paths, texts, language, audio_durations: [
            SimpleNamespace(items=items) for _ in texts
        ]
    )
    adapter._asr = stub
    adapter._loaded = True
    return adapter


def align_one(adapter, durations, master="あいう"):
    results = adapter.align_batch(
        audio_paths=[np.zeros(16000, dtype=np.float32)],
        texts=[master],
        language="ja",
        audio_durations=durations,
    )
    return results[0]


def test_timestamps_beyond_audio_duration_are_rejected():
    # Last word ends at 2.4 s but the scene audio is only 2.0 s long.
    items = [
        SimpleNamespace(text="あ", start_time=0.0, end_time=0.5),
        SimpleNamespace(text="い", start_time=0.5, end_time=1.0),
        SimpleNamespace(text="う", start_time=1.0, end_time=2.4),
    ]
    result = align_one(make_adapter(items=items), durations=[2.0])

    assert result.metadata["invalid_alignment"] is True
    assert result.words == []
    assert result.metadata["duration_valid"] is False
    assert result.metadata["times_valid"] is True


def test_zero_duration_word_is_rejected():
    # い has start_time == end_time (zero duration) — must be rejected.
    items = [
        SimpleNamespace(text="あ", start_time=0.0, end_time=0.5),
        SimpleNamespace(text="い", start_time=1.0, end_time=1.0),
        SimpleNamespace(text="う", start_time=1.0, end_time=1.5),
    ]
    result = align_one(make_adapter(items=items), durations=[2.0])

    assert result.metadata["invalid_alignment"] is True
    assert result.words == []
    assert result.metadata["times_valid"] is False


def test_epsilon_boundary_is_accepted():
    # end 2.02 <= duration 2.0 + default epsilon 0.05 → accepted.
    items = [
        SimpleNamespace(text="あ", start_time=0.0, end_time=0.5),
        SimpleNamespace(text="い", start_time=0.5, end_time=1.0),
        SimpleNamespace(text="う", start_time=1.0, end_time=2.02),
    ]
    result = align_one(make_adapter(items=items), durations=[2.0])

    assert result.words
    assert "invalid_alignment" not in result.metadata


def test_beyond_epsilon_is_rejected():
    # end 2.06 > duration 2.0 + epsilon 0.05 → rejected.
    items = [
        SimpleNamespace(text="あ", start_time=0.0, end_time=0.5),
        SimpleNamespace(text="い", start_time=0.5, end_time=1.0),
        SimpleNamespace(text="う", start_time=1.0, end_time=2.06),
    ]
    result = align_one(make_adapter(items=items), durations=[2.0])

    assert result.metadata["invalid_alignment"] is True
    assert result.words == []
    assert result.metadata["duration_valid"] is False


@pytest.mark.parametrize("durations", [None, [None]])
def test_missing_duration_skips_bound(durations):
    """Controller ruling: when a scene's duration is unknown (no list, or a
    None entry), the duration bound is SKIPPED (duration_valid is vacuously
    True); all other validations still apply. Default items end at 1.5 s and
    must be accepted even without any duration information."""
    result = align_one(make_adapter(), durations=durations)

    assert result.words
    assert "invalid_alignment" not in result.metadata


def test_custom_epsilon_is_honored():
    # epsilon=0.0 → end 2.02 exceeds duration 2.0 exactly → rejected.
    items = [
        SimpleNamespace(text="あ", start_time=0.0, end_time=0.5),
        SimpleNamespace(text="い", start_time=0.5, end_time=1.0),
        SimpleNamespace(text="う", start_time=1.0, end_time=2.02),
    ]
    result = align_one(make_adapter(items=items, epsilon=0.0), durations=[2.0])

    assert result.metadata["invalid_alignment"] is True
    assert result.words == []
    assert result.metadata["duration_valid"] is False


def test_rejection_metadata_contract():
    # T4 consumes exactly these keys on rejection — no more, no less.
    items = [
        SimpleNamespace(text="あ", start_time=0.0, end_time=0.5),
        SimpleNamespace(text="い", start_time=0.5, end_time=1.0),
        SimpleNamespace(text="う", start_time=1.0, end_time=2.4),
    ]
    result = align_one(make_adapter(items=items), durations=[2.0])

    assert set(result.metadata.keys()) == {
        "scene_index",
        "aligner",
        "invalid_alignment",
        "text_match",
        "times_valid",
        "duration_valid",
    }
    assert result.metadata["scene_index"] == 0
    assert result.metadata["aligner"] == "qwen3"
    assert result.metadata["invalid_alignment"] is True
    assert result.metadata["text_match"] is True
    assert result.metadata["times_valid"] is True
    assert result.metadata["duration_valid"] is False


def test_valid_alignment_with_duration_still_accepted():
    # Regression guard: default items (end 1.5) within duration 2.0 → accepted.
    result = align_one(make_adapter(), durations=[2.0])

    assert result.words
    assert "invalid_alignment" not in result.metadata
    assert result.metadata["merged_word_count"] == 3
