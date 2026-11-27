"""D4: one invalid frame used to discard ALL of a file's alignments.

A frame whose alignment fails integrity validation (T3 rejection metadata:
invalid_alignment=True) must not throw away the other frames' valid aligner
timestamps. The orchestrator keeps them (Branch A) and step 9 fills ONLY the
invalid frames with speech-region synthetic words, so their text survives the
merge (empty word lists are silently skipped there). A fully-invalid file still
falls back cleanly to the aligner-free path (#436 semantics unchanged).

No model is loaded: the aligner is a stub returning canned AlignmentResults.
Pattern follows tests/test_aligner_load_failure_436.py.
"""
import inspect
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("soundfile")

from whisperjav.modules.subtitle_pipeline.orchestrator import DecoupledSubtitlePipeline
from whisperjav.modules.subtitle_pipeline.types import (
    AlignmentResult,
    HardeningConfig,
    TemporalFrame,
    TimestampMode,
    WordTimestamp,
)

TEXTS = ["出身福島なんですね。", "どうして?", "はい、そうです。"]

LEGACY_FULL_INVALID_NOTE = (
    "ForcedAligner returned text/timestamp data that failed integrity validation; "
    "subtitle times come from speech regions instead; the text is kept"
)


class _StubAligner:
    """Returns valid frame-relative words unless the text is designated invalid.

    Valid words: two chunks at frame-relative 0.05-0.45 and 0.45-0.85 (inside
    the 0.9 s test frames). Invalid results carry the exact T3 rejection
    metadata contract.
    """

    def __init__(self, invalid_texts=()):
        self.invalid_texts = set(invalid_texts)
        self.unloaded = False

    def load(self):
        pass

    def unload(self):
        self.unloaded = True

    def align_batch(self, audio_paths, texts, language, audio_durations):
        return [self._result(t) for t in texts]

    def align(self, audio_path, text, language, audio_durations):
        return self._result(text)

    def _result(self, text):
        if text in self.invalid_texts:
            return AlignmentResult(words=[], metadata={
                "scene_index": 0,
                "aligner": "stub",
                "invalid_alignment": True,
                "text_match": True,
                "times_valid": True,
                "duration_valid": False,
            })
        mid = len(text) // 2
        return AlignmentResult(words=[
            WordTimestamp(text[:mid], 0.05, 0.45),
            WordTimestamp(text[mid:], 0.45, 0.85),
        ])


class _BatchFailingStubAligner(_StubAligner):
    """Batch path raises; the orchestrator must retry per frame via align()."""

    def align_batch(self, audio_paths, texts, language, audio_durations):
        raise RuntimeError("batch exploded")


class _ShortBatchStubAligner(_StubAligner):
    """Return one batch result so unpack raises, then use configurable retries."""

    def __init__(self, first_batch_result, retry_invalid_texts=(), retry_raising_texts=()):
        super().__init__(invalid_texts=retry_invalid_texts)
        self.first_batch_result = first_batch_result
        self.retry_raising_texts = set(retry_raising_texts)

    def align_batch(self, audio_paths, texts, language, audio_durations):
        return [self.first_batch_result]

    def align(self, audio_path, text, language, audio_durations):
        if text in self.retry_raising_texts:
            raise RuntimeError("per-frame exploded")
        return self._result(text)


def _orchestrator(aligner):
    return DecoupledSubtitlePipeline(
        framer=object(), generator=object(), cleaner=object(), aligner=aligner,
        hardening_config=HardeningConfig(timestamp_mode=TimestampMode.ALIGNER_WITH_VAD_FALLBACK),
    )


def _wav(tmp_path, name="scene_0000.wav", seconds=3.0):
    import soundfile as sf

    wav = tmp_path / name
    n = int(16000 * seconds)
    sf.write(str(wav), (0.1 * np.sin(np.linspace(0, 2000, n))).astype(np.float32), 16000)
    return wav


def _frames3():
    return [[TemporalFrame(0.0, 0.9), TemporalFrame(1.0, 1.9), TemporalFrame(2.0, 2.9)]]


def test_partial_invalid_keeps_valid_frames(tmp_path):
    wav = _wav(tmp_path)
    frames = _frames3()
    texts = [list(TEXTS)]
    orch = _orchestrator(_StubAligner(invalid_texts=[TEXTS[1]]))

    alignments = orch._step5_7_align(frames, [[wav, wav, wav]], texts, [3.0])

    assert alignments is not None, "one invalid frame must not discard the whole file"
    assert "".join(w["word"] for w in alignments[0][0]) == TEXTS[0]
    assert "".join(w["word"] for w in alignments[0][2]) == TEXTS[2]
    assert alignments[0][1] == []
    assert orch.alignment_partial is not None
    assert "1 of 3" in orch.alignment_partial
    assert orch.alignment_partial.endswith("the text is kept")
    assert orch.alignment_unavailable is None


def test_step9_fills_invalid_frame_with_speech_region_timing(tmp_path):
    wav = _wav(tmp_path)
    frames = _frames3()
    texts = [list(TEXTS)]
    orch = _orchestrator(_StubAligner(invalid_texts=[TEXTS[1]]))

    alignments = orch._step5_7_align(frames, [[wav, wav, wav]], texts, [3.0])
    assert alignments is not None

    # Per-frame speech regions, indexed by frame: only frame 1 has one.
    # Empty lists (not None) match VadGroupedFramer output;
    # _get_speech_regions flattens these for hardening.
    results = orch._step9_reconstruct_and_harden(
        frames, texts, alignments, [wav], [3.0],
        frame_speech_regions=[[[], [(1.1, 1.4)], []]],
        scene_speech_regions=None,
    )
    result, diag = results[0]
    assert result is not None and diag.get("error") is None

    kept = "".join(seg.text for seg in result.segments).replace(" ", "")
    for text in TEXTS:
        assert text.replace(" ", "") in kept

    by_text = {t: seg for seg in result.segments for t in TEXTS if t in seg.text}
    # Frame 1: synthetic timing lands inside its speech region, not in silence.
    assert 1.1 <= by_text[TEXTS[1]].start < 1.4
    # Frames 0/2 keep aligner-derived times (frame-relative 0.05 + frame.start).
    assert by_text[TEXTS[0]].start == pytest.approx(0.05)
    assert by_text[TEXTS[2]].start == pytest.approx(2.05)
    assert diag["alignment_fallback_frames"] == [1]


def test_all_invalid_falls_back_cleanly(tmp_path):
    wav = _wav(tmp_path)
    frames = _frames3()
    texts = [list(TEXTS)]
    orch = _orchestrator(_StubAligner(invalid_texts=TEXTS))

    alignments = orch._step5_7_align(frames, [[wav, wav, wav]], texts, [3.0])

    assert alignments is None
    assert orch.alignment_unavailable == LEGACY_FULL_INVALID_NOTE
    assert orch.alignment_partial is None

    results = orch._step9_reconstruct_and_harden(frames, texts, alignments, [wav], [3.0], [None], None)
    kept = "".join(seg.text for seg in results[0][0].segments).replace(" ", "")
    assert "福島" in kept and "どうして" in kept and "そうです" in kept


def test_valid_run_has_no_partial_note(tmp_path):
    wav = _wav(tmp_path)
    frames = _frames3()
    texts = [list(TEXTS)]
    orch = _orchestrator(_StubAligner())

    alignments = orch._step5_7_align(frames, [[wav, wav, wav]], texts, [3.0])

    assert alignments is not None
    assert orch.alignment_partial is None
    assert orch.alignment_unavailable is None

    results = orch._step9_reconstruct_and_harden(
        frames, texts, alignments, [wav], [3.0],
        frame_speech_regions=[[[], [], []]], scene_speech_regions=None,
    )
    # Documented choice: Branch A always records the key, even when empty.
    assert results[0][1]["alignment_fallback_frames"] == []


def test_both_pipelines_report_partial():
    root = Path(__file__).resolve().parents[1] / "whisperjav" / "pipelines"
    for name in ("qwen_pipeline.py", "decoupled_pipeline.py"):
        src = (root / name).read_text(encoding="utf-8")
        assert "self.degradations.append(self._subtitle_pipeline.alignment_partial)" in src, name


def test_partial_note_cleared_for_next_file():
    src = inspect.getsource(DecoupledSubtitlePipeline.process_scenes)
    assert "self.alignment_partial = None" in src


def test_multi_scene_partial_indexing(tmp_path):
    wav0 = _wav(tmp_path, "scene_0000.wav", seconds=2.0)
    wav1 = _wav(tmp_path, "scene_0001.wav", seconds=2.0)
    frames = [
        [TemporalFrame(0.0, 0.9), TemporalFrame(1.0, 1.9)],
        [TemporalFrame(0.0, 0.9), TemporalFrame(1.0, 1.9)],
    ]
    texts = [["あいうえお。", "かきくけこ。"], ["さしすせそ。", "たちつてと。"]]
    orch = _orchestrator(_StubAligner(invalid_texts=["さしすせそ。"]))

    alignments = orch._step5_7_align(frames, [[wav0, wav0], [wav1, wav1]], texts, [2.0, 2.0])

    assert alignments is not None
    assert all(alignments[0]), "scene 0 must be untouched"
    assert alignments[1][0] == [] and alignments[1][1]
    assert "1 of 4" in orch.alignment_partial

    results = orch._step9_reconstruct_and_harden(
        frames, texts, alignments, [wav0, wav1], [2.0, 2.0],
        frame_speech_regions=[[[], []], [[(0.2, 0.6)], []]],
        scene_speech_regions=None,
    )
    assert results[0][1]["alignment_fallback_frames"] == []
    assert results[1][1]["alignment_fallback_frames"] == [0]


def test_per_frame_retry_path_tracks_partial_invalid(tmp_path):
    """The batch path can raise; the per-frame retry's invalid site must also
    keep valid frames instead of discarding the file."""
    wav = _wav(tmp_path)
    frames = _frames3()
    texts = [list(TEXTS)]
    orch = _orchestrator(_BatchFailingStubAligner(invalid_texts=[TEXTS[1]]))

    alignments = orch._step5_7_align(frames, [[wav, wav, wav]], texts, [3.0])

    assert alignments is not None
    assert "".join(w["word"] for w in alignments[0][0]) == TEXTS[0]
    assert "".join(w["word"] for w in alignments[0][2]) == TEXTS[2]
    assert alignments[0][1] == []
    assert "1 of 3" in orch.alignment_partial
    assert orch.alignment_unavailable is None


def test_batch_unpack_failure_rolls_back_invalid_records_before_retry(tmp_path):
    """A short batch list records frame 0 invalid, then retry must replace it."""
    wav = _wav(tmp_path)
    frames = [[TemporalFrame(0.0, 0.9), TemporalFrame(1.0, 1.9)]]
    texts = [TEXTS[:2]]
    invalid_frame0 = _StubAligner(invalid_texts=[TEXTS[0]])._result(TEXTS[0])
    aligner = _ShortBatchStubAligner(
        invalid_frame0,
        retry_invalid_texts=[TEXTS[0]],
    )
    orch = _orchestrator(aligner)

    alignments = orch._step5_7_align(frames, [[wav, wav]], texts, [2.0])

    assert alignments is not None, "retry must not double-count frame 0 as invalid"
    assert alignments[0][0] == []
    assert "".join(w["word"] for w in alignments[0][1]) == TEXTS[1]
    assert orch.alignment_partial is not None
    assert "1 of 2" in orch.alignment_partial
    assert orch.alignment_unavailable is None


def test_retry_recovery_clears_stale_invalid_record(tmp_path):
    """A frame invalid during unpack but valid on retry leaves no partial note."""
    wav = _wav(tmp_path)
    frames = [[TemporalFrame(0.0, 0.9), TemporalFrame(1.0, 1.9)]]
    texts = [TEXTS[:2]]
    invalid_frame0 = _StubAligner(invalid_texts=[TEXTS[0]])._result(TEXTS[0])
    orch = _orchestrator(_ShortBatchStubAligner(invalid_frame0))

    alignments = orch._step5_7_align(frames, [[wav, wav]], texts, [2.0])

    assert alignments is not None
    assert "".join(w["word"] for w in alignments[0][0]) == TEXTS[0]
    assert "".join(w["word"] for w in alignments[0][1]) == TEXTS[1]
    assert orch.alignment_partial is None
    assert orch.alignment_unavailable is None


def test_retry_exception_clears_partial_batch_assignment(tmp_path):
    """A batch assignment cannot survive when that frame's retry raises."""
    wav = _wav(tmp_path)
    frames = [[TemporalFrame(0.0, 0.9), TemporalFrame(1.0, 1.9)]]
    texts = [TEXTS[:2]]
    valid_frame0 = _StubAligner()._result(TEXTS[0])
    aligner = _ShortBatchStubAligner(
        valid_frame0,
        retry_raising_texts=[TEXTS[0]],
    )
    orch = _orchestrator(aligner)

    alignments = orch._step5_7_align(frames, [[wav, wav]], texts, [2.0])

    assert alignments is not None
    assert alignments[0][0] == [], "stale batch words must be cleared before retry"
    assert "".join(w["word"] for w in alignments[0][1]) == TEXTS[1]
    assert orch.alignment_partial is not None
    assert "1 of 2" in orch.alignment_partial
    assert orch.alignment_unavailable is None
