"""Focused robustness tests for the direct local-json translation provider."""

import hashlib
import json
import time
import urllib.error
from datetime import timedelta
from io import BytesIO
from pathlib import Path

import pytest
import srt

from whisperjav.translate import local_json


def _write_source(path: Path, contents: list[str], ids: list[int] | None = None) -> list[srt.Subtitle]:
    ids = ids or list(range(1, len(contents) + 1))
    subtitles = [
        srt.Subtitle(
            index=cue_id,
            start=timedelta(seconds=position),
            end=timedelta(seconds=position + 1),
            content=content,
        )
        for position, (cue_id, content) in enumerate(zip(ids, contents))
    ]
    path.write_text(srt.compose(subtitles, reindex=False), encoding="utf-8")
    return subtitles


def _prompt_token_count(prompt: str) -> int:
    """Independent implementation of the brief's estimator contract."""
    cjk_ranges = (
        (0x1100, 0x11FF),
        (0x2E80, 0x2FFF),
        (0x3000, 0x303F),
        (0x3040, 0x30FF),
        (0x3130, 0x318F),
        (0x31F0, 0x31FF),
        (0x3400, 0x4DBF),
        (0x4E00, 0x9FFF),
        (0xA960, 0xA97F),
        (0xAC00, 0xD7AF),
        (0xD7B0, 0xD7FF),
        (0xF900, 0xFAFF),
        (0xFF66, 0xFF9D),
        (0xFFA0, 0xFFDC),
        (0x20000, 0x2FA1F),
        (0x30000, 0x323AF),
    )
    cjk = sum(any(start <= ord(char) <= end for start, end in cjk_ranges) for char in prompt)
    return 32 + cjk + (len(prompt) - cjk + 3) // 4


def _requested_items(prompt: str) -> list[dict]:
    line = prompt.split("Requested cues:\n", 1)[1].splitlines()[0]
    return json.loads(line)


def _install_recording_chat(monkeypatch, responder=None) -> list[dict]:
    calls: list[dict] = []

    def fake_chat(
        endpoint,
        *,
        model,
        prompt,
        temperature,
        top_p,
        timeout,
        api_key=None,
        expected_count=None,
        **options,
    ):
        items = _requested_items(prompt)
        calls.append(
            {
                "endpoint": endpoint,
                "model": model,
                "prompt": prompt,
                "temperature": temperature,
                "top_p": top_p,
                "timeout": timeout,
                "api_key": api_key,
                "expected_count": expected_count,
                "ids": [item["id"] for item in items],
                **options,
            }
        )
        if responder is not None:
            custom = responder(prompt, items, len(calls))
            if custom is not None:
                return custom
        translations = [{"id": item["id"], "text": "T" * max(20, len(item["text"]))} for item in items]
        return json.dumps({"translations": translations}, ensure_ascii=False)

    monkeypatch.setattr(local_json, "_post_chat_completion", fake_chat)
    return calls


class _Response:
    def __init__(self, body: str):
        self.body = body.encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def read(self) -> bytes:
        return self.body


def _chat_response(content: str = "ok") -> str:
    return json.dumps({"choices": [{"message": {"content": content}}]})


def test_prompt_token_estimator_is_deterministic_and_conservative():
    assert local_json.estimate_prompt_tokens("") == 32
    assert local_json.estimate_prompt_tokens("abcde") == 34
    assert local_json.estimate_prompt_tokens("あア한") == 35
    assert local_json.estimate_prompt_tokens("漢字ab") == 35
    assert local_json.estimate_prompt_tokens("😀😀😀😀😀") == 34
    assert local_json.estimate_prompt_tokens("𠮷") == 33


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("\uffa0\uffa1\uffa2\uffa3\uffa4\uffa5\uffa6\uffa7", 40),
        ("\u3000" * 8, 40),
        ("한글" * 4, 40),
        ("𠮷" * 8, 40),
    ],
)
def test_prompt_token_estimator_covers_cjk_range_boundaries(text, expected):
    assert local_json.estimate_prompt_tokens(text) == expected


def test_oversized_batch_drops_context_before_splitting(monkeypatch, tmp_path: Path):
    source = tmp_path / "input.srt"
    destination = tmp_path / "output.srt"
    subtitles = _write_source(source, ["あ" * 80 for _ in range(4)])
    half = local_json.LocalJsonBatch(tuple(subtitles[2:]))
    budget = _prompt_token_count(
        local_json.build_batch_prompt(
            half,
            source_lang="japanese",
            target_lang="english",
            tone="standard",
        )
    )
    original = local_json._make_batches(subtitles, max_batch_size=4)[0]
    assert (
        _prompt_token_count(
            local_json.build_batch_prompt(
                original,
                source_lang="japanese",
                target_lang="english",
                tone="standard",
            )
        )
        > budget
    )
    calls = _install_recording_chat(monkeypatch)

    result = local_json.translate_srt_local_json(
        source,
        destination,
        api_base="http://127.0.0.1:1234/v1",
        model="fake-model",
        max_batch_size=4,
        max_prompt_tokens=budget,
    )

    assert result == destination
    assert [call["ids"] for call in calls] == [[1, 2], [3, 4]]
    assert [call["expected_count"] for call in calls] == [2, 2]
    assert all(_prompt_token_count(call["prompt"]) <= budget for call in calls)
    assert all("Read-only surrounding context" not in call["prompt"] for call in calls)


def test_oversized_single_cue_names_id_and_budget_before_transport(monkeypatch, tmp_path: Path):
    source = tmp_path / "input.srt"
    destination = tmp_path / "output.srt"
    subtitles = _write_source(source, ["あ" * 500], ids=[7])
    prompt = local_json.build_batch_prompt(
        local_json.LocalJsonBatch(tuple(subtitles)),
        source_lang="japanese",
        target_lang="english",
        tone="standard",
    )
    budget = _prompt_token_count(prompt) - 1
    calls = _install_recording_chat(monkeypatch)

    with pytest.raises(local_json.LocalJsonTranslationError) as caught:
        local_json.translate_srt_local_json(
            source,
            destination,
            api_base="http://127.0.0.1:1234/v1",
            model="fake-model",
            max_prompt_tokens=budget,
        )

    assert "cue 7" in str(caught.value).lower()
    assert "budget" in str(caught.value).lower()
    assert str(budget) in str(caught.value)
    assert calls == []
    assert not destination.exists()


def test_batch_corrective_suffix_refits_after_validation_failure(monkeypatch, tmp_path: Path):
    source = tmp_path / "input.srt"
    destination = tmp_path / "output.srt"
    subtitles = _write_source(source, ["あ" * 80 for _ in range(4)])
    budget = _prompt_token_count(
        local_json.build_batch_prompt(
            local_json.LocalJsonBatch(tuple(subtitles[2:])),
            source_lang="japanese",
            target_lang="english",
            tone="standard",
        )
    )

    def responder(prompt, items, call_number):
        if call_number == 1:
            return '{"translations":[]}'
        return None

    calls = _install_recording_chat(monkeypatch, responder)
    local_json.translate_srt_local_json(
        source,
        destination,
        api_base="http://127.0.0.1:1234/v1",
        model="fake-model",
        max_batch_size=4,
        max_prompt_tokens=budget,
        max_retries=1,
    )

    assert [call["ids"] for call in calls] == [[1, 2], [1], [2], [3, 4]]
    assert all(_prompt_token_count(call["prompt"]) <= budget for call in calls)
    assert all("Read-only surrounding context" not in call["prompt"] for call in calls)
    assert all("previous response failed validation" in call["prompt"].lower() for call in calls[1:3])


def test_single_cue_repair_prompt_never_exceeds_budget(monkeypatch, tmp_path: Path):
    source = tmp_path / "input.srt"
    destination = tmp_path / "output.srt"
    subtitles = _write_source(source, ["あ", "い"])
    budget = _prompt_token_count(
        local_json.build_batch_prompt(
            local_json.LocalJsonBatch(tuple(subtitles)),
            source_lang="japanese",
            target_lang="english",
            tone="standard",
        )
    )

    def responder(prompt, items, call_number):
        if len(items) == 2:
            return '{"translations":[]}'
        return None

    calls = _install_recording_chat(monkeypatch, responder)
    local_json.translate_srt_local_json(
        source,
        destination,
        api_base="http://127.0.0.1:1234/v1",
        model="fake-model",
        max_batch_size=2,
        max_prompt_tokens=budget,
        max_retries=0,
    )

    assert [call["ids"] for call in calls] == [[1, 2], [1], [2]]
    assert all(_prompt_token_count(call["prompt"]) <= budget for call in calls)
    assert [call["expected_count"] for call in calls] == [2, 1, 1]


def test_translation_schema_has_exact_cardinality_without_mutating_base(monkeypatch):
    original = json.loads(json.dumps(local_json.LOCAL_TRANSLATION_SCHEMA))
    requests = []

    def fake_urlopen(request, timeout):
        requests.append(json.loads(request.data.decode("utf-8")))
        return _Response(_chat_response())

    monkeypatch.setattr(local_json.urllib.request, "urlopen", fake_urlopen)
    local_json._post_chat_completion(
        "http://127.0.0.1:1234/v1/chat/completions",
        model="llama-3.2",
        prompt="Translate.",
        temperature=0.1,
        top_p=0.9,
        timeout=10,
        expected_count=3,
    )
    local_json._post_chat_completion(
        "http://127.0.0.1:1234/v1/chat/completions",
        model="llama-3.2",
        prompt="Translate.",
        temperature=0.1,
        top_p=0.9,
        timeout=10,
    )

    exact = requests[0]["response_format"]["schema"]["properties"]["translations"]
    base = requests[1]["response_format"]["schema"]["properties"]["translations"]
    assert exact["minItems"] == exact["maxItems"] == 3
    assert "minItems" not in base and "maxItems" not in base
    assert local_json.LOCAL_TRANSLATION_SCHEMA == original
    first = local_json.translation_schema(2)
    second = local_json.translation_schema(2)
    first["properties"]["translations"]["minItems"] = 99
    assert second["properties"]["translations"]["minItems"] == 2
    assert local_json.LOCAL_TRANSLATION_SCHEMA == original


def test_qwen3_sends_both_thinking_suppression_controls(monkeypatch):
    requests = []

    def fake_urlopen(request, timeout):
        requests.append(json.loads(request.data.decode("utf-8")))
        return _Response(_chat_response())

    monkeypatch.setattr(local_json.urllib.request, "urlopen", fake_urlopen)
    for model in ("QwEn3-custom", "llama-3.2"):
        local_json._post_chat_completion(
            "http://127.0.0.1:1234/v1/chat/completions",
            model=model,
            prompt="Translate.",
            temperature=0.1,
            top_p=0.9,
            timeout=10,
            expected_count=1,
        )

    qwen, other = requests
    assert qwen["messages"][1]["content"].startswith("/no_think\n")
    assert qwen["chat_template_kwargs"] == {"enable_thinking": False}
    assert "chat_template_kwargs" not in other


@pytest.mark.parametrize(
    ("source", "translation", "source_lang", "target_lang", "expected"),
    [
        ("こんにちは", "<i> </i>", "japanese", "english", ["empty", "length_ratio_low"]),
        ("こんにちは", "Hello 世界", "japanese", "english", ["residual_japanese"]),
        ("abcdefghij", "a", "english", "french", ["length_ratio_low"]),
        ("ab", "abcdefghij", "english", "french", ["length_ratio_high"]),
        ("Hello there", "ha ha HA ha", "english", "english", ["repetition"]),
        ("<i>Hello   world</i>", "hello world", "english", "french", ["untranslated"]),
        ("こんにちは、元気？", "Hello, how are you?", "japanese", "english", []),
        ("hello", "こんにちは", "english", "japanese", []),
        ("abcde", "a", "english", "french", []),
        ("ab", "abcdefgh", "english", "french", []),
        ("", "anything", "english", "french", []),
    ],
)
def test_translation_flags_cover_all_heuristics_and_boundaries(source, translation, source_lang, target_lang, expected):
    assert (
        local_json.detect_translation_flags(
            source,
            translation,
            source_lang=source_lang,
            target_lang=target_lang,
        )
        == expected
    )


def test_halfwidth_katakana_raises_residual_japanese_flag():
    assert local_json.detect_translation_flags(
        "abcdefghij",
        "ｺﾝﾆﾁﾊ",
        source_lang="japanese",
        target_lang="english",
    ) == ["residual_japanese"]


def test_flagged_translations_are_retained_and_cached_cues_appear_in_later_report(monkeypatch, tmp_path: Path):
    source = tmp_path / "input.srt"
    destination = tmp_path / "output.english.srt"
    cache = tmp_path / "resume.cache.json"
    report_path = Path(str(destination) + ".flags.json")
    _write_source(source, ["こんにちは。", "これは長い台詞です"], ids=[7, 9])
    translations = {7: "あ", 9: "ha ha ha ha"}

    def responder(prompt, items, call_number):
        return json.dumps(
            {"translations": [{"id": item["id"], "text": translations[item["id"]]} for item in items]},
            ensure_ascii=False,
        )

    calls = _install_recording_chat(monkeypatch, responder)
    progress: list[str] = []
    kwargs = {
        "api_base": "http://127.0.0.1:1234/v1",
        "model": "fake-model",
        "source_lang": "japanese",
        "target_lang": "english",
        "max_batch_size": 2,
        "cache_path": cache,
        "progress_callback": progress.append,
    }
    assert local_json.translate_srt_local_json(source, destination, **kwargs) == destination
    assert [item.content for item in srt.parse(destination.read_text(encoding="utf-8"))] == ["あ", "ha ha ha ha"]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report == {
        "version": 1,
        "model": "fake-model",
        "source_lang": "japanese",
        "target_lang": "english",
        "flagged_cues": [
            {
                "id": 7,
                "source": "こんにちは。",
                "translation": "あ",
                "flags": ["residual_japanese", "length_ratio_low"],
            },
            {
                "id": 9,
                "source": "これは長い台詞です",
                "translation": "ha ha ha ha",
                "flags": ["repetition"],
            },
        ],
    }
    flag_messages = [message for message in progress if message.startswith("Flagged ")]
    assert len(flag_messages) == 1, "\n".join(flag_messages)
    assert "2" in flag_messages[0] and str(report_path) in flag_messages[0]

    calls.clear()
    progress.clear()
    destination.unlink()
    report_path.unlink()
    local_json.translate_srt_local_json(source, destination, **kwargs)
    assert calls == []
    cached_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert [cue["id"] for cue in cached_report["flagged_cues"]] == [7, 9]
    assert len([message for message in progress if message.startswith("Flagged ")]) == 1


def test_successful_zero_flag_run_removes_only_its_stale_report(monkeypatch, tmp_path: Path):
    source = tmp_path / "input.srt"
    destination = tmp_path / "output.srt"
    report_path = Path(str(destination) + ".flags.json")
    unrelated = destination.with_name("keep.txt")
    _write_source(source, ["こんにちは"])
    report_path.write_text("stale", encoding="utf-8")
    unrelated.write_text("keep", encoding="utf-8")
    _install_recording_chat(monkeypatch)

    local_json.translate_srt_local_json(
        source,
        destination,
        api_base="http://127.0.0.1:1234/v1",
        model="fake-model",
    )

    assert not report_path.exists()
    assert unrelated.read_text(encoding="utf-8") == "keep"


def test_failed_translation_does_not_remove_existing_flags_report(monkeypatch, tmp_path: Path):
    source = tmp_path / "input.srt"
    destination = tmp_path / "output.srt"
    report_path = Path(str(destination) + ".flags.json")
    _write_source(source, ["こんにちは"])
    report_path.write_text("previous report", encoding="utf-8")

    def fail(prompt, items, call_number):
        raise local_json.LocalJsonTranslationError("transport stopped")

    _install_recording_chat(monkeypatch, fail)
    with pytest.raises(local_json.LocalJsonTranslationError):
        local_json.translate_srt_local_json(
            source,
            destination,
            api_base="http://127.0.0.1:1234/v1",
            model="fake-model",
            max_retries=0,
        )
    assert report_path.read_text(encoding="utf-8") == "previous report"


def test_cache_resume_preserves_completed_work_and_original_context(monkeypatch, tmp_path: Path):
    source = tmp_path / "input.srt"
    destination = tmp_path / "output.srt"
    cache = tmp_path / "resume.cache.json"
    originals = _write_source(source, ["First source line.", "Second source line.", "Third source line."])

    def fail_second(prompt, items, call_number):
        if [item["id"] for item in items] == [2]:
            raise local_json.LocalJsonTranslationError("stop after first batch")
        return None

    _install_recording_chat(monkeypatch, fail_second)
    with pytest.raises(local_json.LocalJsonTranslationError):
        local_json.translate_srt_local_json(
            source,
            destination,
            api_base="http://127.0.0.1:1234/v1",
            model="fake-model",
            max_batch_size=1,
            max_retries=0,
            cache_path=cache,
        )
    partial = json.loads(cache.read_text(encoding="utf-8"))
    assert partial["version"] == 1
    assert len(partial["entries"]) == 1
    assert not destination.exists()

    calls = _install_recording_chat(monkeypatch)
    local_json.translate_srt_local_json(
        source,
        destination,
        api_base="http://127.0.0.1:1234/v1",
        model="fake-model",
        max_batch_size=1,
        cache_path=cache,
    )
    assert [call["ids"] for call in calls] == [[2], [3]]
    assert "Read-only surrounding context" in calls[0]["prompt"]
    assert '"id": 1' in calls[0]["prompt"]
    written = list(srt.parse(destination.read_text(encoding="utf-8")))
    assert [item.index for item in written] == [item.index for item in originals]
    assert [item.start for item in written] == [item.start for item in originals]
    assert [item.end for item in written] == [item.end for item in originals]
    assert len(json.loads(cache.read_text(encoding="utf-8"))["entries"]) == 3


def test_fully_cached_file_makes_zero_chat_calls_and_writes_complete_srt(monkeypatch, tmp_path: Path):
    source = tmp_path / "input.srt"
    destination = tmp_path / "output.srt"
    cache = tmp_path / "resume.cache.json"
    originals = _write_source(source, ["Same dialogue.", "Another line."], ids=[10, 20])
    kwargs = {
        "api_base": "http://127.0.0.1:1234/v1",
        "model": "fake-model",
        "max_batch_size": 2,
        "cache_path": cache,
    }
    calls = _install_recording_chat(monkeypatch)
    local_json.translate_srt_local_json(source, destination, **kwargs)
    assert len(calls) == 1
    destination.unlink()
    calls.clear()

    local_json.translate_srt_local_json(source, destination, **kwargs)

    assert calls == []
    written = list(srt.parse(destination.read_text(encoding="utf-8")))
    assert [item.index for item in written] == [10, 20]
    assert [item.start for item in written] == [item.start for item in originals]
    assert [item.end for item in written] == [item.end for item in originals]
    assert all(item.content for item in written)


def test_cache_key_is_canonical_sha1_and_excludes_cue_identity():
    subtitle = srt.Subtitle(index=7, start=timedelta(seconds=1), end=timedelta(seconds=2), content="こんにちは")
    moved = srt.Subtitle(index=70, start=timedelta(seconds=9), end=timedelta(seconds=12), content="こんにちは")
    kwargs = {
        "model": "fake-model",
        "source_lang": "japanese",
        "target_lang": "english",
        "tone": "standard",
        "instruction_text": "Use direct wording.",
        "extra_context": "A project title.",
    }
    canonical = json.dumps(
        {
            "source": "こんにちは",
            "model": "fake-model",
            "source_lang": "japanese",
            "target_lang": "english",
            "tone": "standard",
            "instruction_text": "Use direct wording.",
            "extra_context": "A project title.",
            "endpoint": "",
            "temperature": 0.35,
            "top_p": 0.9,
            "min_p": None,
            "top_k": None,
            "repeat_penalty": None,
            "dry_multiplier": None,
            "thinking": "auto",
            "surrounding": ((), ()),
            "prompt_version": 6,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    expected = hashlib.sha1(canonical.encode("utf-8")).hexdigest()
    assert local_json._translation_cache_key(subtitle, **kwargs) == expected
    assert local_json._translation_cache_key(moved, **kwargs) == expected


def test_cache_invalidates_on_tone_and_instruction_but_not_cue_id(monkeypatch, tmp_path: Path):
    source = tmp_path / "input.srt"
    destination = tmp_path / "output.srt"
    cache = tmp_path / "resume.cache.json"
    instruction = tmp_path / "instructions.txt"
    instruction.write_text("Rule A", encoding="utf-8")
    _write_source(source, ["Same dialogue."], ids=[7])
    calls = _install_recording_chat(monkeypatch)
    kwargs = {
        "api_base": "http://127.0.0.1:1234/v1",
        "model": "fake-model",
        "tone": "standard",
        "instruction_file": instruction,
        "cache_path": cache,
    }

    local_json.translate_srt_local_json(source, destination, **kwargs)
    first_translation = list(srt.parse(destination.read_text(encoding="utf-8")))[0].content
    _write_source(source, ["Same dialogue."], ids=[70])
    local_json.translate_srt_local_json(source, destination, **kwargs)
    assert len(calls) == 1
    reused = list(srt.parse(destination.read_text(encoding="utf-8")))[0]
    assert reused.index == 70 and reused.content == first_translation

    kwargs["tone"] = "contextual"
    local_json.translate_srt_local_json(source, destination, **kwargs)
    assert len(calls) == 2
    instruction.write_text("Rule B", encoding="utf-8")
    local_json.translate_srt_local_json(source, destination, **kwargs)
    assert len(calls) == 3
    assert len(json.loads(cache.read_text(encoding="utf-8"))["entries"]) == 3


@pytest.mark.parametrize(
    "payload",
    [
        "{not json",
        '{"version":2,"entries":{}}',
        '{"version":1,"entries":[]}',
        '{"version":1,"entries":{"bad":3}}',
        "[]",
    ],
)
def test_malformed_cache_is_ignored_with_warning_and_translation_proceeds(monkeypatch, tmp_path: Path, payload):
    source = tmp_path / "input.srt"
    destination = tmp_path / "output.srt"
    cache = tmp_path / "resume.cache.json"
    _write_source(source, ["こんにちは"])
    cache.write_text(payload, encoding="utf-8")
    calls = _install_recording_chat(monkeypatch)
    progress: list[str] = []

    local_json.translate_srt_local_json(
        source,
        destination,
        api_base="http://127.0.0.1:1234/v1",
        model="fake-model",
        cache_path=cache,
        progress_callback=progress.append,
    )

    assert len(calls) == 1
    assert destination.exists()
    warnings = [message for message in progress if "warning" in message.lower() and "cache" in message.lower()]
    assert len(warnings) == 1 and str(cache) in warnings[0]
    rewritten = json.loads(cache.read_text(encoding="utf-8"))
    assert rewritten["version"] == 1 and len(rewritten["entries"]) == 1


def test_cache_filtering_precedes_budget_fit_and_retains_read_only_context(monkeypatch, tmp_path: Path):
    source = tmp_path / "input.srt"
    destination = tmp_path / "output.srt"
    cache = tmp_path / "resume.cache.json"
    subtitles = _write_source(source, ["あ" * 40 + str(position) for position in range(6)])
    cache_kwargs = {
        "model": "fake-model",
        "source_lang": "japanese",
        "target_lang": "english",
        "tone": "standard",
        "instruction_text": None,
        "extra_context": None,
        "endpoint": "http://127.0.0.1:1234/v1/chat/completions",
    }
    entries = {
        local_json._translation_cache_key(
            subtitles[position],
            surrounding=(
                tuple(cue.content for cue in subtitles[max(position - 2, 0):position]),
                tuple(cue.content for cue in subtitles[position + 1:position + 3]),
            ),
            **cache_kwargs,
        ): "Cached line."
        for position in (0, 1, 4, 5)
    }
    cache.write_text(json.dumps({"version": 1, "entries": entries}, ensure_ascii=False), encoding="utf-8")
    filtered = local_json.LocalJsonBatch(tuple(subtitles[2:4]), context_after=tuple(subtitles[4:6]))
    budget = _prompt_token_count(
        local_json.build_batch_prompt(
            filtered,
            source_lang="japanese",
            target_lang="english",
            tone="standard",
        )
    )
    original = local_json._make_batches(subtitles, max_batch_size=4)[0]
    assert (
        _prompt_token_count(
            local_json.build_batch_prompt(
                original,
                source_lang="japanese",
                target_lang="english",
                tone="standard",
            )
        )
        > budget
    )
    calls = _install_recording_chat(monkeypatch)

    local_json.translate_srt_local_json(
        source,
        destination,
        api_base="http://127.0.0.1:1234/v1",
        model="fake-model",
        max_batch_size=4,
        max_prompt_tokens=budget,
        cache_path=cache,
    )

    assert [call["ids"] for call in calls] == [[3, 4]]
    assert "Read-only surrounding context" in calls[0]["prompt"]
    assert '"id": 5' in calls[0]["prompt"] and '"id": 6' in calls[0]["prompt"]
    assert _prompt_token_count(calls[0]["prompt"]) <= budget
    assert len(json.loads(cache.read_text(encoding="utf-8"))["entries"]) == 6


def test_transient_batch_failures_backoff_exponentially(monkeypatch, tmp_path: Path):
    source = tmp_path / "input.srt"
    destination = tmp_path / "output.srt"
    _write_source(source, ["こんにちは"])
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    attempts = 0

    def transient_then_success(prompt, items, call_number):
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise local_json.LocalJsonTransientError("temporary")
        return None

    calls = _install_recording_chat(monkeypatch, transient_then_success)
    local_json.translate_srt_local_json(
        source,
        destination,
        api_base="http://127.0.0.1:1234/v1",
        model="fake-model",
        max_retries=2,
        retry_backoff=0.5,
    )
    assert len(calls) == 3
    assert sleeps == [0.5, 1.0]


def test_single_cue_repair_transient_failures_also_backoff(monkeypatch, tmp_path: Path):
    source = tmp_path / "input.srt"
    destination = tmp_path / "output.srt"
    _write_source(source, ["こんにちは", "元気ですか"])
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    single_attempts = 0

    def invalid_batch_then_transient_repair(prompt, items, call_number):
        nonlocal single_attempts
        if len(items) == 2:
            return '{"translations":[]}'
        if items[0]["id"] == 1:
            single_attempts += 1
            if single_attempts <= 2:
                raise local_json.LocalJsonTransientError("temporary")
        return None

    _install_recording_chat(monkeypatch, invalid_batch_then_transient_repair)
    local_json.translate_srt_local_json(
        source,
        destination,
        api_base="http://127.0.0.1:1234/v1",
        model="fake-model",
        max_batch_size=2,
        max_retries=2,
        retry_backoff=0.5,
    )
    assert sleeps == [0.5, 1.0]


def test_validation_failure_retries_without_sleep(monkeypatch, tmp_path: Path):
    source = tmp_path / "input.srt"
    destination = tmp_path / "output.srt"
    _write_source(source, ["こんにちは"])
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)

    def invalid_once(prompt, items, call_number):
        if call_number == 1:
            return '{"translations":[]}'
        return None

    calls = _install_recording_chat(monkeypatch, invalid_once)
    local_json.translate_srt_local_json(
        source,
        destination,
        api_base="http://127.0.0.1:1234/v1",
        model="fake-model",
        max_retries=1,
    )
    assert len(calls) == 2
    assert sleeps == []


@pytest.mark.parametrize("backoff", [0.0, -3.0])
def test_zero_or_negative_backoff_never_sleeps(monkeypatch, tmp_path: Path, backoff):
    source = tmp_path / "input.srt"
    destination = tmp_path / "output.srt"
    _write_source(source, ["こんにちは"])
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    attempts = 0

    def transient_once(prompt, items, call_number):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise local_json.LocalJsonTransientError("temporary")
        return None

    _install_recording_chat(monkeypatch, transient_once)
    local_json.translate_srt_local_json(
        source,
        destination,
        api_base="http://127.0.0.1:1234/v1",
        model="fake-model",
        max_retries=1,
        retry_backoff=backoff,
    )
    assert sleeps == []


def test_backoff_does_not_sleep_after_final_attempt(monkeypatch, tmp_path: Path):
    source = tmp_path / "input.srt"
    destination = tmp_path / "output.srt"
    _write_source(source, ["こんにちは"])
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)

    def always_transient(prompt, items, call_number):
        raise local_json.LocalJsonTransientError("temporary")

    calls = _install_recording_chat(monkeypatch, always_transient)
    with pytest.raises(local_json.LocalJsonTranslationError):
        local_json.translate_srt_local_json(
            source,
            destination,
            api_base="http://127.0.0.1:1234/v1",
            model="fake-model",
            max_retries=0,
            retry_backoff=0.5,
        )
    assert len(calls) == 2  # one batch attempt, then one single-cue repair attempt
    assert sleeps == []


def test_backoff_is_capped_at_eight_seconds(monkeypatch, tmp_path: Path):
    source = tmp_path / "input.srt"
    destination = tmp_path / "output.srt"
    _write_source(source, ["こんにちは"])
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    attempts = 0

    def transient_four_times(prompt, items, call_number):
        nonlocal attempts
        attempts += 1
        if attempts <= 4:
            raise local_json.LocalJsonTransientError("temporary")
        return None

    _install_recording_chat(monkeypatch, transient_four_times)
    local_json.translate_srt_local_json(
        source,
        destination,
        api_base="http://127.0.0.1:1234/v1",
        model="fake-model",
        max_retries=4,
        retry_backoff=20.0,
    )
    assert sleeps == [8.0, 8.0, 8.0, 8.0]


@pytest.mark.parametrize(
    ("outcome", "transient"),
    [
        (urllib.error.HTTPError("http://fake", 503, "unavailable", {}, BytesIO(b"down")), True),
        (urllib.error.HTTPError("http://fake", 408, "timeout", {}, BytesIO(b"late")), True),
        (urllib.error.HTTPError("http://fake", 429, "limited", {}, BytesIO(b"wait")), True),
        (urllib.error.HTTPError("http://fake", 400, "bad", {}, BytesIO(b"invalid")), False),
        (urllib.error.URLError("offline"), True),
        (TimeoutError("late"), True),
        (OSError("offline"), True),
    ],
)
def test_transport_classifies_transient_failures(monkeypatch, outcome, transient):
    def fake_urlopen(request, timeout):
        raise outcome

    monkeypatch.setattr(local_json.urllib.request, "urlopen", fake_urlopen)
    expected = local_json.LocalJsonTransientError if transient else local_json.LocalJsonTranslationError
    with pytest.raises(expected) as caught:
        local_json._post_chat_completion(
            "http://127.0.0.1:1234/v1/chat/completions",
            model="fake-model",
            prompt="Translate.",
            temperature=0.1,
            top_p=0.9,
            timeout=10,
        )
    assert isinstance(caught.value, local_json.LocalJsonTranslationError)
    if not transient:
        assert not isinstance(caught.value, local_json.LocalJsonTransientError)


@pytest.mark.parametrize("read_error", [TimeoutError("body read timed out"), OSError("body read failed")])
def test_http_error_body_read_failure_is_transient(monkeypatch, read_error):
    class UnreadableHttpError(urllib.error.HTTPError):
        def read(self):
            raise read_error

    outcome = UnreadableHttpError("http://fake", 503, "unavailable", {}, BytesIO(b"down"))

    def fake_urlopen(request, timeout):
        raise outcome

    monkeypatch.setattr(local_json.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(local_json.LocalJsonTransientError) as caught:
        local_json._post_chat_completion(
            "http://127.0.0.1:1234/v1/chat/completions",
            model="fake-model",
            prompt="Translate.",
            temperature=0.1,
            top_p=0.9,
            timeout=10,
        )
    assert caught.value.__cause__ is read_error


def test_response_validation_failure_is_not_transient(monkeypatch):
    monkeypatch.setattr(local_json.urllib.request, "urlopen", lambda request, timeout: _Response("not json"))
    with pytest.raises(local_json.LocalJsonTranslationError) as caught:
        local_json._post_chat_completion(
            "http://127.0.0.1:1234/v1/chat/completions",
            model="fake-model",
            prompt="Translate.",
            temperature=0.1,
            top_p=0.9,
            timeout=10,
        )
    assert not isinstance(caught.value, local_json.LocalJsonTransientError)


@pytest.mark.parametrize(("n_ctx", "expected_budget"), [(None, 6144), (4096, 2048), (2048, 1024)])
def test_service_forwards_derived_budget_and_cache_path(monkeypatch, tmp_path: Path, capsys, n_ctx, expected_budget):
    from whisperjav.translate import service

    source = tmp_path / "input.srt"
    destination = tmp_path / f"output-{n_ctx}.srt"
    instruction = tmp_path / "instructions.txt"
    _write_source(source, ["こんにちは"])
    instruction.write_text("Use direct wording.", encoding="utf-8")
    monkeypatch.setattr(service, "load_settings", lambda: {})
    captured = {}

    def fake_provider(input_path, output_path, **kwargs):
        captured["input_path"] = input_path
        captured["output_path"] = output_path
        captured.update(kwargs)
        return output_path

    monkeypatch.setattr(local_json, "translate_srt_local_json", fake_provider)
    result = service.translate_with_config(
        str(source),
        provider="local-json",
        model="fake-model",
        output_path=str(destination),
        instruction_file=str(instruction),
        endpoint="http://127.0.0.1:1234/v1",
        ollama_num_ctx=n_ctx,
    )

    assert result == destination
    assert captured["input_path"] == source and captured["output_path"] == destination
    assert captured["api_base"] == "http://127.0.0.1:1234/v1"
    assert captured["max_prompt_tokens"] == expected_budget
    expected_cache = destination.with_name(destination.name + ".cache.json")
    assert captured["cache_path"] == expected_cache
    assert str(expected_cache) in capsys.readouterr().err


@pytest.mark.parametrize(
    "model,thinking,enabled,legacy_hint",
    [
        ("Qwen4-35B-A3B", "auto", False, False),
        ("Qwen3.5-4B", "auto", False, False),
        ("custom-alias", "off", False, False),
        ("custom-alias", "on", True, False),
        ("qwen3-8b", "server", None, False),
    ],
)
def test_thinking_mode_and_sampler_payload(monkeypatch, model, thinking, enabled, legacy_hint):
    requests = []

    def fake_urlopen(request, timeout):
        requests.append(json.loads(request.data))
        return _Response(_chat_response())

    monkeypatch.setattr(local_json.urllib.request, "urlopen", fake_urlopen)
    local_json._post_chat_completion(
        "http://127.0.0.1:1234/v1/chat/completions",
        model=model,
        prompt="Translate.",
        timeout=10,
        **local_json.resolve_local_json_options(
            thinking=thinking, min_p=0, top_k=0, repeat_penalty=1.05, dry_multiplier=0.1,
        ),
    )
    payload = requests[0]
    assert payload["messages"][1]["content"].startswith("/no_think\n") is legacy_hint
    if enabled is None:
        assert "chat_template_kwargs" not in payload
    else:
        assert payload["chat_template_kwargs"] == {"enable_thinking": enabled}
    assert payload["temperature"] == 0.35
    assert payload["min_p"] == 0
    assert payload["top_k"] == 0
    assert payload["repeat_penalty"] == 1.05
    assert payload["dry_multiplier"] == 0.1


def test_inline_reasoning_is_discarded_before_and_inside_json():
    response = (
        '<think>{"translations":[{"id":1,"text":"Draft"}]}</think>'
        '{"translations":[{"id":1,"text":"<think>Check wording</think>Final"}]}'
    )
    assert local_json.parse_batch_response(response, [1]) == {1: "Final"}
    with pytest.raises(local_json.LocalJsonTranslationError, match="ended during reasoning"):
        local_json.parse_batch_response(
            '<think>{"translations":[{"id":1,"text":"Draft"}]}', [1],
        )


@pytest.mark.parametrize("name", ["temperature", "top_p", "min_p", "top_k", "repeat_penalty",
                                  "dry_multiplier", "thinking"])
def test_sampler_rejects_invalid_setting(name):
    with pytest.raises(ValueError, match=name.replace("_", "-")):
        local_json.resolve_local_json_options({name: "invalid"})


@pytest.mark.parametrize(
    "option,value",
    [
        ("temperature", 0.25),
        ("top_p", 0.8),
        ("min_p", 0.05),
        ("top_k", 25),
        ("repeat_penalty", 1.08),
        ("dry_multiplier", 0.1),
        ("thinking", "off"),
    ],
)
def test_cache_invalidates_on_sampler_change(monkeypatch, tmp_path, option, value):
    source = tmp_path / "source.srt"
    output = tmp_path / "out.srt"
    _write_source(source, ["こんにちは"])
    calls = _install_recording_chat(monkeypatch)
    common = {
        "api_base": "http://127.0.0.1:1234/v1",
        "cache_path": tmp_path / "cache.json",
        "model": "custom-alias",
    }
    local_json.translate_srt_local_json(source, output, **common)
    local_json.translate_srt_local_json(source, output, **common, **{option: value})
    local_json.translate_srt_local_json(source, output, **common, **{option: value})
    assert len(calls) == 2
    assert calls[-1][option] == value


@pytest.mark.parametrize("entry_point", ["cli", "service"])
def test_local_json_configuration_precedence(monkeypatch, tmp_path, entry_point):
    import sys

    from whisperjav.translate import cli, service

    source = tmp_path / "in.srt"
    destination = tmp_path / "out.srt"
    glossary = tmp_path / "glossary.json"
    _write_source(source, ["こんにちは"])
    settings = {
        "model_params": {"temperature": 0.22, "min_p": 0.05, "top_k": 50, "thinking": "server"},
        "rolling_context": True,
    }
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(service, "load_settings", lambda: settings)
    captured = {}

    def fake_provider(input_path, output_path, **kwargs):
        captured.update(kwargs)
        return output_path

    monkeypatch.setattr(local_json, "translate_srt_local_json", fake_provider)
    endpoint = "http://127.0.0.1:1234/v1"
    if entry_point == "cli":
        monkeypatch.setattr(
            sys, "argv",
            [
                "whisperjav-translate", "-i", str(source), "-o", str(destination),
                "--provider", "local-json", "--endpoint", endpoint, "--model", "custom-alias",
                "--top-k", "0", "--repeat-penalty", "1.03", "--dry-multiplier", "0.1",
                "--thinking", "off", "--glossary-file", str(glossary), "--no-rolling-context",
            ],
        )
        cli.main()
    else:
        service.translate_with_config(
            str(source), provider="local-json", endpoint=endpoint, model="custom-alias",
            output_path=str(destination), top_k=0, repeat_penalty=1.03, dry_multiplier=0.1,
            thinking="off", glossary_file=str(glossary), rolling_context=False,
        )
    assert captured["temperature"] == 0.22
    assert captured["min_p"] == 0.05
    assert captured["top_k"] == 0
    assert captured["repeat_penalty"] == 1.03
    assert captured["dry_multiplier"] == 0.1
    assert captured["thinking"] == "off"
    assert captured["glossary_file"] == str(glossary)
    assert captured["rolling_context"] is False


def test_glossary_and_history_follow_batches_and_cache(monkeypatch, tmp_path):
    src = tmp_path / "source.srt"
    _write_source(src, ["佐藤先輩", "あ", "奥さん"])
    glossary = tmp_path / "terms.json"
    glossary.write_text('{"奥|中": "short", "奥さん": "wife", "義父": "father"}')
    calls = _install_recording_chat(monkeypatch)
    options = {
        "api_base": "http://localhost/v1", "model": "test", "tone": "contextual",
        "max_batch_size": 1, "glossary_file": glossary, "cache_path": tmp_path / "cache",
    }
    local_json.translate_srt_local_json(src, tmp_path / "out", **options)
    assert "sense_if_supported" not in calls[0]["prompt"]
    assert '"sense_if_supported": "wife"' in calls[2]["prompt"]
    assert '"sense_if_supported": "short"' not in calls[2]["prompt"]
    assert '"previous_source": "佐藤先輩"' in calls[2]["prompt"]
    local_json.translate_srt_local_json(src, tmp_path / "out", **options)
    assert len(calls) == 3
    glossary.write_text('{"奥さん": "ma’am"}')
    local_json.translate_srt_local_json(src, tmp_path / "out", **options)
    assert "ma’am" in calls[-1]["prompt"] and len(calls) == 6


def test_scene_boundary_and_project_override(monkeypatch, tmp_path):
    src = tmp_path / "source.srt"
    cues = _write_source(src, ["佐藤", "こんにちは"])
    cues[1].start += timedelta(seconds=13)
    cues[1].end += timedelta(seconds=13)
    src.write_text(srt.compose(cues))
    rules = tmp_path / "project.txt"
    rules.write_text("Custom {LANG} rules")
    calls = _install_recording_chat(monkeypatch)
    local_json.translate_srt_local_json(src, tmp_path / "out", api_base="http://localhost/v1",
                                       model="test", tone="contextual", instruction_file=rules)
    assert len(calls) == 2
    prompt = calls[1]["prompt"]
    assert "Custom English rules" in prompt and "Localize for spoken English" not in prompt
    assert "佐藤" not in prompt and "previous_translation" not in prompt


def test_optional_glossary_cannot_exceed_budget(monkeypatch, tmp_path):
    src = tmp_path / "source.srt"
    _write_source(src, ["駅"])
    glossary = tmp_path / "terms.json"
    glossary.write_text(json.dumps({"駅": "x" * 5000}))
    calls = _install_recording_chat(monkeypatch)
    local_json.translate_srt_local_json(src, tmp_path / "out", api_base="http://localhost/v1",
                                       model="test", glossary_file=glossary, max_prompt_tokens=1200)
    assert "sense_if_supported" not in calls[0]["prompt"]
    assert _prompt_token_count(calls[0]["prompt"]) <= 1200


@pytest.mark.parametrize(("source", "target", "expected"), [
    ("大丈夫です", "I'm ready.", "check_inferred_readiness"),
    ("どちらから？", "Where are you both from?", "check_inferred_pair"),
    ("やめて", "Go ahead.", "check_boundary"),
    ("中に出さないで", "Don't come inside.", None),
    ("二人とも", "Both of you.", None),
])
def test_review_inferences(source, target, expected):
    flags = local_json.detect_translation_flags(source, target, source_lang="ja", target_lang="en")
    assert [flag for flag in flags if flag.startswith("check_")] == ([expected] if expected else [])
