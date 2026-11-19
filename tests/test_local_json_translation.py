"""Tests for the direct local-LLM JSON SRT translation path."""

from pathlib import Path
from types import SimpleNamespace

import srt

from whisperjav.translate import local_json
from whisperjav.translate.providers import PROVIDER_CONFIGS
from whisperjav.translate.settings import resolve_config


def test_local_json_provider_is_uncensored_and_hf_backed():
    config = PROVIDER_CONFIGS["local-json"]

    assert config["model"] == "qwen3-8b-uncensored"
    assert config["env_var"] is None
    assert config["pysubtrans_name"] is None


def test_main_cli_accepts_local_json_provider():
    main_source = (Path(__file__).resolve().parents[1] / "whisperjav" / "main.py").read_text(
        encoding="utf-8"
    )
    assert '"local-json"' in main_source


def test_prompt_uses_actual_languages_and_custom_instructions():
    subtitle = srt.Subtitle(index=4, start=0, end=1, content="안녕하세요")
    prompt = local_json.build_batch_prompt(
        local_json.LocalJsonBatch((subtitle,)),
        source_lang="korean",
        target_lang="chinese",
        tone="contextual",
        instruction_text="Use the glossary spelling: Han-na.",
    )

    assert "korean-to-chinese" in prompt
    assert "Chinese translation" in prompt
    assert "Han-na" in prompt


def test_translation_settings_preserve_source_language():
    resolved = resolve_config(
        SimpleNamespace(
            source="korean",
            target="english",
            provider="local-json",
            model=None,
            tone="standard",
            scene_threshold=None,
            max_batch_size=None,
            temperature=None,
            top_p=None,
            movie_title=None,
            movie_plot=None,
            actress=None,
            ollama_url=None,
        ),
        {},
    )
    assert resolved["source"] == "korean"


def test_parse_batch_response_accepts_fenced_json_and_cleans_markers():
    response = """```json
{"translations":[{"id":7,"text":"Translation>\\n<i>Do not censor this.</i>"}]}
```"""

    result = local_json.parse_batch_response(response, [7])

    assert result == {7: "<i>Do not censor this.</i>"}


def test_parse_batch_response_rejects_missing_or_extra_ids():
    response = '{"translations":[{"id":7,"text":"Okay"}]}'

    try:
        local_json.parse_batch_response(response, [7, 8])
    except local_json.LocalJsonTranslationError as exc:
        assert "missing" in str(exc)
    else:
        raise AssertionError("missing cue IDs must fail validation")


def test_translate_srt_local_json_preserves_original_timing(monkeypatch, tmp_path: Path):
    source = tmp_path / "input.ja.srt"
    destination = tmp_path / "output.english.srt"
    source.write_text(
        "1\n00:00:01,250 --> 00:00:03,750\nこれは露骨な台詞です。\n\n"
        "2\n00:00:04,000 --> 00:00:05,500\n続きです。\n",
        encoding="utf-8",
    )

    instruction = tmp_path / "instructions.txt"
    instruction.write_text("Use direct adult vocabulary.", encoding="utf-8")

    def fake_chat(endpoint, *, model, prompt, temperature, top_p, timeout, api_key=None):
        assert endpoint.endswith("/v1/chat/completions")
        assert "explicit sexual language" in prompt
        assert "Use direct adult vocabulary." in prompt
        assert temperature == 0.1
        return '{"translations":[{"id":1,"text":"This is explicit dialogue."},{"id":2,"text":"It continues."}]}'

    monkeypatch.setattr(local_json, "_post_chat_completion", fake_chat)

    result = local_json.translate_srt_local_json(
        source,
        destination,
        api_base="http://127.0.0.1:1234/v1",
        model="qwen3-8b-uncensored",
        max_batch_size=2,
        temperature=0.1,
        instruction_file=instruction,
    )

    assert result == destination
    translated = list(srt.parse(destination.read_text(encoding="utf-8")))
    original = list(srt.parse(source.read_text(encoding="utf-8")))
    assert [item.start for item in translated] == [item.start for item in original]
    assert [item.end for item in translated] == [item.end for item in original]
    assert [item.content for item in translated] == [
        "This is explicit dialogue.",
        "It continues.",
    ]
