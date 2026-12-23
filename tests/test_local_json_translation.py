"""Tests for the direct local-LLM JSON SRT translation path."""

import json
from pathlib import Path
from types import SimpleNamespace

import srt

from whisperjav.translate import local_json
from whisperjav.translate.providers import PROVIDER_CONFIGS
from whisperjav.translate.settings import resolve_config


def test_local_json_provider_is_uncensored_and_hf_backed():
    config = PROVIDER_CONFIGS["local-json"]

    assert config["model"] == "qwen3.5-4b"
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

    def fake_chat(endpoint, *, model, prompt, temperature, top_p, timeout, api_key=None, expected_count=None, **options):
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


def _clean_via_parse(text: str) -> str:
    """Run one text through the public parse/clean path."""
    response = json.dumps({"translations": [{"id": 1, "text": text}]})
    return local_json.parse_batch_response(response, [1])[1]


def test_inline_translation_prefix_is_stripped():
    assert _clean_via_parse("Translation> Come here.") == "Come here."


def test_inline_summary_tags_and_content_are_removed():
    assert _clean_via_parse("Come here. <summary>She moans.</summary>") == "Come here."


def test_multiline_summary_block_does_not_leak():
    text = "<summary>\nscene description\n</summary>\nCome here."
    assert _clean_via_parse(text) == "Come here."


def test_legitimate_italics_are_kept():
    assert _clean_via_parse("<i>moans</i> Come here.") == "<i>moans</i> Come here."


def test_empty_after_cleaning_triggers_retryable_error():
    try:
        _clean_via_parse("<summary>only commentary</summary>")
    except local_json.LocalJsonTranslationError:
        pass
    else:
        raise AssertionError("commentary-only text must raise a retryable error")


def test_unpaired_opening_summary_commentary_only_raises():
    try:
        _clean_via_parse("<summary>She moans")
    except local_json.LocalJsonTranslationError:
        pass
    else:
        raise AssertionError("commentary after an unpaired opening tag must not survive")


def test_unpaired_opening_summary_consumes_to_end_of_line():
    assert _clean_via_parse("Come here. <summary>She moans") == "Come here."


def test_unpaired_opening_tag_keeps_subsequent_lines():
    text = "Come here.\n<summary>She moans\nDialogue line."
    assert _clean_via_parse(text) == "Come here.\nDialogue line."


def test_unpaired_opening_tag_with_attributes_and_case_is_consumed():
    assert _clean_via_parse('Come here. <Scene mood="tense">She moans') == "Come here."


def test_unpaired_closing_tag_removes_only_the_tag():
    assert _clean_via_parse("Hello </summary> world") == "Hello world"


def test_midline_prefix_after_removed_block_is_stripped():
    assert _clean_via_parse("Hello <summary>x</summary> Translation> world") == "Hello world"


def test_label_tokens_are_stripped_anywhere_but_not_inside_words():
    assert _clean_via_parse("Hello Translation> world Original> again Text> now") == "Hello world again now"
    assert _clean_via_parse("preTranslation> remains") == "preTranslation> remains"


def test_anywhere_label_stripping_preserves_newlines():
    assert _clean_via_parse("Hello Translation>\nWorld") == "Hello\nWorld"


def test_spaces_and_tabs_collapse_without_flattening_dialogue_lines():
    assert _clean_via_parse("  Hello\t\tworld  \n  Next   line\t") == "Hello world\nNext line"


def test_styling_tags_survive_unpaired_artifact_cleanup():
    assert _clean_via_parse("<i>Come here.</i> <summary>She moans") == "<i>Come here.</i>"


def test_noncontiguous_cue_ids_and_timestamps_are_preserved(monkeypatch, tmp_path: Path):
    source = tmp_path / "input.ja.srt"
    destination = tmp_path / "output.english.srt"
    source.write_text(
        "10\n00:00:01,250 --> 00:00:03,750\nこれは露骨な台詞です。\n\n"
        "20\n00:00:04,000 --> 00:00:05,500\n続きです。\n",
        encoding="utf-8",
    )

    def fake_chat(endpoint, *, model, prompt, temperature, top_p, timeout, api_key=None, expected_count=None, **options):
        return '{"translations":[{"id":10,"text":"This is explicit dialogue."},{"id":20,"text":"It continues."}]}'

    monkeypatch.setattr(local_json, "_post_chat_completion", fake_chat)

    local_json.translate_srt_local_json(
        source,
        destination,
        api_base="http://127.0.0.1:1234/v1",
        model="qwen3-8b-uncensored",
        max_batch_size=2,
    )

    translated = list(srt.parse(destination.read_text(encoding="utf-8")))
    original = list(srt.parse(source.read_text(encoding="utf-8")))
    assert [item.index for item in translated] == [10, 20]
    assert [item.start for item in translated] == [item.start for item in original]
    assert [item.end for item in translated] == [item.end for item in original]


def test_written_srt_contains_no_parser_markers(monkeypatch, tmp_path: Path):
    source = tmp_path / "input.ja.srt"
    destination = tmp_path / "output.english.srt"
    source.write_text(
        "1\n00:00:01,000 --> 00:00:02,000\n来て。\n\n"
        "2\n00:00:03,000 --> 00:00:04,000\n動かないで。\n",
        encoding="utf-8",
    )

    def fake_chat(endpoint, *, model, prompt, temperature, top_p, timeout, api_key=None, expected_count=None, **options):
        return json.dumps(
            {
                "translations": [
                    {"id": 1, "text": "Translation> Come here. <summary>She moans.</summary>"},
                    {"id": 2, "text": "<scene>bedroom intro</scene> Stay still."},
                ]
            }
        )

    monkeypatch.setattr(local_json, "_post_chat_completion", fake_chat)

    local_json.translate_srt_local_json(
        source,
        destination,
        api_base="http://127.0.0.1:1234/v1",
        model="qwen3-8b-uncensored",
        max_batch_size=2,
    )

    written = destination.read_text(encoding="utf-8")
    assert "Translation>" not in written
    assert "<summary" not in written
    assert "<scene" not in written
    translated = list(srt.parse(written))
    assert [item.content for item in translated] == ["Come here.", "Stay still."]
