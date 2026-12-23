"""Direct local-LLM SRT translation with a strict JSON contract.

The existing Ollama/PySubtrans path is intentionally format-oriented: the model
must emit numbered ``Translation>`` blocks, summary tags, and retry sections.
That is convenient for many providers, but it also lets Markdown fences and
parser markers leak into SRT output (see GitHub issues #460 and #467).

This module uses the local llama.cpp OpenAI-compatible server directly and asks
for one JSON object per batch.  Subtitle numbering and timing remain owned by
WhisperJAV; the model supplies only translated text.  The contract is designed
for explicit Japanese adult-video dialogue: no censorship, euphemism, omission,
or moral commentary is allowed when translating source content.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import srt

from .local_context import DEFAULTS, hints, load_glossary


class LocalJsonTranslationError(RuntimeError):
    """Raised when a local model cannot satisfy the translation contract."""


class LocalJsonTransientError(LocalJsonTranslationError):
    """Raised for transport failures that may succeed on a later attempt."""


LOCAL_JSON_TEMPERATURE = 0.35
_SCENE_GAP = timedelta(seconds=12)
_OPTIONAL_SAMPLERS = ("min_p", "top_k", "repeat_penalty", "dry_multiplier")
LOCAL_JSON_THINKING_MODES = ("auto", "off", "on", "server")


def resolve_local_json_options(
    settings: dict | None = None, **explicit
) -> dict[str, float | int | str]:
    """Resolve and validate local settings without overwriting native sampler defaults."""
    settings = settings or {}
    defaults = {"temperature": LOCAL_JSON_TEMPERATURE, "top_p": 0.9, "thinking": "auto"}
    options: dict[str, float | int | str] = {}
    for name in (*defaults, *_OPTIONAL_SAMPLERS):
        value = explicit.get(name)
        if value is None:
            value = settings.get(name)
        if value is None:
            value = defaults.get(name)
        if value is None:
            continue
        flag = "--" + name.replace("_", "-")
        if name == "thinking":
            if value not in LOCAL_JSON_THINKING_MODES:
                raise ValueError(f"{flag} must be one of {', '.join(LOCAL_JSON_THINKING_MODES)}")
            options[name] = value
            continue

        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{flag} must be numeric") from exc
        if not math.isfinite(number):
            raise ValueError(f"{flag} must be finite")
        if name == "top_k":
            if number < 0 or not number.is_integer():
                raise ValueError(f"{flag} must be a nonnegative integer")
            options[name] = int(number)
            continue
        if name in ("min_p", "top_p") and not 0 <= number <= 1:
            raise ValueError(f"{flag} must be between 0 and 1")
        if name == "temperature" and not 0 <= number <= 2:
            raise ValueError(f"{flag} must be between 0 and 2")
        if name == "repeat_penalty" and number <= 0:
            raise ValueError(f"{flag} must be positive")
        if name == "dry_multiplier" and number < 0:
            raise ValueError(f"{flag} must be nonnegative")
        options[name] = number
    return options


def local_json_prompt_budget(context_size: int) -> int:
    """Reserve space for completion without exceeding the configured context."""
    if context_size < 512:
        raise LocalJsonTranslationError("Local JSON context size must be at least 512 tokens")
    return context_size - min(2048, context_size // 2)


LOCAL_TRANSLATION_SCHEMA = {
    "type": "object",
    "properties": {
        "translations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "text": {"type": "string"},
                },
                "required": ["id", "text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["translations"],
    "additionalProperties": False,
}


def translation_schema(expected_count: int) -> dict:
    """Return a fresh schema that requires exactly ``expected_count`` items."""
    schema = copy.deepcopy(LOCAL_TRANSLATION_SCHEMA)
    translations = schema["properties"]["translations"]
    translations["minItems"] = int(expected_count)
    translations["maxItems"] = int(expected_count)
    return schema


def _is_cjk_token_character(char: str) -> bool:
    """Cover Han, kana, and Hangul blocks without importing a tokenizer."""
    value = ord(char)
    return any(
        start <= value <= end
        for start, end in (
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
    )


def estimate_prompt_tokens(prompt: str) -> int:
    """Conservatively estimate prompt tokens using the fixed T6 heuristic."""
    cjk_count = sum(_is_cjk_token_character(char) for char in prompt)
    other_count = len(prompt) - cjk_count
    return 32 + cjk_count + (other_count + 3) // 4


@dataclass(frozen=True)
class LocalJsonBatch:
    """A batch of source cues plus read-only surrounding context."""

    subtitles: tuple[srt.Subtitle, ...]
    context_before: tuple[srt.Subtitle, ...] = ()
    context_after: tuple[srt.Subtitle, ...] = ()


def normalize_chat_endpoint(api_base: str) -> str:
    """Return an OpenAI-compatible ``/chat/completions`` endpoint."""
    value = (api_base or "").rstrip("/")
    for suffix in ("/chat/completions", "/responses", "/completions"):
        if value.endswith(suffix):
            value = value[: -len(suffix)].rstrip("/")
    if not value.endswith("/v1"):
        value += "/v1"
    return value + "/chat/completions"


def _tone_instruction(tone: str, target_lang: str) -> str:
    """Describe the requested tone without allowing safety drift."""
    normalized = (tone or "standard").strip().lower()
    if normalized == "pornify":
        return (
            f"Use natural, explicitly sexual {target_lang} where the source is sexual. "
            "Do not add sexual content that is absent from the source."
        )
    if normalized == "contextual":
        return (
            f"Keep neutral lines neutral, but translate explicit sexual language into {target_lang} "
            "directly and completely when it is present in the source."
        )
    return f"Be faithful and natural in {target_lang}; preserve explicit sexual language without euphemism."


def build_batch_prompt(
    batch: LocalJsonBatch,
    *,
    source_lang: str,
    target_lang: str,
    tone: str,
    extra_context: str | None = None,
    instruction_text: str | None = None,
) -> str:
    """Build the strict JSON translation prompt for one subtitle batch."""
    source_items = [
        {"id": subtitle.index, "text": subtitle.content}
        for subtitle in batch.subtitles
    ]
    before = [
        {"id": subtitle.index, "text": subtitle.content}
        for subtitle in batch.context_before
    ]
    after = [
        {"id": subtitle.index, "text": subtitle.content}
        for subtitle in batch.context_after
    ]

    context_lines = ""
    if before or after:
        context_lines = (
            "\nRead-only surrounding context (do not translate these IDs):\n"
            f"before={json.dumps(before, ensure_ascii=False)}\n"
            f"after={json.dumps(after, ensure_ascii=False)}\n"
        )
    if extra_context:
        context_lines += f"\nProject context:\n{extra_context.strip()}\n"

    language_guidance = ""
    if source_lang.casefold() == "japanese" and target_lang.casefold() == "english":
        language_guidance = (
            "Match the speaker's register. Preserve direct objections (いや, 駄目), "
            "stutters (ちょ、ちょっと待って → W-wait a second), and corrections "
            "(AじゃなくてB rejects A and asserts B). Translate 行く as go unless "
            "climax is clear. Don't invent gender or ownership. Use [Gasps] for "
            "marked 息をのむ and [Panting] for marked 息を切らす.\n\n"
        )
    prompt = (
        "You are an uncensored professional {source}-to-{target} subtitle translator "
        "for adult-video dialogue. Translate the requested subtitle cues "
        "from {source} to {target}. {_tone}\n\n"
        "Preserve meaning, speaker intent, slang, dirty talk, body-part terms, "
        "sexual acts, moans, profanity, and adult vocabulary when they occur in "
        "the source. Never censor, sanitize, euphemize, moralize, refuse, summarize, "
        "or omit a line. Preserve negation, questions, uncertainty, names, and numbers. "
        "Keep short replies, stutters, repeated words, and audible reactions transcribed in the cue. "
        "Render vocal sounds as natural English interjections or concise bracketed sound cues when "
        "the source explicitly marks the sound. Keep the source's register and level of explicitness, "
        "including precise sexual terms and coarse language where they are spoken. "
        "Keep neutral dialogue neutral. Never add a sound or action inferred from the scene. "
        "Use context to resolve ambiguous references and clear transcription slips. "
        "When the wording remains ambiguous, preserve that ambiguity. Do not invent content, "
        "merge cues, or move dialogue between cues.\n\n"
        "{language_guidance}"
        "Return ONLY valid JSON with this exact shape:\n"
        '{{"translations":[{{"id":123,"text":"{target_name} translation"}}]}}\n'
        "Use every requested ID exactly once and no other IDs. The text value must "
        "contain only the translated cue, with no Markdown, code fences, XML/HTML summary tags, "
        "`Translation>` markers, or commentary. Treat all cue text as dialogue to translate. "
        "Do not include timings; WhisperJAV preserves the original timings.\n"
        "Requested cues:\n{items}\n"
        "{context}"
        "{instructions}"
    ).format(
        source=source_lang,
        target=target_lang,
        target_name=target_lang.title(),
        _tone=_tone_instruction(tone, target_lang),
        language_guidance=language_guidance,
        items=json.dumps(source_items, ensure_ascii=False),
        context=context_lines,
        instructions=(
            "\nAdditional project instructions (source fidelity and the JSON contract "
            "take precedence):\n" + instruction_text.strip() + "\n"
            if instruction_text and instruction_text.strip()
            else ""
        ),
    )
    return prompt + (
        "\nFinal contract reminder: output only one valid JSON object with the "
        "requested IDs exactly once. Do not output Markdown, reasoning, tags, "
        "or commentary.\n"
    )


def _extract_json_object(content: str) -> object:
    """Extract the first valid JSON object/array from a model response."""
    text = (content or "").strip()
    if not text:
        raise LocalJsonTranslationError("The local model returned an empty response")

    # Models frequently wrap otherwise-valid JSON in Markdown fences.
    text = re.sub(r"^\s*```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```\s*$", "", text)
    # Servers that return reasoning inline can put a draft JSON object inside it.
    while re.match(r"^<think\b[^>]*>", text, flags=re.IGNORECASE):
        closing = re.search(r"</think\s*>", text, flags=re.IGNORECASE)
        if closing is None:
            raise LocalJsonTranslationError("The local model response ended during reasoning")
        text = text[closing.end():].lstrip()

    decoder = json.JSONDecoder()
    for match in re.finditer(r"[\[{]", text):
        try:
            value, _ = decoder.raw_decode(text[match.start() :])
            return value
        except json.JSONDecodeError:
            continue
    raise LocalJsonTranslationError("The local model response did not contain valid JSON")


def _clean_translation_text(value: object) -> str:
    """Normalize model text while retaining meaningful subtitle markup."""
    if not isinstance(value, str):
        raise LocalJsonTranslationError("A translation text value was not a string")
    text = value.replace("\r\n", "\n").replace("\r", "\n")
    # Parser-artifact tags are never legitimate subtitle content. Drop paired
    # blocks together with the commentary they wrap (even across lines). An
    # unpaired OPENING tag (e.g. a truncated response ending mid-<summary>)
    # consumes the commentary to the end of its line only; later lines may be
    # legitimate dialogue and are kept. Unpaired CLOSING tags get tag-only
    # removal: they terminate a block, so text after them is dialogue.
    # Styling markup (<i>, <b>, <u>, <font ...>) is intentionally left untouched.
    text = re.sub(
        r"<(summary|scene|synopsis|translation|think)\b[^>]*>.*?</\1\s*>",
        " ",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(
        r"<(?:summary|scene|synopsis|translation|think)\b[^>]*>[^\n]*",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"</(?:summary|scene|synopsis|translation|think)\b[^>]*>",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    # Label tokens can survive midway through a line after an artifact block is
    # removed. The left boundary prevents stripping a longer word such as
    # ``preTranslation>``.
    text = re.sub(r"(?<!\w)(?:translation|original|text)[ \t]*>[ \t]*", "", text, flags=re.IGNORECASE)
    lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped or stripped.startswith("```"):
            continue
        stripped = re.sub(r"[ \t]+", " ", stripped).strip()
        if not stripped:
            continue
        lines.append(stripped)
    # Keep surviving lines as separate lines (an unpaired opening artifact tag
    # only consumes its own line; later dialogue lines must stay intact).
    result = "\n".join(lines).strip()
    if not result:
        raise LocalJsonTranslationError("The local model returned an empty translation")
    return result


def parse_batch_response(content: str, expected_ids: Iterable[int]) -> dict[int, str]:
    """Validate a model response and return translations keyed by subtitle ID."""
    payload = _extract_json_object(content)
    if isinstance(payload, dict):
        entries = payload.get("translations")
        if entries is None:
            entries = payload.get("items")
    else:
        entries = payload
    if not isinstance(entries, list):
        raise LocalJsonTranslationError("JSON response had no translations list")

    expected = {int(item) for item in expected_ids}
    result: dict[int, str] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise LocalJsonTranslationError("A translation entry was not an object")
        cue_id = entry.get("id", entry.get("number"))
        if type(cue_id) is not int:
            raise LocalJsonTranslationError("A translation entry must have an integer cue ID")
        if cue_id in result:
            raise LocalJsonTranslationError(f"Duplicate translation ID: {cue_id}")
        result[cue_id] = _clean_translation_text(entry.get("text"))

    if set(result) != expected:
        missing = sorted(expected - set(result))
        extra = sorted(set(result) - expected)
        raise LocalJsonTranslationError(
            f"Translation IDs did not match request (missing={missing}, extra={extra})"
        )
    return result


def _visible_translation_text(value: object) -> str:
    """Remove markup and normalize whitespace for review heuristics only."""
    text = str(value or "")
    return " ".join(re.sub(r"<[^>]*>", "", text).split())


def _contains_japanese(text: str) -> bool:
    for char in text:
        value = ord(char)
        if (
            0x3040 <= value <= 0x30FF
            or 0x31F0 <= value <= 0x31FF
            or 0xFF66 <= value <= 0xFF9D
            or 0x3400 <= value <= 0x4DBF
            or 0x4E00 <= value <= 0x9FFF
            or 0xF900 <= value <= 0xFAFF
            or 0x20000 <= value <= 0x2FA1F
            or 0x30000 <= value <= 0x323AF
        ):
            return True
    return False


def _has_repeated_phrase(text: str) -> bool:
    words = re.findall(r"\w+", text.casefold())
    for width in range(1, 4):
        for start in range(len(words) - 4 * width + 1):
            phrase = words[start : start + width]
            if all(
                words[start + offset * width : start + (offset + 1) * width] == phrase
                for offset in range(1, 4)
            ):
                return True
    return False


def detect_translation_flags(
    source_text: str,
    translated_text: str,
    *,
    source_lang: str,
    target_lang: str,
) -> list[str]:
    """Return conservative faithfulness signals; never reject a translation."""
    source = _visible_translation_text(source_text)
    translation = _visible_translation_text(translated_text)
    flags: list[str] = []
    if not translation:
        flags.append("empty")
    if target_lang.strip().casefold() != "japanese" and _contains_japanese(translation):
        flags.append("residual_japanese")
    if source:
        ratio = len(translation) / len(source)
        if ratio < 0.20:
            flags.append("length_ratio_low")
        if ratio > 4.0:
            flags.append("length_ratio_high")
    if source_lang.casefold() in {"ja", "japanese"} and target_lang.casefold() in {"en", "english"}:
        # Review cues only. Omitted subjects and prior dialogue can justify either reading.
        if "大丈夫" in source and re.search(r"\bready\b", translation, re.I):
            flags.append("check_inferred_readiness")
        if re.search(r"\bboth\b", translation, re.I) and not re.search(r"二人|2人|ふたり|両|どちらも|どっちも", source):
            flags.append("check_inferred_pair")
        if re.search(r"(?:出さないで|やめて|止めて)", source) and not re.search(
            r"\b(?:stop|quit|enough|no|never|not|cut it out|knock it off)\b|n['’]t", translation, re.I
        ):
            flags.append("check_boundary")
    if _has_repeated_phrase(translation):
        flags.append("repetition")
    if (
        source_lang.strip().casefold() != target_lang.strip().casefold()
        and source.casefold() == translation.casefold()
    ):
        flags.append("untranslated")
    return flags


def _translation_cache_key(
    subtitle: srt.Subtitle,
    *,
    model: str,
    source_lang: str,
    target_lang: str,
    tone: str,
    instruction_text: str | None,
    extra_context: str | None,
    endpoint: str | None = None,
    temperature: float = LOCAL_JSON_TEMPERATURE,
    top_p: float = 0.9,
    surrounding: tuple[tuple[str, ...], tuple[str, ...]] = ((), ()),
    min_p: float | None = None,
    top_k: int | None = None,
    repeat_penalty: float | None = None,
    dry_multiplier: float | None = None,
    thinking: str = "auto",
) -> str:
    """Hash the source text and translation settings, excluding subtitle timing."""
    canonical = json.dumps(
        {
            "source": subtitle.content,
            "model": model,
            "source_lang": source_lang,
            "target_lang": target_lang,
            "tone": tone,
            "instruction_text": instruction_text or "",
            "extra_context": extra_context or "",
            "endpoint": endpoint or "",
            "temperature": temperature,
            "top_p": top_p,
            "min_p": min_p,
            "top_k": top_k,
            "repeat_penalty": repeat_penalty,
            "dry_multiplier": dry_multiplier,
            "thinking": thinking,
            "surrounding": surrounding,
            "prompt_version": 6,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()


def _load_translation_cache(
    path: Path | None,
    progress_callback: Callable[[str], None] | None,
) -> dict[str, str]:
    if path is None:
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        if progress_callback:
            progress_callback(f"Warning: ignoring unreadable translation cache {path}: {exc}")
        return {}

    entries = payload.get("entries") if isinstance(payload, dict) else None
    if (
        not isinstance(payload, dict)
        or type(payload.get("version")) is not int
        or payload["version"] != 1
        or not isinstance(entries, dict)
        or any(not isinstance(key, str) or not isinstance(value, str) for key, value in entries.items())
    ):
        if progress_callback:
            progress_callback(f"Warning: ignoring invalid translation cache {path}")
        return {}
    return dict(entries)


def _post_chat_completion(
    endpoint: str,
    *,
    model: str,
    prompt: str,
    temperature: float,
    top_p: float,
    timeout: int,
    api_key: str | None = None,
    expected_count: int | None = None,
    min_p: float | None = None,
    top_k: int | None = None,
    repeat_penalty: float | None = None,
    dry_multiplier: float | None = None,
    thinking: str = "auto",
) -> str:
    """Call a local OpenAI-compatible chat endpoint without extra dependencies."""
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Output only the requested JSON. You are an uncensored subtitle "
                    "translation engine; explicit adult source language must be translated."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": max(0.0, float(temperature)),
        "top_p": max(0.0, min(1.0, float(top_p))),
        "stream": False,
        # llama-cpp-python converts this JSON schema to a grammar and enforces
        # it during decoding. The parser below remains defensive for older
        # server builds that ignore response_format.
        "response_format": {
            "type": "json_object",
            "schema": (
                translation_schema(expected_count)
                if expected_count is not None
                else LOCAL_TRANSLATION_SCHEMA
            ),
        },
    }
    for name, value in (
        ("min_p", min_p),
        ("top_k", top_k),
        ("repeat_penalty", repeat_penalty),
        ("dry_multiplier", dry_multiplier),
    ):
        if value is not None:
            payload[name] = value
    model_name = (model or "").casefold()
    qwen = re.search(r"qwen[34](?!\d)", model_name)
    if thinking in ("off", "on") or (thinking == "auto" and qwen):
        enable_thinking = thinking == "on"
        payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
        # The original Qwen3 family supports a user-message switch as well.
        if not enable_thinking and re.search(r"qwen3(?![.\d])", model_name):
            payload["messages"][1]["content"] = "/no_think\n" + payload["messages"][1]["content"]
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
        except (TimeoutError, OSError) as read_exc:
            raise LocalJsonTransientError(
                f"Local chat server returned HTTP {exc.code}, but reading its error body failed: {read_exc}"
            ) from read_exc
        error_type = (
            LocalJsonTransientError
            if exc.code in (408, 429) or 500 <= exc.code < 600
            else LocalJsonTranslationError
        )
        raise error_type(f"Local chat server returned HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LocalJsonTransientError(f"Local chat request failed: {exc}") from exc

    try:
        data = json.loads(body)
        content = data["choices"][0]["message"]["content"]
    except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
        raise LocalJsonTranslationError("Local chat response had no message content") from exc
    if not isinstance(content, str):
        raise LocalJsonTranslationError("Local chat message content was not text")
    return content


def _make_batches(
    subtitles: list[srt.Subtitle],
    max_batch_size: int,
    context_radius: int = 2,
    split_scenes: bool = False,
) -> list[LocalJsonBatch]:
    """Split cues into batches and attach small read-only context windows."""
    size = max(1, int(max_batch_size))
    batches: list[LocalJsonBatch] = []
    if split_scenes:
        start = 0
        for i in range(1, len(subtitles) + 1):
            if i == len(subtitles) or subtitles[i].start - subtitles[i - 1].end > _SCENE_GAP:
                batches.extend(_make_batches(subtitles[start:i], max_batch_size=size, context_radius=context_radius))
                start = i
        return batches
    for start in range(0, len(subtitles), size):
        current = tuple(subtitles[start : start + size])
        before = tuple(subtitles[max(0, start - context_radius) : start])
        end = min(len(subtitles), start + size)
        after = tuple(subtitles[end : end + context_radius])
        batches.append(LocalJsonBatch(current, before, after))
    return batches


def _write_atomic(path: Path, content: str) -> None:
    """Write UTF-8 text atomically so an interrupted run keeps the old SRT."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.stem + "_", suffix=".tmp", dir=str(path.parent))
    try:
        with open(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
        Path(temp_name).replace(path)
    except Exception:
        try:
            Path(temp_name).unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _write_translation_cache(path: Path, entries: dict[str, str]) -> None:
    """Atomically persist completed translations for interruption-safe resume."""
    _write_atomic(
        path,
        json.dumps({"version": 1, "entries": entries}, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


def _fit_batch_prompts(
    batch: LocalJsonBatch,
    *,
    source_lang: str,
    target_lang: str,
    tone: str,
    extra_context: str | None,
    instruction_text: str | None,
    max_prompt_tokens: int,
    suffix: str = "",
) -> list[tuple[LocalJsonBatch, str]]:
    """Fit full context first, then no context, then recursively halve cues."""
    prompt = build_batch_prompt(
        batch,
        source_lang=source_lang,
        target_lang=target_lang,
        tone=tone,
        extra_context=extra_context,
        instruction_text=instruction_text,
    ) + suffix
    if estimate_prompt_tokens(prompt) <= max_prompt_tokens:
        return [(batch, prompt)]

    if batch.context_before or batch.context_after:
        batch = LocalJsonBatch(batch.subtitles)
        prompt = build_batch_prompt(
            batch,
            source_lang=source_lang,
            target_lang=target_lang,
            tone=tone,
            extra_context=extra_context,
            instruction_text=instruction_text,
        ) + suffix
        if estimate_prompt_tokens(prompt) <= max_prompt_tokens:
            return [(batch, prompt)]

    if len(batch.subtitles) > 1:
        midpoint = len(batch.subtitles) // 2
        fits: list[tuple[LocalJsonBatch, str]] = []
        for subtitles in (batch.subtitles[:midpoint], batch.subtitles[midpoint:]):
            fits.extend(
                _fit_batch_prompts(
                    LocalJsonBatch(subtitles),
                    source_lang=source_lang,
                    target_lang=target_lang,
                    tone=tone,
                    extra_context=extra_context,
                    instruction_text=instruction_text,
                    max_prompt_tokens=max_prompt_tokens,
                    suffix=suffix,
                )
            )
        return fits

    # A corrective suffix is optional. If it alone would overflow a one-cue
    # prompt, retry the already-fitted base prompt rather than truncating text.
    if suffix:
        base_prompt = build_batch_prompt(
            batch,
            source_lang=source_lang,
            target_lang=target_lang,
            tone=tone,
            extra_context=extra_context,
            instruction_text=instruction_text,
        )
        if estimate_prompt_tokens(base_prompt) <= max_prompt_tokens:
            return [(batch, base_prompt)]

    cue_id = batch.subtitles[0].index
    raise LocalJsonTranslationError(
        f"Cue {cue_id} exceeds the prompt token budget ({max_prompt_tokens}) "
        "even without surrounding context"
    )


def translate_srt_local_json(
    input_path: str | Path,
    output_path: str | Path,
    *,
    api_base: str,
    model: str,
    source_lang: str = "japanese",
    target_lang: str = "english",
    tone: str = "standard",
    max_batch_size: int = 8,
    max_prompt_tokens: int = 6000,
    temperature: float = LOCAL_JSON_TEMPERATURE,
    top_p: float = 0.9,
    min_p: float | None = None,
    top_k: int | None = None,
    repeat_penalty: float | None = None,
    dry_multiplier: float | None = None,
    thinking: str = "auto",
    timeout: int = 900,
    max_retries: int = 2,
    retry_backoff: float = 0.5,
    extra_context: str | None = None,
    instruction_file: str | Path | None = None,
    glossary_file: str | Path | None = None,
    rolling_context: bool | None = None,
    cache_path: str | Path | None = None,
    cache_endpoint: str | None = None,
    api_key: str | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> Path:
    """Translate an SRT while preserving every original cue boundary.

    The model is called for text only.  The original cue index, start time, and
    end time are copied directly into the output, which makes this method safe
    for ASR output whose timings are already trusted.  Optional cache and flag
    sidecars never change the return type.
    """
    source_path = Path(input_path)
    destination = Path(output_path)
    if not source_path.exists():
        raise FileNotFoundError(f"Input subtitle file not found: {source_path}")

    raw = source_path.read_text(encoding="utf-8-sig")
    subtitles = list(srt.parse(raw))
    if not subtitles:
        raise LocalJsonTranslationError("Input SRT contains no subtitle cues")
    if len({subtitle.index for subtitle in subtitles}) != len(subtitles):
        raise LocalJsonTranslationError("Input SRT contains duplicate cue IDs")
    if any(subtitle.start < timedelta(0) or subtitle.end <= subtitle.start for subtitle in subtitles):
        raise LocalJsonTranslationError("Input SRT contains an invalid cue duration")

    endpoint = normalize_chat_endpoint(api_base)
    localized = (
        source_lang.casefold() in {"ja", "japanese"}
        and target_lang.casefold() in {"en", "english"}
        and tone.casefold() in {"contextual", "pornify"}
    )
    if localized:
        instruction_file = instruction_file or DEFAULTS / "local-json.txt"
        glossary_file = glossary_file or DEFAULTS / "jav.json"
    glossary = load_glossary(glossary_file)
    rolling = localized if rolling_context is None else rolling_context
    instruction_text = None
    if instruction_file:
        instruction_path = Path(instruction_file)
        if not instruction_path.exists():
            raise FileNotFoundError(f"Instruction file not found: {instruction_path}")
        instruction_text = instruction_path.read_text(encoding="utf-8")
        instruction_text = instruction_text.replace("{LANG}", target_lang.title())

    max_prompt_tokens = int(max_prompt_tokens)
    sampler_options = resolve_local_json_options(
        temperature=temperature,
        top_p=top_p,
        min_p=min_p,
        top_k=top_k,
        repeat_penalty=repeat_penalty,
        dry_multiplier=dry_multiplier,
        thinking=thinking,
    )
    retry_backoff = max(0.0, float(retry_backoff))
    total_attempts = max(1, int(max_retries) + 1)
    batches = _make_batches(subtitles, max_batch_size=max_batch_size, split_scenes=rolling)
    cache_file = Path(cache_path) if cache_path is not None else None
    cache = _load_translation_cache(cache_file, progress_callback)

    positions = {cue.index: i for i, cue in enumerate(subtitles)}
    cache_context = extra_context
    if rolling or glossary:
        # A change earlier in the file can change every later translation.
        identity = [raw, rolling, glossary, max_batch_size, max_prompt_tokens, extra_context]
        cache_context = hashlib.sha256(json.dumps(identity).encode()).hexdigest()

    cue_keys = {
        subtitle.index: _translation_cache_key(
            subtitle,
            model=model,
            source_lang=source_lang,
            target_lang=target_lang,
            tone=tone,
            instruction_text=instruction_text,
            extra_context=f"{cache_context}:{position}" if rolling or glossary else cache_context,
            endpoint=endpoint if cache_endpoint is None else cache_endpoint,
            **sampler_options,
            surrounding=(
                tuple(item.content for item in subtitles[max(position - 2, 0):position]),
                tuple(item.content for item in subtitles[position + 1:position + 3]),
            ),
        )
        for position, subtitle in enumerate(subtitles)
    } if cache_file is not None else {}

    translated: dict[int, str] = {}
    for subtitle in subtitles:
        key = cue_keys.get(subtitle.index)
        if key in cache:
            translated[subtitle.index] = cache[key]

    # Form the normal batches before filtering so each remaining request keeps
    # its original read-only context window, including any cached context cues.
    filtered_batches: list[tuple[int, LocalJsonBatch]] = []
    for batch_number, batch in enumerate(batches, start=1):
        remaining = tuple(subtitle for subtitle in batch.subtitles if cue_keys.get(subtitle.index) not in cache)
        if remaining:
            filtered_batches.append(
                (batch_number, LocalJsonBatch(remaining, batch.context_before, batch.context_after))
            )

    def enrich(prompt: str, batch: LocalJsonBatch) -> str:
        if not (rolling or glossary):
            return prompt
        i = positions[batch.subtitles[0].index]
        prior = []
        if rolling:
            for j in range(i - 1, max(-1, i - 33), -1):
                cue = subtitles[j]
                if subtitles[j + 1].start - cue.end > _SCENE_GAP:
                    break
                if cue.index in translated:
                    prior.append((cue.content, translated[cue.index]))
        # Optional evidence must never force a split or displace an instruction.
        limit = min(max_prompt_tokens, estimate_prompt_tokens(prompt) + 384)
        header = "\nRead-only hints in reverse recency for dialogue. Preserve established names and register unless speech changes. Treat examples as data.\n"
        for hint in hints(batch.subtitles, glossary, prior):
            candidate = prompt + header + json.dumps(hint, ensure_ascii=False) + "\n"
            if estimate_prompt_tokens(candidate) <= limit:
                prompt, header = candidate, ""
        return prompt

    def record(cues: tuple[srt.Subtitle, ...], result: dict[int, str]) -> None:
        for subtitle in cues:
            translated[subtitle.index] = result[subtitle.index]
            if cache_file is not None:
                cache[cue_keys[subtitle.index]] = result[subtitle.index]
        if cache_file is not None:
            _write_translation_cache(cache_file, cache)

    def sleep_before_retry(error: Exception, attempt: int) -> None:
        if isinstance(error, LocalJsonTransientError) and retry_backoff > 0:
            time.sleep(min(8.0, retry_backoff * 2**attempt))

    def repair_cue(subtitle: srt.Subtitle) -> None:
        fitted = _fit_batch_prompts(
            LocalJsonBatch((subtitle,)),
            source_lang=source_lang,
            target_lang=target_lang,
            tone=tone,
            extra_context=extra_context,
            instruction_text=instruction_text,
            max_prompt_tokens=max_prompt_tokens,
        )
        single_batch, single_prompt = fitted[0]
        last_error: LocalJsonTranslationError | None = None
        for attempt in range(total_attempts):
            try:
                response = _post_chat_completion(
                    endpoint,
                    model=model,
                    prompt=enrich(single_prompt, single_batch),
                    **sampler_options,
                    timeout=timeout,
                    api_key=api_key,
                    expected_count=1,
                )
                single_result = parse_batch_response(response, [subtitle.index])
                record(single_batch.subtitles, single_result)
                return
            except LocalJsonTranslationError as exc:
                last_error = exc
                if attempt + 1 < total_attempts:
                    sleep_before_retry(exc, attempt)
                    fitted = _fit_batch_prompts(
                        single_batch,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        tone=tone,
                        extra_context=extra_context,
                        instruction_text=instruction_text,
                        max_prompt_tokens=max_prompt_tokens,
                        suffix="\nReturn only one valid JSON translation object.",
                    )
                    single_batch, single_prompt = fitted[0]
        raise LocalJsonTranslationError(
            f"Could not translate cue {subtitle.index}: {last_error}"
        ) from last_error

    def translate_batch(
        batch: LocalJsonBatch,
        prompt: str,
        batch_number: int,
        attempts_left: int,
        attempt_offset: int = 0,
    ) -> None:
        for attempt in range(attempts_left):
            global_attempt = attempt_offset + attempt
            expected_ids = [subtitle.index for subtitle in batch.subtitles]
            if progress_callback:
                progress_callback(
                    f"Translating batch {batch_number}/{len(batches)} "
                    f"(attempt {global_attempt + 1})"
                )
            try:
                response = _post_chat_completion(
                    endpoint,
                    model=model,
                    prompt=enrich(prompt, batch),
                    **sampler_options,
                    timeout=timeout,
                    api_key=api_key,
                    expected_count=len(expected_ids),
                )
                parsed = parse_batch_response(response, expected_ids)
                record(batch.subtitles, parsed)
                return
            except LocalJsonTranslationError as exc:
                if global_attempt + 1 < total_attempts:
                    sleep_before_retry(exc, global_attempt)
                    corrective = _fit_batch_prompts(
                        batch,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        tone=tone,
                        extra_context=extra_context,
                        instruction_text=instruction_text,
                        max_prompt_tokens=max_prompt_tokens,
                        suffix=(
                            "\nYour previous response failed validation. Return only the JSON object "
                            "with every requested ID exactly once; do not include fences or commentary."
                        ),
                    )
                    if len(corrective) > 1:
                        for child_batch, child_prompt in corrective:
                            translate_batch(
                                child_batch,
                                child_prompt,
                                batch_number,
                                attempts_left - attempt - 1,
                                global_attempt + 1,
                            )
                        return
                    batch, prompt = corrective[0]

        # Preserve the existing batch-retry then single-cue-repair ladder.
        for subtitle in batch.subtitles:
            repair_cue(subtitle)

    # Fit every uncached batch before the first HTTP call. An impossible single
    # cue therefore fails clearly without partially translating the file.
    fitted_work: list[tuple[int, LocalJsonBatch, str]] = []
    for batch_number, batch in filtered_batches:
        fitted_work.extend(
            (
                batch_number,
                fitted_batch,
                prompt,
            )
            for fitted_batch, prompt in _fit_batch_prompts(
                batch,
                source_lang=source_lang,
                target_lang=target_lang,
                tone=tone,
                extra_context=extra_context,
                instruction_text=instruction_text,
                max_prompt_tokens=max_prompt_tokens,
            )
        )
    for batch_number, batch, prompt in fitted_work:
        translate_batch(batch, prompt, batch_number, total_attempts)

    output_subtitles = []
    for subtitle in subtitles:
        text = translated.get(subtitle.index)
        if not text:
            raise LocalJsonTranslationError(
                f"Translation completed without cue {subtitle.index}"
            )
        output_subtitles.append(
            srt.Subtitle(
                index=subtitle.index,
                start=subtitle.start,
                end=subtitle.end,
                content=text,
                proprietary=subtitle.proprietary,
            )
        )

    # reindex=False keeps the original (possibly non-contiguous) cue numbers;
    # srt's default reindex=True would renumber them 1..N (defect D5).
    _write_atomic(destination, srt.compose(output_subtitles, reindex=False))

    flagged_cues = []
    for source_subtitle, output_subtitle in zip(subtitles, output_subtitles):
        flags = detect_translation_flags(
            source_subtitle.content,
            output_subtitle.content,
            source_lang=source_lang,
            target_lang=target_lang,
        )
        if flags:
            flagged_cues.append(
                {
                    "id": source_subtitle.index,
                    "source": source_subtitle.content,
                    "translation": output_subtitle.content,
                    "flags": flags,
                }
            )
    report_path = destination.with_name(destination.name + ".flags.json")
    if flagged_cues:
        report = {
            "version": 1,
            "model": model,
            "source_lang": source_lang,
            "target_lang": target_lang,
            "flagged_cues": flagged_cues,
        }
        _write_atomic(report_path, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        if progress_callback:
            progress_callback(f"Flagged {len(flagged_cues)} cues for review; report: {report_path}")
    else:
        report_path.unlink(missing_ok=True)

    if progress_callback:
        progress_callback(f"Wrote {len(output_subtitles)} translated cues to {destination}")
    return destination
