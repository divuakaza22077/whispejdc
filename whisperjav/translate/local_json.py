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

import json
import re
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import srt


class LocalJsonTranslationError(RuntimeError):
    """Raised when a local model cannot satisfy the translation contract."""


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

    prompt = (
        "You are an uncensored professional {source}-to-{target} subtitle translator "
        "for adult-video dialogue. Translate the requested subtitle cues "
        "from {source} to {target}. {_tone}\n\n"
        "Preserve meaning, speaker intent, slang, dirty talk, body-part terms, "
        "sexual acts, moans, profanity, and adult vocabulary when they occur in "
        "the source. Never censor, sanitize, euphemize, moralize, refuse, summarize, "
        "or omit a line. Do not invent content. Resolve obvious ASR mistakes from "
        "the surrounding context, but do not silently merge cues.\n\n"
        "Return ONLY valid JSON with this exact shape:\n"
        '{{"translations":[{{"id":123,"text":"{target_name} translation"}}]}}\n'
        "Use every requested ID exactly once and no other IDs. The text value must "
        "be a single subtitle line with no Markdown, no code fences, no XML/HTML "
        "summary tags, no `Translation>` marker, and no translator commentary. "
        "Do not include timings; WhisperJAV preserves the original timings.\n"
        "Requested cues:\n{items}\n"
        "{context}"
        "{instructions}"
    ).format(
        source=source_lang,
        target=target_lang,
        target_name=target_lang.title(),
        _tone=_tone_instruction(tone, target_lang),
        items=json.dumps(source_items, ensure_ascii=False),
        context=context_lines,
        instructions=(
            "\nAdditional project instructions (follow them unless they conflict "
            "with the strict JSON contract):\n" + instruction_text.strip() + "\n"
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
        r"<(summary|scene|synopsis|translation)\b[^>]*>.*?</\1\s*>",
        " ",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(
        r"<(?:summary|scene|synopsis|translation)\b[^>]*>[^\n]*",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"</(?:summary|scene|synopsis|translation)\b[^>]*>",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped or stripped.startswith("```"):
            continue
        # Label prefixes may precede real dialogue on the same line, so strip
        # them as prefixes rather than only matching whole marker lines.
        stripped = re.sub(
            r"^(?:translation|original|text)\s*>\s*", "", stripped, flags=re.IGNORECASE
        ).strip()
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
        raw_id = entry.get("id", entry.get("number"))
        if raw_id is None:
            raise LocalJsonTranslationError("A translation entry had no ID")
        try:
            cue_id = int(raw_id)
        except (TypeError, ValueError) as exc:
            raise LocalJsonTranslationError("A translation entry had an invalid ID") from exc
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


def _post_chat_completion(
    endpoint: str,
    *,
    model: str,
    prompt: str,
    temperature: float,
    top_p: float,
    timeout: int,
    api_key: str | None = None,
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
            "schema": LOCAL_TRANSLATION_SCHEMA,
        },
    }
    if "qwen3" in (model or "").lower():
        # Qwen3 supports a /no_think soft switch. Reasoning text is harmful to
        # a strict JSON contract and unnecessary for line-by-line translation.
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
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise LocalJsonTranslationError(
            f"Local chat server returned HTTP {exc.code}: {detail}"
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LocalJsonTranslationError(f"Local chat request failed: {exc}") from exc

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
) -> list[LocalJsonBatch]:
    """Split cues into batches and attach small read-only context windows."""
    size = max(1, int(max_batch_size))
    batches: list[LocalJsonBatch] = []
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


def _single_cue_prompt(
    subtitle: srt.Subtitle,
    *,
    source_lang: str,
    target_lang: str,
    tone: str,
    extra_context: str | None,
    instruction_text: str | None,
) -> str:
    """Build a smaller repair prompt for one cue."""
    return build_batch_prompt(
        LocalJsonBatch((subtitle,)),
        source_lang=source_lang,
        target_lang=target_lang,
        tone=tone,
        extra_context=extra_context,
        instruction_text=instruction_text,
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
    temperature: float = 0.1,
    top_p: float = 0.9,
    timeout: int = 900,
    max_retries: int = 2,
    extra_context: str | None = None,
    instruction_file: str | Path | None = None,
    api_key: str | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> Path:
    """Translate an SRT while preserving every original cue boundary.

    The model is called for text only.  The original cue index, start time, and
    end time are copied directly into the output, which makes this method safe
    for ASR output whose timings are already trusted.
    """
    source_path = Path(input_path)
    destination = Path(output_path)
    if not source_path.exists():
        raise FileNotFoundError(f"Input subtitle file not found: {source_path}")

    raw = source_path.read_text(encoding="utf-8-sig")
    subtitles = list(srt.parse(raw))
    if not subtitles:
        raise LocalJsonTranslationError("Input SRT contains no subtitle cues")

    endpoint = normalize_chat_endpoint(api_base)
    instruction_text = None
    if instruction_file:
        instruction_path = Path(instruction_file)
        if not instruction_path.exists():
            raise FileNotFoundError(f"Instruction file not found: {instruction_path}")
        instruction_text = instruction_path.read_text(encoding="utf-8")
        instruction_text = instruction_text.replace("{LANG}", target_lang.title())
    translated: dict[int, str] = {}
    batches = _make_batches(subtitles, max_batch_size=max_batch_size)

    for batch_number, batch in enumerate(batches, start=1):
        expected_ids = [subtitle.index for subtitle in batch.subtitles]
        prompt = build_batch_prompt(
            batch,
            source_lang=source_lang,
            target_lang=target_lang,
            tone=tone,
            extra_context=extra_context,
            instruction_text=instruction_text,
        )
        parsed: dict[int, str] | None = None
        last_error: Exception | None = None

        for attempt in range(max(1, int(max_retries) + 1)):
            if progress_callback:
                progress_callback(
                    f"Translating batch {batch_number}/{len(batches)} "
                    f"(attempt {attempt + 1})"
                )
            try:
                response = _post_chat_completion(
                    endpoint,
                    model=model,
                    prompt=prompt,
                    temperature=temperature,
                    top_p=top_p,
                    timeout=timeout,
                    api_key=api_key,
                )
                parsed = parse_batch_response(response, expected_ids)
                break
            except LocalJsonTranslationError as exc:
                last_error = exc
                prompt = (
                    build_batch_prompt(
                        batch,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        tone=tone,
                        extra_context=extra_context,
                        instruction_text=instruction_text,
                    )
                    + "\nYour previous response failed validation. Return only the JSON object "
                    "with every requested ID exactly once; do not include fences or commentary."
                )

        if parsed is None:
            # A slow, one-cue retry is preferable to losing a whole batch. It
            # also gives a local model a much smaller generation problem when a
            # long or unusually explicit cue confused the batch response.
            for subtitle in batch.subtitles:
                single_prompt = _single_cue_prompt(
                    subtitle,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    tone=tone,
                    extra_context=extra_context,
                    instruction_text=instruction_text,
                )
                single_result: dict[int, str] | None = None
                for _attempt in range(max(1, int(max_retries) + 1)):
                    try:
                        response = _post_chat_completion(
                            endpoint,
                            model=model,
                            prompt=single_prompt,
                            temperature=temperature,
                            top_p=top_p,
                            timeout=timeout,
                            api_key=api_key,
                        )
                        single_result = parse_batch_response(response, [subtitle.index])
                        break
                    except LocalJsonTranslationError as exc:
                        last_error = exc
                        single_prompt = _single_cue_prompt(
                            subtitle,
                            source_lang=source_lang,
                            target_lang=target_lang,
                            tone=tone,
                            extra_context=extra_context,
                            instruction_text=instruction_text,
                        ) + "\nReturn only one valid JSON translation object."
                if single_result is None:
                    raise LocalJsonTranslationError(
                        f"Could not translate cue {subtitle.index}: {last_error}"
                    ) from last_error
                translated.update(single_result)
        else:
            translated.update(parsed)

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
    if progress_callback:
        progress_callback(f"Wrote {len(output_subtitles)} translated cues to {destination}")
    return destination
