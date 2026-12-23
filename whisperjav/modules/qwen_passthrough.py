"""Offline Japanese subset of WhisperJAV 18d29a5's relaxed sanitization gate."""

import json
import unicodedata
from functools import lru_cache
from pathlib import Path

ELONGATION = "っッーぅゥ"
# Marks NFKC keeps that belong to an emoji, not to a word: the variation selectors and the combining keycap.
_EMOJI_MARKS = frozenset("︎️⃣")

# The repetition rule's findings that make a line a loop (repetition_cleaner.RepetitionCleaner): a repeated word or
# phrase, its repeated-text check and its length limit. Its character patterns (a drawn-out sound such as イク〜〜〜〜
# or イクーーーー) are not a loop: the elongation marks count as part of the word (owner W799 5).
_LOOP_FINDINGS = frozenset(
    {
        "phrase_with_separator",
        "multi_char_word",
        "phrase_with_comma",
        "wavedash_comma_phrase",
        "sentence_phrase_repetition",
        "generic_repetition_safety_net",
        "length_limit_truncation",
    }
)


def normalize(text: str) -> str:
    """The one normalization for a text and a word: NFKC, case folding, then every space, punctuation mark,
    symbol, separator, control and format character removed, and the emoji variation selectors and keycap."""
    folded = unicodedata.normalize("NFKC", text or "").casefold()
    return "".join(
        ch for ch in folded if not (ch.isspace() or ch in _EMOJI_MARKS or unicodedata.category(ch)[0] in "PSZC")
    )


def _made_of(normalized: str, ws: tuple[str, ...]) -> bool:
    """True when the whole normalized text is a sequence of the words, each optionally followed by elongation marks.
    Worked out from the end of the text to its start (ok[i]: text[i:] is such words), so its time grows with the
    text's length times the number of words (a regex of overlapping words can take exponential time)."""
    n = len(normalized)
    if not ws or not n:
        return False
    ok = [False] * (n + 1)
    ok[n] = True
    for i in range(n - 1, -1, -1):
        for w in ws:
            if not normalized.startswith(w, i):
                continue
            j = i + len(w)
            while True:
                if ok[j]:
                    ok[i] = True
                    break
                if j < n and normalized[j] in ELONGATION:
                    j += 1
                else:
                    break
            if ok[i]:
                break
    return ok[0]


@lru_cache(maxsize=1)
def _words():
    path = Path(__file__).parents[1] / "data/hallucination_filters/passthrough_v01.json"
    return tuple(normalize(w) for w in json.loads(path.read_text(encoding="utf-8"))["japanese"])


def spare_sentence(sentence: str, full_text: str) -> bool:
    """Keep recognized Japanese words only when the whole frame is not looping."""
    if not _made_of(normalize(sentence), _words()):
        return False
    from whisperjav.config.sanitization_constants import RepetitionConstants
    from whisperjav.modules.repetition_cleaner import RepetitionCleaner

    limits = RepetitionConstants()
    if len(full_text) > limits.MAX_SUBTITLE_TEXT_LENGTH:
        return False
    _, findings = RepetitionCleaner(limits).clean_repetitions(full_text)
    return not any(f.get("type") in _LOOP_FINDINGS for f in findings)
