"""Bounded, source-grounded hints for direct subtitle translation."""

import json
import re
import unicodedata
from pathlib import Path

DEFAULTS = Path(__file__).with_name("defaults")
_TITLE = re.compile(r"([一-龯ァ-ヶ]{1,6})(?:さん|くん|君|先輩|先生|様|ちゃん)")


def load_glossary(path):
    if not path:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or any(
        not isinstance(value, str) or not value.strip()
        or any(not alias.strip() for alias in key.split("|"))
        for key, value in data.items()
    ):
        raise ValueError("Glossary must map nonempty term|alias keys to text")
    return data


def hints(cues, glossary, prior):
    """Yield high-priority hints first. Previous dialogue is evidence, never a role label."""
    text = unicodedata.normalize("NFKC", "\n".join(c.content for c in cues))
    matches = {}
    for key, value in glossary.items():
        for alias in key.split("|"):
            term = unicodedata.normalize("NFKC", alias.strip())
            if term in text:
                matches[term] = value
                break
    covered = set()
    for term in sorted(matches, key=len, reverse=True):
        if any(term in longer and term not in text.replace(longer, "") for longer in covered):
            continue
        covered.add(term)
        yield {"term": term, "sense_if_supported": matches[term]}
        if len(covered) >= 10:
            break

    for rank, (source, target) in enumerate(prior):
        if rank < 3 or any(name in text for name in _TITLE.findall(source)):
            yield {"previous_source": source, "previous_translation": target}
