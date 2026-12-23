"""Replay the original translator, prompt-only, or patched translator against loopback."""

import argparse
import csv
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import srt

from whisperjav.translate import local_json

root = Path(__file__).resolve().parent
repo = root.parents[1]
results = root / "results"
results.mkdir(exist_ok=True)
base = "http://127.0.0.1:18089/v1"
source = root / "mixed.srt"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", help="heretic, sc117, or an exact server model alias")
parser.add_argument("arm", choices=["old", "prompt", "new", "controlled", "compare"])
parser.add_argument("--temperature", type=float, default=0.1, help="controlled arm only")
parser.add_argument("--thinking", choices=["on", "off", "server"], default="off")
args = parser.parse_args()
model = args.model
alias = "qwen4-" + model if model in ("heretic", "sc117") else model
label = re.sub(r"[^a-zA-Z0-9_.-]", "_", model)


def path(arm):
    return results / f"{label}-{arm}.srt"


def read(file):
    return list(srt.parse(file.read_text(encoding="utf-8-sig")))


def check(rows):
    for row in zip(*rows, strict=True):
        if len({(c.index, c.start, c.end) for c in row}) != 1 or not all(c.content.strip() for c in row):
            raise ValueError(f"Invalid cue or timing at {row[0].index}")
        yield row


if args.arm == "compare":
    arms = [a for a in ("old", "prompt", "new", "controlled") if path(a).exists()]
    if len(arms) < 2:
        parser.error("Run two or more arms first")
    rows = [read(source)] + [read(path(a)) for a in arms]
    with (
        (results / f"{label}.tsv").open("w", newline="") as f,
        (results / f"{label}-review.tsv").open("w", newline="") as review,
    ):
        w = csv.writer(f, delimiter="\t")
        flags = csv.writer(review, delimiter="\t")
        w.writerow(["id", "ja", *arms])
        flags.writerow(["id", "arm", "review", "characters_per_second"])
        for row in check(rows):
            jp = row[0]
            w.writerow([jp.index, *[c.content for c in row]])
            for arm, c in zip(arms, row[1:], strict=True):
                issues = local_json.detect_translation_flags(jp.content, c.content, source_lang="ja", target_lang="en")
                cps = len(c.content) / (c.end - c.start).total_seconds()
                if cps > 20:
                    issues.append("fast")
                if issues:
                    flags.writerow([c.index, arm, ",".join(issues), round(cps, 1)])
    print(f"Verified {len(rows[0])} cues in {len(arms)} arms")
    sys.exit()

with urllib.request.urlopen(base + "/models", timeout=10) as response:
    if alias not in [m["id"] for m in json.load(response)["data"]]:
        parser.error(f"Active model differs from {alias}")
mod = local_json
kwargs = {}
if args.arm in ("old", "prompt"):
    original = subprocess.run(
        ["git", "show", "17d79c9faa39429977b679cad2bf716196898a93:whisperjav/translate/local_json.py"],
        cwd=repo,
        capture_output=True,
    )
    if original.returncode:
        parser.error("The old and prompt arms require commit 17d79c9 in your local Git history.")
    with tempfile.TemporaryDirectory() as tmp:
        baseline = Path(tmp) / "local_json.py"
        baseline.write_bytes(original.stdout)
        spec = importlib.util.spec_from_file_location("original", baseline)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["original"] = mod
        spec.loader.exec_module(mod)
elif args.arm == "controlled":
    kwargs.update(thinking=args.thinking, temperature=args.temperature)
start = time.monotonic()
kwargs.setdefault("temperature", 0.35 if args.arm == "new" else 0.1)
mod.translate_srt_local_json(
    source,
    path(args.arm),
    model=alias,
    api_base=base,
    tone="contextual",
    max_batch_size=6,
    top_p=0.9,
    timeout=300,
    progress_callback=print,
    instruction_file=repo / "whisperjav/translate/defaults/local-json.txt" if args.arm == "prompt" else None,
    **kwargs,
)
print("seconds", time.monotonic() - start)
list(check([read(source), read(path(args.arm))]))
