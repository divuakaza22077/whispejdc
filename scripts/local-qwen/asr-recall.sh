#!/bin/bash
# Two Qwen recognizers run in sequence. Pass one wins overlaps.
set -eu
R="$(cd "$(dirname "$0")/../.." && pwd)"
params='{"generator_backend":"qwen3","drop_nonverbal_lines":false,"timestamp_mode":"vad_only","framer":"vad-grouped"}'
exec "$R/.venv/bin/python" -m whisperjav.main --ensemble --ensemble-serial \
  --pass1-pipeline qwen --pass1-model Qwen/Qwen3-ASR-1.7B \
  --pass1-qwen-params "$params" --pass1-speech-segmenter firered-vad --pass1-sensitivity aggressive \
  --pass2-pipeline qwen --pass2-model "${SECOND_MODEL:-jaykwok/Qwen3-ASR-1.7B-JA-Anime-Galgame}" \
  --pass2-qwen-params "$params" --pass2-speech-segmenter ten --pass2-sensitivity aggressive \
  --merge-strategy pass1_primary "${1:?media file}"
