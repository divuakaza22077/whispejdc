#!/bin/bash
set -eu
R="$(cd "$(dirname "$0")/../.." && pwd)"
args=()
if [[ -n "${2:-}" ]]; then
  [[ -r "$2" ]] || { echo "Cannot read $2" >&2; exit 2; }
  args+=(--qwen-context-file "$2")
fi
exec "$R/.venv/bin/python" -m whisperjav.main --mode qwen --qwen-generator qwen3 \
  --qwen-language Japanese --qwen-model-id "${ASR_MODEL:-Qwen/Qwen3-ASR-1.7B}" \
  --qwen-segmenter "${VAD:-firered-vad}" --qwen-max-speech-duration 4 \
  --qwen-vad-start-pad 100 --qwen-vad-end-pad 100 --qwen-repetition-penalty "${PENALTY:-1.1}" \
  --no-qwen-drop-nonverbal-lines "${args[@]}" "${1:?media file}"
