#!/bin/bash
set -eu
R="$(cd "$(dirname "$0")/../.." && pwd)"
D="$R/whisperjav/translate/defaults"
exec "$R/.venv/bin/whisperjav-translate" -i "${1:?input SRT}" -o "${2:?output SRT}" \
 --provider local-json --endpoint http://127.0.0.1:18089/v1 --model "qwen4-${3:-heretic}" \
 --source japanese --target english --tone contextual --instructions-file "$D/local-json.txt" \
 --glossary-file "$D/jav.json" --rolling-context --thinking off --max-batch-size 6 --ollama-num-ctx 8192 \
 --temperature 0.35 --top-p 0.90 --top-k 20 --min-p 0 --repeat-penalty 1 --dry-multiplier 0 --yes
