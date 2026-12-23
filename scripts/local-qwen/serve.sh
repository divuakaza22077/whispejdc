#!/bin/bash
set -eu
case ${1:-heretic} in
heretic) model=("$HOME"/models/qwen4-heretic-v3-iq3_xxs/*00001-of-00002.gguf);;
sc117) model=("$HOME"/models/qwen4-sc117-iq3_xxs/*00001-of-00002.gguf);;
*) exit 2;;
esac
exec "$HOME/.local/bin/llama-server" -m "${model[0]}" --alias "qwen4-${1:-heretic}" --host 127.0.0.1 --port 18089 \
 --fit off -ngl 99 --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --n-cpu-moe 35 --moe-cache-mib 2560 \
 -c 8192 -np 1 -fa on -ctk q8_0 -ctv q8_0 -b 512 -ub 256 -t 6 -tb 8 --jinja --reasoning off \
 --temp 0.35 --top-p 0.9 --top-k 20 --min-p 0 --repeat-penalty 1 --presence-penalty 0 --frequency-penalty 0 --dry-multiplier 0 --seed 42
