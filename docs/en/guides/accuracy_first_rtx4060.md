# Accuracy-first Japanese subtitles on an RTX 4060

This guide records the accuracy-first configurations for the v1.9.5 codebase.
It deliberately separates **text accuracy** from **timestamp accuracy**: a
forced aligner can improve timing, but it cannot repair an incorrect transcript.

## Recommended Qwen/ChronosJAV experiment

Use the Qwen ASR model with a Japanese/ASMR-oriented speech segmenter, then
enable the Qwen ForcedAligner when word-level timing is more important than
VRAM headroom:

```powershell
whisperjav input.mkv `
  --mode qwen `
  --qwen-model-id Qwen/Qwen3-ASR-1.7B `
  --qwen-device cuda `
  --qwen-dtype float16 `
  --qwen-attn sdpa `
  --qwen-language Japanese `
  --qwen-scene semantic `
  --qwen-segmenter whisperseg `
  --qwen-framer vad-grouped `
  --qwen-max-group-duration 4.0 `
  --qwen-chunk-threshold 0.3 `
  --qwen-max-speech-duration 4.0 `
  --qwen-batch-size 1 `
  --qwen-timestamps word `
  --qwen-aligner Qwen/Qwen3-ForcedAligner-0.6B `
  --qwen-timestamp-mode aligner_vad_fallback `
  --qwen-regroup standard `
  --qwen-max-tokens-per-second 0
```

Why these settings:

- `float16`, batch size 1, and sequential ASR/aligner loading are safer on an
  8 GB RTX 4060 than loading both models concurrently.
- `aligner_vad_fallback` is safer than `aligner_only`: if alignment is missing
  or rejected by integrity checks, timing falls back to speech regions instead
  of silently returning collapsed timestamps.
- A 4-second group keeps more recognizer context than the 2–3 second defaults
  while remaining bounded for the ForcedAligner and subtitle reconstruction.
- `--qwen-max-tokens-per-second 0` disables the dynamic token floor. This is an
  accuracy experiment for dense or unusually long Japanese lines; it is slower
  and uses the static `--qwen-max-tokens` limit.

If the 1.7B model does not fit after other GPU allocations, try:

```text
--qwen-model-id Qwen/Qwen3-ASR-0.6B
```

Do not use `full-scene` framing with Anime-Whisper for this goal. It can give a
recognizer more context, but a full scene is not a safe substitute for bounded
Whisper windows and can make timing/reconstruction less predictable.

## Anime-Whisper

Anime-Whisper is useful as a second text-generation opinion, but in the current
implementation it intentionally uses `vad_only` timing and does not load the
Qwen ForcedAligner. Use it for recall or ensemble comparison, not as the final
word-timestamp authority.

For a timing-focused Anime-Whisper experiment, start with:

```text
--mode qwen --qwen-generator anime-whisper
--qwen-segmenter whisperseg
--qwen-max-group-duration 4.0
--qwen-max-speech-duration 4.0
--qwen-regroup standard
```

Compare this against the Qwen3 + ForcedAligner run on the same short reference
clips. Do not infer a winner from elapsed time alone.

## Fidelity / classic Whisper

The classic pipelines intentionally default to `large-v2` because the tuned
v1.9.x JAV presets regressed on `large-v3` in the repository's own acceptance
history. Fidelity is still a useful text-quality cross-check, but an 8 GB GPU
may not have enough headroom for the project's full PyTorch `large-v2` path.

Use Balanced or a quantized external Faster-Whisper runtime as the practical
classic fallback. If comparing against an external Faster-Whisper XXL build,
keep it as a separate reference pass: v1.9.5 accepts XXL as a pass-2 provider,
not as the normal pass-1 pipeline.

## How to evaluate accuracy

Use a small fixed reference set that includes:

1. quiet whispering;
2. background music and sound effects;
3. short emotional lines;
4. overlapping speech;
5. proper names and uncommon vocabulary.

For each run, preserve:

- raw Japanese SRT;
- final regrouped SRT;
- per-scene diagnostics JSON;
- the exact command and model IDs;
- the same audio and same output language.

Score text and timing separately. A timing improvement that comes from dropping
quiet lines is not an accuracy improvement.
