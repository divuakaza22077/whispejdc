# Local JSON translation for English SRT output

WhisperJAV now includes a direct `local-json` translation provider for local,
uncensored adult-video subtitle translation. It bypasses PySubtrans's
`Original>` / `Translation>` parser and uses a strict JSON response contract.

The provider keeps subtitle numbering and timings in WhisperJAV. The local model
returns only translated text, so malformed Markdown fences, repeated
`Translation>` markers, and `<summary>`/`<scene>` blocks cannot become subtitle
content through the normal parser path.

## Recommended RTX 4060 model

The default model is:

```text
qwen3-8b-uncensored
```

It is downloaded from the GGUF repository registered in
`whisperjav/translate/local_backend.py` on first use. The selected quantization
is Q4_K_M so the model can fit an 8 GB-class card with the translation context.

The prompt explicitly preserves slang, dirty talk, body-part terms, sexual acts,
moans, profanity, and adult vocabulary when present. “Uncensored” means the
translation path does not ask the model to sanitize or euphemize source text; it
does not authorize the model to invent sexual content absent from the source.

## CLI

```powershell
whisperjav-translate `
  -i input.ja.srt `
  --provider local-json `
  --model qwen3-8b-uncensored `
  --source japanese `
  --target english `
  --tone standard `
  --max-batch-size 6 `
  --max-retries 3 `
  --translate-gpu-layers -1
```

Use `--tone contextual` to keep neutral dialogue neutral while translating
explicit lines directly. Use `--tone pornify` only when you want a warmer,
explicit English style; it still must not invent content.

## OpenAI-compatible local endpoint

The provider can use an existing local OpenAI-compatible server instead of
starting WhisperJAV's bundled llama.cpp server:

```powershell
whisperjav-translate `
  -i input.ja.srt `
  --provider local-json `
  --model your-local-model `
  --endpoint http://127.0.0.1:8080/v1 `
  --api-key optional-local-key
```

The endpoint receives a non-streaming `/chat/completions` request. If the server
supports JSON response schemas, WhisperJAV requests the translation schema as a
decoding constraint and still validates the returned IDs defensively.

## Failure behavior

- Every requested cue ID must appear exactly once.
- An invalid batch is retried according to `--max-retries`.
- If a batch remains invalid, cues are retried individually.
- If a cue still fails, the translation fails rather than writing a partial SRT.
- Original cue start/end times are copied unchanged.
- Writes are atomic, so an interrupted run does not replace a previous output
  with a partially written file.

This provider is intended for English SRT generation from a Japanese SRT. It
also accepts the supported source/target language values and inserts the actual
direction into the prompt.
