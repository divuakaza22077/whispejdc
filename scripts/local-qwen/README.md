# WhisperJAV · Japanese video to English subtitles

Use Qwen3-ASR to create a Japanese SRT, then translate it with Qwen4 on the local GPU. **Run transcription and translation separately** to stay within 8 GB of VRAM. If you already have a Japanese SRT, start at step 2.

Replace `/path/to/whispejdc` with your checkout. Install WhisperJAV in editable mode in its `.venv` with Python 3.12. [serve.sh](serve.sh) expects the local llama-server build with lazy mmap and MoE cache support and both GGUF shards for the selected model. Check the model paths in that script before starting.

The scripts use the project's Python 3.12 virtual environment automatically. No activation, Ollama, or API key is needed. The first transcription may download missing model weights from Hugging Face. Inference runs locally.

## 1. Transcribe in terminal 1

Replace the example path with your video. Choose one command. Start with the single pass for everyday use.

```bash
cd /path/to/whispejdc/scripts/local-qwen
./asr.sh "$HOME/Videos/movie.mp4"
```

If short lines are missing, try the slower two-pass profile instead.

```bash
cd /path/to/whispejdc/scripts/local-qwen
./asr-recall.sh "$HOME/Videos/movie.mp4"
```

Both profiles save subtitles beside the video. Check the final path printed by WhisperJAV.

| Profile | Expected output for movie.mp4 | How it works |
|---|---|---|
| Single pass | `movie.ja.whisperjav.srt` | Qwen3-ASR 1.7B with FireRedVAD |
| Two passes | `movie.ja.merged.whisperjav.srt` | Adds a Japanese Qwen3-ASR fine-tune with TEN VAD to fill gaps |

Both passes use Qwen. The second pass can add dialogue in gaps but cannot correct missing words inside an overlapping cue. If merging falls back to a single pass, use the actual SRT reported at completion.

## 2. Start the translation server in terminal 1

Wait until transcription exits, then run the server and leave this terminal open.

```bash
cd /path/to/whispejdc/scripts/local-qwen
./serve.sh heretic
```

## 3. Translate in terminal 2

```bash
cd /path/to/whispejdc/scripts/local-qwen
curl -fsS http://127.0.0.1:18089/health
```

Wait for `{"status":"ok"}`. Then run the command below with the Japanese SRT from step 1. For the two-pass profile, replace the input filename with the merged filename.

```bash
./translate.sh "$HOME/Videos/movie.ja.whisperjav.srt" "$HOME/Videos/movie.en.srt" heretic
```

Open the video and select **movie.en.srt** in your player. Keep the Japanese file for review. The wrapper uses automatic confirmation, so choose a fresh output name if you want to keep an earlier translation.

Press **Ctrl+C** in terminal 1 to stop the server when finished or before transcribing another video.

## Quick test without a video

With the server running, translate the included 18-cue sample in terminal 2.

```bash
cd /path/to/whispejdc/scripts/local-qwen
./translate.sh mixed.srt sample.en.srt heretic
```

## Optional settings

- **Names and terminology** — Copy [names.example.txt](names.example.txt), replace the example with names verified for your video, then run `./asr.sh "$HOME/Videos/movie.mp4" ./names.txt`. Only the single-pass wrapper takes a second argument.
- **Translation style** — Edit [local-json.txt](../../whisperjav/translate/defaults/local-json.txt) for tone and [jav.json](../../whisperjav/translate/defaults/jav.json) for terminology. The wrapper reads these files on each run. Use a new output filename when comparing settings.
- **Alternative model** — Stop Heretic, start `./serve.sh sc117`, then use `sc117` as the last argument to `./translate.sh`. Both aliases must match.
- **Desktop interface** — Run the following from a terminal. The optional second GUI pass defaults to base Qwen. Select JA Anime-Galgame for pass 2 to match the two-pass script.

```bash
cd /path/to/whispejdc
./WhisperJAV.sh
```

## Troubleshooting

| Symptom | What to check |
|---|---|
| Connection refused or HTTP 503 | Check terminal 1. Wait for the server to finish loading and retry the health check. |
| GPU memory error | Stop the other inference process and close GPU-heavy applications. |
| More breaths or noise than expected | Both profiles retain short replies and vocalizations. Enable “Filter standalone vocalizations” in the GUI if needed. |
| Translation seems unchanged | A nearby `.cache.json` may be reused. Try a new output path. Review `.flags.json` if generated. |
| Script cannot find a binary | The scripts expect the checkout above, its `.venv`, `~/.local/bin/llama-server` and the existing GGUF shards under `~/models`. |

See [upstream changes](UPSTREAM.md) for the Qwen fixes and [the audit](REPORT.md) for benchmarks and A/B testing.
