# Local Japanese subtitle audit · 23 December 2026

The original source references use commit 17d79c9. See the [run guide](README.md) for portable launchers. Measurements describe the initial December 23 profile before the [upstream adaptations](UPSTREAM.md).

## Findings in whisperjav/translate

| Source at 17d79c9 | Finding and resolution |
|---|---|
| cli.py 175–201, 505–556, 717–822 and service.py 318–329, 391–451 | Both skip implicit PySubtrans files. Both cap at eight and default to 0.1. An explicit endpoint bypasses bundled startup. The poorly named ollama_num_ctx also drives the JSON budget. Keep it equal to the server slot. |
| instructions.py 170 onward, defaults/{standard,contextual,pornify}.txt opening sections, providers.py 82–91 | PySubtrans files request scene/summary tags. Importing them whole breaks the direct contract. The new contextual and pornify JA→EN profiles select defaults/local-json.txt and jav.json locally. An explicit project file replaces that style file, while tone, fidelity and JSON requirements remain. The standard profile retains the basic prompt. Use an empty JSON object as a custom glossary to disable automatic terms. |
| local_json.py 131–236 | Original guidance already handled climax, refusals and explicit terms. Clinical examples were conditional. Their effect on blandness is unproven. Short register contrasts now replace the coffee and anatomical examples. Scene-specific terms are separate from unconditional style examples. |
| local_json.py 41–76, 313–410, 561–580, 602–675, 738–779, 892–953 | The original schema controlled count and shape, parser checked IDs, retries repaired errors, flags only reviewed text. Raw neighbors gave two cues each way. At 8192 the estimated prompt allowance is 6144, with 2048 reserved but no hard completion cap. The estimate is approximate. The patch adds up to 384 estimated tokens of optional hints after fitting, including during retries. It splits rolling batches at gaps over 12 s, retrieves three recent accepted pairs plus matching titled names within 32 cues, and includes glossary, scene inputs and sampler controls in cache identity. It does not infer unseen speakers or maintain an invented relationship synopsis. Name matching is heuristic. Add confirmed names as glossary keys for long scenes. |
| local_json.py 413–448, 486–533 | Old request sent temperature and top_p, disabled thinking for Qwen3 names only, and did not fingerprint server defaults. New auto covers Qwen4. Explicit off handles opaque aliases, server leaves template control alone. Optional min_p, top_k, repeat_penalty and dry_multiplier use explicit values, then settings, then server. Frequency and presence remain server flags. Review flags catch possible invented pairs, readiness and missing objections. They never rewrite dialogue. |
| core.py 90–138, ollama_manager.py 77–83, local_backend.py 175–182 | The PySubtrans cap allows 11 at 8192. Ollama's 50/.92/.05/1.1 settings do not govern direct JSON. Custom uses PySubtrans, local manages the bundled backend, Ollama manages its own server. The default Qwen3.5 4B Q4_K_M is bypassed here. No evidence that it caused a refusal in this endpoint workflow. |

## Measurements and evidence

The two first shards each occupy 15,537,914,144 bytes. SC117's second file is a symlink to the 11,520,258,240-byte table used by Heretic. Combined logical size per model is 25.20 GiB. Sparse access matters. Mmap can page in only the active subset. GPU use sampled around 6.33 GiB (6487 MiB whole device), swap use rose from 328 MiB to 2.7 GiB during the session. This was not an isolated peak measurement. Do not run ASR alongside it.

| Measured on the user's 4060 Laptop | Warm prompt tokens/s | Decode tokens/s | Wall seconds for 18 cues |
|---|---:|---:|---:|
| Heretic v3 IQ3_XXS, patched | 374–396 | 49.2–50.9 | 14.49 |
| SC117 IQ3_XXS, patched | 344–384 | 47.8–48.5 | 15.43 |

Three six-cue requests per row, seed 42, non-thinking, JSON grammar, server timings from the original local runs. These are server-reported processed tokens, including JSON overhead and benefiting from prompt reuse. Heretic's first original request processed 777 tokens in 41.53 s, then decoded at 38.78 tokens/s. The faster warm runs do not demonstrate a patch speedup. The SC117 baseline overlapped a queued CLI smoke check. The fixture is synthetic and the prompt was tuned on it. Use held-out audio before generalizing.

The original Heretic changed Sato-senpai to Senpai Sato and inferred readiness at cue 12. Both prompt-only and patched runs repaired those. The patched version lost a tag question at 17. SC117 added an unsupported “both” at 1 and preserved the name. Both recognized the station/climax distinction, negation and corrected act even at baseline. No evidence here that a sampler alone fixes generic style. Heretic is the provisional first choice.

### Alternatives and quantization

Sources checked 2026-12-23. Publication or measurement dates appear where verified. No matched JAV test was found for these exact quants.

| Candidate | Decision and evidence |
|---|---|
| [Qwen4](https://huggingface.co/blog/qwen4) released in early December 2026, [Heretic v3 family](https://huggingface.co/STBustamento/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF), [SC117](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF) | Use the existing files first. Refusal reduction and general benchmark retention do not establish fidelity. The family card does not certify the exact local Heretic repack. |
| [Shisa v2.1 Qwen3 8B](https://huggingface.co/XpressAI/shisa-v2.1-qwen3-8b-GGUF) | First bilingual dense challenger. Try Q4_K_M where available, then Q5 if the slot fits. Score JA→EN separately as shown by [JP-TL-Bench](https://blog.shisa.ai/posts/jp-tl-bench-directional-analysis/). |
| [Qwen3.5 9B GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) | Q4_K_M about 5.68 GB of files leaves room for cache and compute. IQ4_XS about 5.17 GB saves space. Q6_K about 7.46 GB is tight and Q8_0 exceeds VRAM. Compare these on the same base before attributing errors to quantization. |
| [Gemma 4 E4B](https://huggingface.co/bartowski/google_gemma-4-E4B-it-GGUF) and [2026 VN board](https://huggingface.co/datasets/yukobayashi500/vntl-leaderboard-2026/blob/main/README.md?code=true) | Test a compact Q4 build using its chat template. The board's Gemma 4 **12B** moved from 0.391 to about 0.696 with a prompt/protocol change. That result cannot be transferred to E4B. Qwen3 8B Q8 scored about 0.619 under the board's original protocol. These are proxy metrics. |
| [TranslateGemma 4B](https://huggingface.co/google/translategemma-4b-it), [VNTL Llama 3 8B](https://huggingface.co/lmg-anon/vntl-llama3-8b-v2-hf), [Sakura](https://github.com/SakuraLLM/SakuraLLM) | Test TranslateGemma with its source/target template as a literal reference. VNTL is a relevant specialized candidate but verify its training format and JSON compliance. Sakura targets JA→ZH. No comparable evidence justified switching to RP tunes, NLLB, PLaMo, Kotoba, CALM or LFM here. |

The [August 2025 multilingual study](https://arxiv.org/abs/2508.20893) supports testing low-bit sensitivity, without ranking GGUF variants for slang. IQ3_XXS enables this MoE by reducing weight traffic. IQ4_XS and Q4_K_M are middle options. Q6_K and Q8_0 are higher precision controls on smaller models. Do not treat those as a universal quality order. Test ambiguous verbs, rare surnames, formal-to-casual switches and negative endings with identical templates. A [December 5 4060 laptop benchmark](https://gist.github.com/akynte/4f252e4a9fa3e152f7351f19c6837fb8) had 61 GiB RAM and Q4_K_M. Its F16/Q8/Q4 KV decode rates at 4096 context were 34.34/33.86/33.65. Keep Q8 KV here. Try Q4 KV only under memory pressure and recheck long-range names. Weight and KV precision are separate experiments.

## Translation strategy

| Method | Trade-off |
|---|---|
| Single JSON pass | Strong alignment and easy repairs. No independent verification of semantic errors. |
| Matched glossary | Deterministic NFKC matching with aliases and longer forms first, capped at ten hints. Edit whisperjav/translate/defaults/jav.json with verified spellings. Generic word fragments can still match unrelated compounds. See [LinguaGacha glossary](https://github.com/neavo/LinguaGacha/wiki/GlossaryEN). |
| Rolling bilingual dialogue plus glossary | Selected for speed and continuity. Previous mistranslations can propagate. Split at known scene changes when gaps are absent. Compare [llm-subtrans batching](https://github.com/machinewrapped/llm-subtrans/wiki). |
| Literal draft then selective revision | For uncertain lines, give the reviewer the Japanese, draft, speaker evidence and adjacent cues. Ask it to check agency, corrections and register. Accept changes only with evidence. Two complete passes increase latency and can embellish. This remains a review procedure. |

The [Qwen4 card](https://huggingface.co/Qwen/Qwen4-35B-A3B) recommends non-thinking 0.7/0.8/top-k 20/min-p 0/presence 1.5/repetition 1.0 for general use. Thinking uses 1.0/0.95/20/0/0/1.0. Our 0.35/0.9/20/0/0/1.0 is a test profile for repeated dialogue. Leave frequency penalty, DRY and XTC off. Try min_p 0.03 or repeat 1.03 separately only if demonstrable loops persist. Thinking can spend the reserved output on reasoning. Verify template behavior on the actual alias. Keep strict JSON unless measured failures justify XML or numbered text with separate alignment checks. [The Format Tax, April 2026](https://arxiv.org/abs/2604.03616) found costs from format instructions themselves on other tasks. It does not show that grammar suppresses JAV expression. See [llama-server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).

## Qwen-only transcription

| Option | Evidence and decision |
|---|---|
| [Qwen3-ASR 1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | Baseline for interviews and mixed material. Keep installed qwen-asr 0.0.6 with Transformers 4.57.6. The separate [native HF checkpoint](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) documents Transformers 5.13+ and system-message hotwords, with a June 26, 2026 leaderboard. No demonstrated quality gain from changing runtime alone. That switch needs a separate adapter and environment. |
| [jaykwok JA Anime-Galgame 1.7B](https://huggingface.co/jaykwok/Qwen3-ASR-1.7B-JA-Anime-Galgame) | Author's 800-clip sample, seed 20260531. Overall CER 14.37% → 12.85%, deletions 4.18% → 2.42%, insertions 1.69% → 2.31%. Anime relative gain 26.8%, slight JSUT and Common Voice losses. Good acted-speech challenger. Live-action JAV remains unvalidated. |
| [neosophie JA 1.7B](https://huggingface.co/neosophie/Qwen3-ASR-1.7B-JA) | Specialized for proper nouns and kanji. Test when names dominate errors. No matched adult-audio CER found. |

Under whisperjav/, config/v4/ecosystems/qwen/models/qwen3-asr-1.7b.yaml 36–71 declares BF16, batch one, 4096 tokens, aligner and a much larger aggressive preset. Avoid equating YAML with the effective single-pass CLI. Use --dump-params to inspect the resolved CLI configuration. The [upstream pairing](https://github.com/meizhong986/WhisperJAV) and local README 254, 288–298, 349–362 include a second Anime-Whisper pass. modules/subtitle_pipeline/generators/anime_whisper.py 53, 168–171 uses a different recognizer. It is excluded here.

* modules/subtitle_pipeline/generators/qwen3.py 41–73, 138–191 forwards contexts and defaults to 1.1. modules/qwen_asr.py 252, 398–425, 1259–1300 formerly used blank contexts on omitted lists and skipped applying 1.0. Assembly already passed explicit context in normal use. The patch fixes omitted and explicitly empty cases, preserves retry durations and handles a BOM. Keep context short and factual. Use names.example.txt only with matching material. Never feed the entire translation glossary into every audio frame.
* modules/subtitle_pipeline/cleaners/qwen3.py 20–48 runs AssemblyTextCleaner before alignment. modules/assembly_text_cleaner.py 49–59, 142–187 shows repeat controls. Compare before/after on true repeated words. pipelines/qwen_pipeline.py 165, 1120–1159 gates both destructive final filters with one default-on switch. cleaners/nonverbal_line_filter.py 37–48 explicitly drops lone はい, うん, あ and ん. cleaners/nonlinguistic_utterance_filter.py 245–310 can discard sound-only lines. asr.sh disables those two output filters, retaining more valid replies and more noise. It keeps the assembly cleaner. In a separate diagnostic run add --no-qwen-assembly-cleaner to isolate upstream loss.
* main.py 904–954, 1027–1030 distinguishes the 4 s speech cap from 3 s grouping and Anime-Whisper-only leading silence. Start with FireRedVAD, 100 ms onset/offset pads. Try TEN on quiet onsets, Silero as a noise comparator and WhisperSeg as the single-pass default. These are experiments, not a ranking. Compare 4 vs 6 s if clauses split. Compare 100 vs 180 ms onset when consonants clip. Avoid double padding. Use PENALTY=1.0 versus 1.1 with and without hotwords and count real repeats, loops and inserted terms. No labeled audio was supplied. Only routing, cleaner behavior and CLI configuration were tested.

## Reproduce and score

Keep one server running. The original translator is read from local Git history at 17d79c9. Use a full checkout for the old and prompt arms. Results go in the ignored results/ folder. ab.py bypasses the translation cache, verifies the active alias, and writes fresh files for each arm. Compare mode works offline. Copy existing results before rerunning if retaining a particular seed. The controlled arm is overwritten on subsequent experiments.

```bash
cd scripts/local-qwen
PY=../../.venv/bin/python
for arm in old prompt new controlled compare; do "$PY" ab.py heretic "$arm" || break; done
# Optional separate experiment after saving controlled output
"$PY" ab.py heretic controlled --temperature 0.35 --thinking on
```

Old uses original code at 0.1, prompt adds local-json.txt at 0.1, new uses patched contextual defaults at 0.35 and controlled repeats the patched profile at 0.1. In heretic.tsv the two patched runs agreed exactly on 16/18 cues. Only 1 and 15 changed slightly. The comparison spans server restarts with a fixed seed. A single run cannot establish a universal temperature optimum. For other models pass their exact alias and use loopback port 18089. For thinking tests first confirm the template honors the override in server logs. No thinking or unconstrained output benchmark was performed.

1. Require exact ID/timing preservation and nonempty text. Compare mode verifies these and writes review TSVs, including a 20 characters/s review threshold. Any invented act, reversed boundary, altered actor or meaning-changing omission fails the affected cue regardless of fluency.
2. Blind the column names and rate each dimension 0, 1 or 2 for wrong, partial or correct. Weight meaning and agency 40%, register and natural speech 20%, names and relationships 15%, contextual disambiguation 15%, readability and vocalizations 10%. Divide each rating by two before weighting. Report critical errors separately. Do not reward synonym churn.
3. Check 1–5 for interview neutrality and travel, 6–8 and 12 for teasing and title continuity, 9–12 for refusal and reassurance, 13 for corrected act order, 14 for voiced reaction, 15 for ASR homophone and repetition, 16–17 for negation and location, 18 for unsupported elaboration. Check questions and reading speed independently. The 18 lines are a regression fixture, not a blind sample.
4. For a release decision, hold out at least 100 cues from several titles, stratify by scene and test three seeds in alternating order. Log cold start, warm prompt/decode, retries, peak VRAM and swap separately. Change one parameter at a time. For ASR use a manually transcribed subset and report normalized CER, term recall, insertions per minute, missed short replies and onset errors. Score translation again with corrected Japanese to separate the stages.

Verification used .venv/bin/python -m pytest -q on tests/test_local_json_robustness.py, tests/test_local_json_translation.py, tests/test_qwen_assembly_context.py, tests/test_nonlinguistic_utterance_filter.py and tests/test_gui_translation_forwarding.py. The live runs preceded the final review-only checks and gap isolation, neither of which changes prompts on this continuous fixture. The controlled run used the final code. No dependencies were changed.
