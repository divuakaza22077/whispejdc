# WhisperJAV upstream adaptation · December 23, 2026

Compared local 17d79c9 with [official 18d29a5, December 14, 2026](https://github.com/meizhong986/WhisperJAV/tree/18d29a5c5a0bd01391ac41a3aaa1e48c47f9798c). The upstream commit labels itself 1.10.04. This is a selective backport. The installed 1.9.5 fork, Transformers 4 and native llama-server remain in use.

## Which command to use

Run these commands from `scripts/local-qwen`.

* Normal Qwen-only transcription uses `./asr.sh recording.mp4`. It also accepts an optional second argument with verified names.
* For missed lines try `./asr-recall.sh recording.mp4`. This executes two Qwen3 passes serially. Base 1.7B with FireRedVAD gets priority. The [Jaykwok Qwen fine-tune](https://huggingface.co/jaykwok/Qwen3-ASR-1.7B-JA-Anime-Galgame) with TEN fills nonoverlapping gaps only. It cannot restore missing words inside a cue that already overlaps. It may add noise. To use the same base twice set SECOND_MODEL=Qwen/Qwen3-ASR-1.7B. Keep outputs from different experiments in separate locations.
* GUI ensemble starts with Qwen3 1.7B. Optional pass 2 defaults to the same Qwen with TEN. Choose JA Anime-Galgame in the second model selector to reproduce the two-model experiment. Existing customized choices remain available. Both GUI passes keep short replies by default. The checkbox still allows filtering. The standard raw CLI retains its previous filter defaults.
* Stop llama-server before ASR. Weights will download on first use if missing. No new weights were installed. Both passes were verified with --dump-params. No audio or speed claims have been validated for that profile.

## Changes

The upstream [Qwen loader](https://github.com/meizhong986/WhisperJAV/blob/18d29a5/whisperjav/modules/qwen_asr.py) handles issue 494. The local backport checks checkpoint keys after both loads and repairs a missing projection only for verified tied weights. It leaves unknown checkpoints alone. The live Jaykwok safetensors header had the input embeddings and no separate lm_head. The config declared tying. This matters particularly on newer Transformers. It does not prove that the previous loader was producing bad speech.

The [upstream pass-through list](https://github.com/meizhong986/WhisperJAV/blob/18d29a5/whisperjav/data/hallucination_filters/passthrough_v01.json) is packaged verbatim. The Japanese Qwen assembly cleaner uses a local subset of the relaxed rule for exact hallucination-list hits, checking the whole frame for loops. No remote refresh or change to unrelated ASR cleaners. All seven forms also participate in dynamic translation hints.

The [documentation glossary](https://github.com/meizhong986/WhisperJAV/blob/18d29a5/docs/translation-glossary.md) covers English-to-Chinese technical documentation. The three bundled [official templates](https://github.com/meizhong986/WhisperJAV/tree/18d29a5/whisperjav/translate/defaults) matched the original checkout byte-for-byte. Adapted their tone progression, brevity, avoidance of added pet names, and examples for direct JSON. The contextual template expands one Japanese line into an unspoken demand. Our version preserves only what the Japanese says. The additional glossary senses are local editorial choices.

Verified on the RTX 4060 using the local translation wrapper and Heretic. The final prompt restored questions in cues 5 and 17 on the synthetic fixture. The earlier model comparison in [REPORT.md](REPORT.md) used the previous prompt. Do not interpret this fixture as a held-out benchmark.
