# Custom Fusion LLM Inference Engine -> focusing on multi agent performance.
**This is a fork of [ddalcu/mlx-serve](https://github.com/ddalcu/mlx-serve)** by [michal1000w](https://github.com/michal1000w), where I wrote the changes below. Everything else is upstream's work.

- **Fusion engine (experimental), for agent fleets on Qwen4** (`qwen4_exp`, `qwen4`, `qwen4_moe`, and their `_text` variants). When several agents share a long system prompt, it is prefilled once and the other agents restore it, instead of every agent prefilling it again. To turn it on, open **Model Settings → Engine → "Fusion (experimental)"**. On an M2 Max with Qwen4-35B-A3B 8-bit and agents sharing a 4.4k-token prompt, total throughput went from 29–31 to 85–140 tok/s at 8–32 agents. The slowest first token went from 61–256 s to 8–15 s. Single-user speed is unchanged.
- **The Benchmark panel runs several agents at once.** It has 1 to 32 concurrent agents, a shared-prefix toggle and an engine picker, and reports total tokens per second and first-token times.
- **Agent fleets & single-user acceleration on GLM-5.3-Flash, DeepSeek-V4.1, Qwen4-35B-A3B, Qwen3.8-Flash-Next, and Muse-Spark-Open-816B-A42B.** Up to 512 conversations share each decode step. Each expert's weights are read once for every agent routed to it through register-direct fused QMV-MMA (`WK=1 WM=2` on odd-512 `K`, wide `BM=32 WK=1 WM=2 WN=2 TN=2` at dense prefill/crowd regimes, and low-spill `TN=2` on wide/3-bit MoE banks) and sparse QMV MoE kernels. Prompts that arrive together prefill in one weight-shared forward (`Caps.prefill_rows`, up to 64 agents per joined batch on Qwen4/Qwen3.8), DeepSeek-V4.1 batches its indexer, window/compressed decode attention, and up-to-64-agent ragged DSpark verification across agents (plus non-NAX fused decode, `VheadBitplane` progressive exact `lm_head` on solo greedy DSpark rounds, slot-major multi-row `moe_gu_sm`/`moe_dn_sm` MoE verify, 4-bit draft-only LM head, and async draft-ahead), GLM-5.3-Flash batches dense/sparse latent attention plus pre-projected KDA steps (with optional `MLX_SERVE_KDA_STATE_FP16=1`) and loads native `.gguf` DFlash2 drafters directly onto MLX with 4-bit large-sidecar & 2-bit/4-bit coarse rerank heads, Qwen4-35B-A3B / Qwen3.8-Flash-Next run single-dispatch 2-row/sg FP16 batched GDN, unified read-only `[N, S]` wide-batched MTP verification with fused `gdn_verify_batched`/`gdn_commit_batched` over persistent SSM groups + batched `S=1` MTP head attention (`N = 5..128`, 2-bit `msv_qmv_rows` coarse rerank + `WideMtpController`), 2D QK-norm+RoPE, fused non-NAX HC prefill (`hc_prefill_upmix_simd` + batched 4-stream norm), mixed-width fused-shared `KL=8` affine MoE decode/verify, 8-bit `vqmm` `.msg` verify, universal zero-copy stacked batched sampling, chunked persistent SSM/KV+QSA groups, and coalesced cache clears (with optional `MLX_SERVE_GDN_STATE_FP16=1`), and Muse-Spark-Open-816B-A42B runs a native `muse_spark` plugin with FP32 cross-layer fused `norm_add_norm`, 32-weight aligned 3-bit Latent MoE decode + `tn=2` / `BM=32` batched verify/multi-agent dispatch, `F_NOCACHE` large-pack loading, `RadixArk/Muse-Spark-Open-DFlash2` (auto 4-bit sidecar + 4-bit coarse rerank), exact bit-plane progressive `lm_head` screening (`VheadBitplane`), two-pass shared-prefix Cascade Attention (`cascade_prefix` + `cascade_merge` over BF16 and Q8 KV), batched multi-slot DFlash2 verification (`DflashGroupController`), and automatic sparse-target `prefill_rows` grouping. Measured steady-state decode speed on a Mac Studio M3 Ultra (80-core GPU, 512 GB, macOS 27.2):

   | Agents | GLM-5.3-Flash (F32 / FP16 KDA), tok/s | DeepSeek-V4.1-Flash, tok/s | Qwen4-35B-A3B (`1207` MTP, F32 / FP16 GDN), tok/s | Qwen3.8-Flash-Next (F32 / FP16 GDN), tok/s | Muse-Spark-816B-A42B (`oQ3e` + DFlash2), tok/s | Slowest first token, GLM / DeepSeek / Qwen4 / Qwen3.8 / Muse |
   |---:|---:|---:|---:|---:|---:|---:|
   | 1 | 40.6–51.9 *(DFlash2-GGUF prose/code, 69.6 math, 102.3–110.6 echo)* / 39.0 *(AR)* | 76.6 *(DSpark code, 55.1 prose, 106.2 echo)* / 44.8 *(AR)* | 205.1 *(MTP `1207` code, 137.3–168.7 prose, 337.5 echo; DFlash2 207.1 py / 263.8 echo)* / 121.8 *(AR)* | 133.9 *(MTP code, 200.2–218.6 echo)* / 68.6 *(AR)* | 22.0–36.7 *(DFlash2 prose/code/math: 22.0/31.0/36.7, 34.6 echo)* / 19.1 *(AR)* | 0.3 s / 0.2 s / 0.1 s / 0.1 s / 0.6 s |
   | 16 | 150.7 / 156.6 | 141.9 | 694.2 *(wide MTP, F32 GDN; N=8: 417.0)* / 600.2 *(AR FP16)* | 455.7 *(wide MTP, FP16 GDN)* / 356.6 *(AR FP16)* | 78.5 *(71.7 agg)* | 4.6 s / 5.0 s / 0.4 s / 0.9 s / 2.7 s |
   | 128 | 326.8 / 351.1 | 387.3 | 1,328.4 / 1,515.8 | 713.2 / 826.5 *(N=64: 713.8)* | 136.2 *(107.0 agg; N=64: 121.1)* | 35.4 s / 35.1 s / 10.3 s / 20.4 s / 39.3 s |
   | 256 | 381.0 / 413.4 | 422.4 | 1,446.1 / 1,717.7 | 796.8 / 938.2 | 147.9 *(113.4 agg)* | 98.6 s / 95.6 s / 29.7 s / 44.0 s / 84.3 s |
   | 512 | — / 447.3 | 476.1 | — / 1,793.8 | 838.0 / 992.8 | — | 232.0 s / 220.3 s / 53.9 s / 108.4 s / — |

   Packs: `GLM-5.3-Flash-MLX-mixed-4_8bit` (peak RSS 166.0 GB at 512 agents; DFlash2 via `GLM-5.3-Flash-DFlash2-bf16.gguf`, +0.21 GB RSS), `DeepSeek-V4.1-Flash-1017-MLX-Serve-iQ-MLX-3.0bpw` (DSpark on, peak RSS 84.1 GB at 512 agents), `Qwen4-35B-A3B-oQ4e-mtp` rev `1207` (updated Dec 7 MTP weights, +28–33% code / +20–47% echo over Dec 4 MTP; peak RSS 31.6 GB at 512 agents with `--ple-gpu` and FP16 GDN; 64 agents: 1,260.3 tok/s), `Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw` (MTP on, peak RSS 67.9 GB at 512 agents with `--ple-gpu` and FP16 GDN; 64 agents: 686.7 tok/s; single-user MTP adaptive: 104.4–116.6 tok/s prose/code, depth-4: 122.1 tok/s code), and `Muse-Spark-Open-816B-A42B-oQ3e` + `RadixArk/Muse-Spark-Open-DFlash2` (auto 4-bit sidecar + 4-bit draft head, peak RSS 343.2 GB at 256 agents). Agents send ~140–250-token prompts at once and generate 96–512 tokens with greedy sampling (`--warmup-full`). Speed is total decode throughput while all agents are decoding simultaneously (single-user prefill: 154–491 tok/s GLM, 168–631 tok/s DeepSeek, 1,426–2,506 tok/s Qwen4, 329–1,254 tok/s Qwen3.8, 253–316 tok/s Muse-Spark; at 512 agents GLM F32 finished in 395.7 s / 248.5 tok/s aggregate without an all-concurrent steady window).

   **32k-context scaling (same Mac Studio M3 Ultra, ~32.0k–32.9k token prompt, greedy, `--warmup-full`):** post-prefill admission promise trimming, portable non-NAX `simdgroup_matrix` DSA prefill indexing (`dsa_indexer_simd`), 24-slot portable SIMD QSA block scoring (`qsa_score_slots`) + 12-slot dense bf16 QSA sparse attention (`qsa_attn_d_slots_grid`) with sliding QSA rings and sparse-QSA MTP policy (`sync_ms = 0` past 8k), tiled multi-slot DeepSeek-V4.1 indexer scoring (`idx_tile_slots`), and two-pass shared-prefix Cascade Attention (`cascade_prefix` + `cascade_merge` over BF16 and Q8 KV) + maskless sliding-window decode past 2048 tokens + `ctx.memo` mask reuse on Muse-Spark-816B. Multi-agent runs share a warmed 32k system prompt and generate 96–128 tokens per agent (steady-state concurrent decode tok/s; aggregate tok/s shown in parentheses):

   | Workload (32k prompt) | GLM-5.3-Flash (FP16 KDA) | DeepSeek-V4.1-Flash | Qwen4-35B-A3B (`1207` MTP, FP16 GDN, `--ple-gpu`) | Qwen3.8-Flash-Next (FP16 GDN, `--ple-gpu`) | Muse-Spark-816B-A42B (`oQ3e` + DFlash2 + Q8 KV) |
   |---|---:|---:|---:|---:|---:|
   | Cold 32k prefill (tok/s, TTFT) | 524 tok/s (61.9 s) | 1,033 tok/s (32.0 s) | 2,330 tok/s (14.4 s) | 1,339 tok/s (25.0 s) | 206 tok/s (154.8 s) |
   | 1 agent — Spec / AR (tok/s) | 49.2–49.9 *(DFlash2)* / 35.7 *(AR)* | 65.2 code, 43.6 prose *(DSpark)* / 41.3 *(AR)* | 155.5–158.0 *(MTP `1207`)* / 115.6 *(AR)* | 96.1 *(MTP)* / 65.9 *(AR)* | 25.2 *(DFlash2)* / 16.9 *(AR)* |
   | 8–16 agents — steady (agg), tok/s | 182.3 *(N=16)* | 124.6 *(65.7 agg, N=16)* | 375.7 *(305.8 agg, N=16)* | 270.2 *(218.7 agg, N=16)* | 48.9 *(40.9 agg, N=8)* / 60.1 *(49.2 agg, N=16)* |
   | 64 agents — steady (agg), tok/s | 167.6 *(72.5 agg)* | 136.2 *(81.0 agg, ragged DSpark)* | 683.4 *(477.6 agg)* | 471.8 *(331.6 agg)* | — |
   | 128 agents — steady (agg), tok/s | *(73.8 agg)* | *(90.8 agg)* | 733.4 *(490.8 agg)* | 527.6 *(353.3 agg)* | — |
   | Peak RSS (32k) | 166.3 GB | 84.3 GB | 31.8 GB | 67.7 GB | 343.2 GB |

### DeepSeek V4.1 Flash 1214 and Amazon Ergo on M3 Ultra

Mac Studio M3 Ultra, 512 GiB unified memory, ReleaseFast with full warm-up. Rates are tokens per second. The earlier DeepSeek fleet and 32k tables use **1017**.

| Model | Single-agent task | Prompt tokens | Reasoning | Cold prefill | Plain decode | DSpark decode |
|---|---|---:|---|---:|---:|---:|
| DeepSeek 1214 | Original incident report | 65,656–65,657 | High | 1,034.8 | — | 53.2 |
| DeepSeek 1214 | New SQL query | 65,643 | High | 1,035.4 | — | 65.9 |
| DeepSeek 1214 | TypeScript edit | 66,084 | High | 1,036.4 | — | 91.5 |
| Amazon Ergo 1.1T | Original paragraph | 79 | Off | 34.7 | 11.6 | 10.3 |
| Amazon Ergo 1.1T | Arithmetic | 88 | Off | 35.0 | 11.4 | 18.7 |
| Amazon Ergo 1.1T | Python leap-year function | 81 | Off | 33.1 | 11.3 | 26.9 |
| Amazon Ergo 1.1T | Streamed tool call | 117 | On | 35.4 | 11.4 | 21.9 |

**DeepSeek** used `mlx-community/DeepSeek-V4.1-Flash-1214-oQ3e-mtp` with resident Engram weights. Each row gives the median of three uncached requests. All nine answers passed the task checks. Decode includes reasoning tokens.

**Ergo** results in the single-agent and concurrent tables used the direct kernel from `31b7792e`. Both used [Ciru CVQ with Amazon DSpark](docs/reference.md#amazon-ergo) at a 16,384-token context limit with nine-row verification. Each single-agent row is one greedy pair with matching outputs, 41–74 generated tokens. Drafted requests ran first and plain requests reused the prompt. Decode excludes prefill. The short prose sample accepted too few drafts to beat plain decoding. Dashes indicate rates omitted from this table.

#### Amazon Ergo 1.1T with paired expert projections on M3 Ultra

When two rows select the same expert, the grouped kernel decodes its CVQ weights once for both up projections. This applies to 256-expert layers during 32-row prefill and nine-row verification. Prefill also shares the lookup table across each threadgroup. Verification computes router scores one row at a time to match plain decoding.

| Task | Prompt tokens | Direct prefill | Grouped prefill | Direct DSpark decode | Grouped DSpark decode |
|---|---:|---:|---:|---:|---:|
| Original paragraph | 62–63 | 34.13 | 37.23 | 10.62 | 10.94 |
| Arithmetic | 647 | 35.46 | 42.08 | 18.29 | 19.71 |
| Python leap-year function | 64 | 34.10 | 37.05 | 24.93 | 26.73 |

Each column reports median tokens/s for three greedy requests per task after one warm-up, with reasoning off and two prompt tokens cached. The direct kernel at `31b7792e` and the grouped kernel produced identical replies on all 12 paired requests, including warm-ups. Both runs used DSpark.

In a separate 79-token prose test, plain and drafted replies matched with two tokens cached (64 generated tokens) and again with 43 cached (72 generated tokens). The two cache settings produced different paragraphs.

#### Concurrent requests on the same M3 Ultra

| Model | Agents | Prompt per agent | Cache | Output tokens | Wall time | Aggregate output tok/s |
|---|---:|---|---|---:|---:|---:|
| DeepSeek 1214 | 2 | 65k–66k | Cold | 1,684 | 182.90 s | 9.2 |
| DeepSeek 1214 | 4 | 65k–66k | Warm | 1,955 | 20.32 s | 96.2 |
| DeepSeek 1214 | 8 | 65k–66k | Cold | 4,301 | 769.45 s | 5.6 |
| Amazon Ergo 1.1T | 3 | 66–67 | Warm | 32 | 3.49 s plain / 3.12 s DSpark enabled | 9.2 plain / 10.3 DSpark enabled |

Aggregate output rate divides total generated tokens by elapsed time from request launch through the last response, including prompt processing. Each row represents one group. Cache state and output lengths differ across groups.

DeepSeek ran independent SQL and edit tasks with high reasoning and DSpark. All 14 answers passed. Cold groups processed 807 and 691 prompt tokens/s until every agent had produced its first token, respectively. Their output streams did not overlap. Peak overlap was four warm streams. Aggregate throughput from first output to final response was **96.4 tokens/s**. Preparing those four prompts took 258.1 s separately.

Ergo repeated three distinct text markers with reasoning off. Both runs reused all but the last token of each prompt. All replies matched, and one of three requests attempted drafting in the DSpark run.

> No support for M5 Neural Accelerators for now as I don't have an M5 machine nor budget for one

![MLX-Serve, a local LLM and media server for Apple Silicon](website/assets/mlx-serve-header.jpg)

# MLX-Serve

Run open models on your Mac: chat, coding agents, images, video, music, speech and 3D. One native app and one local server that speaks the OpenAI, Anthropic and Ollama APIs. It runs offline, needs no Python and no account, and it's MIT licensed.

[![Release](https://img.shields.io/github/v/release/ddalcu/mlx-serve?style=flat-square&color=0071e3)](https://github.com/ddalcu/mlx-serve/releases/latest)
[![Downloads](https://img.shields.io/github/downloads/ddalcu/mlx-serve/total?style=flat-square&color=30d158)](https://github.com/ddalcu/mlx-serve/releases)
[![Stars](https://img.shields.io/github/stars/ddalcu/mlx-serve?style=flat-square&color=f7a41d)](https://github.com/ddalcu/mlx-serve/stargazers)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)

**[Download for Mac](https://github.com/ddalcu/mlx-serve/releases/latest/download/MLX-Serve.dmg)** · [Homebrew](#install) · [iPhone](https://apps.apple.com/us/app/mlx-chat-local-ai/id6787603518) · [Linux](#linux-and-windows) · [mlxserve.com](https://mlxserve.com/) · [简体中文](README.zh-CN.md)

![Chatting with a local model, making a picture and coding with Claude Code, all on one Mac](website/assets/demo.gif)

## Install

**The app.** [Download MLX-Serve](https://github.com/ddalcu/mlx-serve/releases/latest/download/MLX-Serve.dmg), drag it to Applications and open it. It needs macOS 26.2 or later on Apple Silicon, suggests a model that fits your Mac, and updates itself.

**Homebrew.**

```bash
brew tap ddalcu/mlx-serve https://github.com/ddalcu/mlx-serve
brew trust ddalcu/mlx-serve
brew install --cask mlx-serve   # the app
brew install mlx-serve          # or only the command-line server
```

**The terminal**, if you know Ollama:

```bash
mlx-serve run gemma4          # downloads Gemma 4 E4B, serves it and chats right here
mlx-serve pull gemma4:26b     # download only, resumable
mlx-serve serve               # serve everything you downloaded; models load when asked for
```

The server listens on `http://localhost:11234`. Point any OpenAI, Anthropic or Ollama client at it, or open that address in a browser for the built-in web console.

### iPhone

[MLX-Serve](https://apps.apple.com/us/app/mlx-chat-local-ai/id6787603518) puts the same engine on your iPhone: chat with Gemma 4, clone your voice, and make pictures and music, all on the phone and offline. It needs an A17 Pro-class iPhone or newer with iOS 26.

### Linux and Windows

Every release has Linux downloads for NVIDIA GPUs: x64 for RTX 20 to 50 cards, arm64 for DGX Spark, GH200 and Jetson Thor. On Windows with an NVIDIA card, one script builds it. Details are in [docs/building.md](docs/building.md#linux-and-windows-nvidia).

## What it does

- **Coding agents on a local model.** `mlx-serve launch claude` starts Claude Code against your Mac, set up with the model's real context window. Codex, OpenCode, pi, Grok and others work the same way. [Integrations](docs/integrations.md)
- **Pictures, video, music, speech and 3D.** FLUX.2, Qwen-Image, MiniMax-H3-Image, Krea, MOSS-Image, Ming-Image, LTX-Video, MiniMax-H3, ACE-Step, YuE2, Qwen3-TTS with voice cloning, and Hunyuan3D, in the app or over HTTP. [The app](docs/app.md)
- **Transcripts and meeting notes.** Speech to text in 30 languages, with word timings and who said what. The menu bar records a call and writes the notes. [API](docs/api.md#other-endpoints)
- **Models bigger than your Mac.** GLM-5.3-Flash and DeepSeek-V4.1-Flash run on a 128 GB Mac by reading their experts from the SSD. Two Macs on a Thunderbolt 5 cable can run one model together, and Macs on your network can use each other's models. [CLI](docs/cli.md) · [FAQ](docs/faq.md#can-my-macs-share-models-over-the-network)
- **An assistant that lives on your Mac.** Chat with your documents, talk to it hands-free, give agents a sandboxed shell and MCP tools, or schedule tasks in plain English. [The app](docs/app.md)
- **The APIs your tools already use.** OpenAI chat, completions and Responses, Anthropic Messages and Ollama, all on one port, with streaming, tool calls, JSON schemas, vision and reasoning. [API](docs/api.md)

## What can my Mac run?

The app suggests a first model for your Mac's memory:

| Memory | Suggested model |
|---|---|
| 16 GB | Gemma 4 E4B |
| 18–24 GB | Gemma 4 12B |
| 32 GB | Qwen 3.8 27B |
| 36 GB | Qwen 3.8 27B 6-bit |
| 48–64 GB | Qwen 3.8 27B 8-bit |
| 96 GB and up | Qwen3.8-Flash-Next (125B, about 6B active per token) |
| 128 GB | Also GLM-5.3-Flash and DeepSeek-V4.1-Flash, their experts streamed from the SSD |
| 256 GB | Also GLM-5.3-Flash in memory (NVIDIA's FP4 pack) |

Thousands more run too: any MLX model with a supported architecture, and any GGUF. The [tier list](https://mlxserve.com/llm-tier-list/) ranks the popular ones, and [docs/models.md](docs/models.md) lists every architecture.

## Speed

Decode speed in v26.12.2 on an M5 Ultra with 256 GB, on a code prompt, with speculative decoding on:

| Model | Tokens per second |
|---|---:|
| Qwen3.6 35B-A3B, 4-bit | 457 |
| Qwen3.8 27B, 4-bit | 252 |
| Qwen4 35B-A3B, 8-bit | 236 |
| Gemma 4 E4B, 4-bit | 199 |
| Gemma 4 26B-A4B, 4-bit | 188 |
| Qwen3.8-Flash-Next, 4.7 bits | 155 |

On an M4 Max, the same models decode 10% to 47% faster than they did in v26.8. Every release is measured the same way in [benchmarks.md](benchmarks.md); speculative decoding and tuning are in [docs/performance.md](docs/performance.md).

## Docs

- [Integrations](docs/integrations.md): Claude Code, Codex, OpenCode, pi, Zed and more
- [HTTP API](docs/api.md): OpenAI, Anthropic, Ollama and the media endpoints
- [CLI and server flags](docs/cli.md)
- [The Mac app](docs/app.md), with the media tour
- [Supported models](docs/models.md)
- Write a plugin without rebuilding the server: [model](docs/plugin-model.md), [media](docs/plugin-media.md), [quant](docs/plugin-quant.md), [engine](docs/plugin-engine.md)
- [Performance and tuning](docs/performance.md)
- [Building from source](docs/building.md) and [NVIDIA GPUs](docs/CUDA.md)
- [FAQ](docs/faq.md) and the [changelog](CHANGELOG.md)

## Build from source

You need Xcode 26.2 or later and [Homebrew](https://brew.sh):

```bash
git clone --recurse-submodules https://github.com/ddalcu/mlx-serve && cd mlx-serve
./app/build.sh
```

The script fetches the pinned Zig, builds MLX and llama.cpp, and signs the app ad hoc. There's no Python anywhere in the build. Server-only builds are in [docs/building.md](docs/building.md).

## Community

Questions, ideas and things you made: the [community chat on X](https://x.com/i/chat/group_join/g2108335256541741397/K38XS6aGRh) and [GitHub issues](https://github.com/ddalcu/mlx-serve/issues). Builds and deep dives go out on [YouTube](https://www.youtube.com/@DavidDalcu) and [X](https://x.com/ddalcu).

## Thank you

Thank you to the sponsors who back mlx-serve: @jcprichard, @skudinov, @davidfekke, @lojza3d, @cpko, @d-b, @alinselea, @sbusso, @Yue-Hao, @HLGRL, @iTAGXX, @abeansits, @VincentRK, @davecrist, @djnmrjnvc, @travishaby, Ivan Fioravanti, Patrik Svancara, Jaroslav, Marius, Johnny Dang, @R0xr1te and two supporters who gave anonymously. If it's useful to you, you can support it on [GitHub Sponsors](https://github.com/sponsors/ddalcu) or [Buy Me a Coffee](https://buymeacoffee.com/ddalcu). Nothing is paywalled: it's MIT now and stays MIT.

Thank you also to everyone who sends code, reports and ideas. The [contributors page](https://github.com/ddalcu/mlx-serve/graphs/contributors) shows the code side, and the [changelog](CHANGELOG.md) thanks people release by release.

## Acknowledgements

mlx-serve builds on [MLX](https://github.com/ml-explore/mlx), [mlx-c](https://github.com/ml-explore/mlx-c), [mlx-lm](https://github.com/ml-explore/mlx-lm), [llama.cpp](https://github.com/ggerganov/llama.cpp), [antirez/ds4](https://github.com/antirez/ds4), [mlx-stream](https://github.com/davidtai/mlx-stream), [Sushi](https://github.com/beamivalice/sushi), [nlohmann/json](https://github.com/nlohmann/json), [stb_image](https://github.com/nothings/stb), [libwebp](https://chromium.googlesource.com/webm/libwebp), [Hugging Face tokenizers](https://github.com/huggingface/tokenizers) and [Zig](https://ziglang.org). It runs the open models their authors published, and the app uses the [Anthropic](https://github.com/anthropics/swift-sdk) and [MCP](https://github.com/modelcontextprotocol/swift-sdk) Swift SDKs.

Licenses and required notices are in [NOTICE](NOTICE). If we missed you, please open a PR.

## Star history

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/star-history-dark.svg">
  <img alt="GitHub star history for ddalcu/mlx-serve" src="docs/star-history.svg">
</picture>

<!-- regenerate with: python3 scripts/star-chart.py -->

[![ddalcu%2Fmlx-serve | Trendshift](https://trendshift.io/api/badge/repositories/43025)](https://trendshift.io/repositories/43025)

If mlx-serve is useful to you, a star helps other people find it.

## License

MIT, see [LICENSE](LICENSE). Bundled third-party code keeps its own license: [NOTICE](NOTICE) lists it with the required attributions, and [LICENSE-APACHE-2.0](LICENSE-APACHE-2.0) has the Apache license text.
