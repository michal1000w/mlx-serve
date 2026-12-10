# qwen4_exp plugin (Qwen3.8-Flash-Next, Qwen4, Qwen4-MoE)

Owns `qwen4_exp`, `qwen4_exp_text` and Qwen4's `qwen4`, `qwen4_text`, `qwen4_moe`, `qwen4_moe_text` (the same trunk:
dense Qwen4 has no PLE and a dense MLP, both take transformers' QSA defaults per type): a qwen3_5 GDN+MoE trunk in 4
hyper-connection streams, n-gram PLE (`ngram_table.bin` or the n-gram rows embedded in the pack's shards), QSA sparse
attention past `indexer_budget`, an in-checkpoint MTP layer, a Qwen3-VL tower. Packs, oracle: `docs/reference.md`; fixtures: `fixtures/MANIFEST.md`.

- Table: `config.zig` (MLX-free claims + parse; a pack that shipped an unscaled rope also answers `Parsed.scaling` — the `config_overrides` document that YaRNs it and the window it resolves to, so a client offers the extension without knowing this arch)
   `Config` carries `ModelConfig`'s names, `model_config.zig` maps them
  one to one, pinned against `parseConfigLegacy` on both shipped packs), `bill.zig`, `plugin.zig` (load + forward),
  `contract.zig` (kernel contract).
- SERVED by the driver (`served.zig`); the legacy forward is deleted (`served.legacy_removed`, refused by name). The
  plugin owns its `Trunk` (`trunk.zig`, `trunk/`, `trunk_load.zig`: weights, config, module state, MTP head), copied
  from the SDK/engine code it used with `copied_from` headers and cut to qwen4's arms; a layout an arm it dropped
  would read is refused at load (`trunk_load.unservedLayout`). It adopts the driver's map (`Resident.take`, no second
  load). Hooks: `forward_settle` (deferred PLE), `release_slot` (`ssmGroupDrop`, QSA marks), `meters` (`[qsa-arms]`);
  `lm_head_mxfp8` arrives through `LoadCtx.settings_json`; int8 prefill is inert (Hadamard packs only). Proofs:
  `proof_test.zig` and `served_test.zig` replay tapes recorded from the legacy forward (`fixtures/*.tape`, frozen),
  `oracle_test.zig`; ModelOpt/combined-GDN/ternary arms have their own tests (fixture layouts the tapes lack).
- P8 DEBT, `engines/mlx/plugin/intree.zig` (in-tree only, delete when the ABI carries these): the MTP head, group
  lanes and the grouped verify run on the plugin's `Trunk` through `MtpHeadRef.qwen4`; the cluster worker runs a
  bare `Trunk` and the plugin reads the Thunderbolt plan (`distributed.planFor`). An ABI-clean head needs:
  (1) `ForwardOut.next`, the chained hidden apart from the projected one; (2) a fact that the trunk's hidden is the
  pre-mixer stream; (3) a placed head forward (dead history rows); (4) `HeadHooks.mark` with a length; (5) head
  snapshot / bytes / serialize for the prefix cache and SSD; (6) group lanes and the grouped verify on the plugin arm;
  (7) the rerank on the head's mixer output; (8) the slot's whole M-RoPE table (`intree.enter` hands the engine's ctx,
  `plugin.engineCtx`, a `SharedThreadLocal`).
- A pack an outside quant plugin claims (`outside.zig`): its non-MLX `.weight`s run on the table through `qmatmul`, its
  banks keyed by the bound array; an `exl3_ngram_trellis` table (`ngram_table.file`) decodes on the
  host; the rerank head is built from the head's identity matmul. Unclaimed or unserved layouts are refused by name.
- Unserved hooks: `cache.aux` (QSA history + PLE prev in checkpoints/SSD ride the engine's SSM entries),
  `capture_stream_all` (no caller on this arch).
- QSA's generic half is the SDK's block-sparse attention (`sdk/blocks/attention/sparse_block/`: `Blocks`/`Params`,
  score sheet, exact select, masks, decode kernel, float64 reference, its own contract); the indexer (YaRN/M-RoPE,
  pooled keys, hc reads), the key history and checkpoints, the gather and verify arms stay here.
- Kernel contract: every Metal kernel registered (`contract*.zig` here and in `sparse_block/`); the multi-launch ones
  (qsa_decode, qsa_select's split pair, qsa_attn) chained against their wrappers. Unregistered: qsa_decode's CUDA pair.

## Rules (from the root AGENTS.md)

- NOT a qwen3_5 pack: hyper-connections, n-gram PLE, QSA around the trunk; HF `hidden_states[i]` is the INPUT of layer
  i. Vision rows splice BEFORE the hc tile. `isLinearLayer` reads only `full_attention_interval`, which a
  `layer_types`-only config (transformers' Qwen4: `indexed_attention`) yields at parse; a non-periodic list is refused.
- An mlx-vlm pack is unmarked and zero-centered (`1 + w` at runtime): with no external n-gram table (embedded shards, or
  dense Qwen4 with none) the norm convention is read off the indexer norms (`infersQwen4Norms`), never assumed folded.
- Module state READ-ONLY: text slots batch-decode; only the MTP slot is exclusive (`slotExclusiveDecode`).
- The spec "hidden" IS the pre-mixer stream (`[B,L,hc*hidden]`); head row r = (stream r, token r+1) at r+1.
- Per-request state outside conv/ssm rides `SSMCacheEntry.aux_state` + `ple_prev`; every reset/free via
  `ssmFreeQsaState`; restore-parity bar = the chunking class (~0.3 nats top-5).
- QSA GATHERS selected blocks, never a dense `[S, kv]` mask; exact select `msv_qsa_select` (16-way split at decode);
  the score sheet stays ONE NAX kernel at every width (`msv_qsa_score`): decode, verify, prefill pick the same blocks.
- QSA's visible tail is PER QUERY; scores in f32; `torch.topk` keeps the LOWER index on ties; n-gram eos is the TEXT
  config's (`ngram_eos`). One YaRN mscale on every indexer arm; pooled keys rope with attention's M-RoPE table.
- Past the budget a solo dense-KV decode row skips mask, gather and SDPA (`sparse_block/decode.zig` `attend`): reduce BEFORE the
  select (a shuffle in divergent code returns garbage).
- A host read inside the layer loop is a GPU barrier: PLE defers (`ple_defer` + `flushDeferredPle`) and claims its
  spec slot at build time; the GPU arm settles its n-gram history at the NEXT forward.
- PLE read path is calibrated on the inference thread before and after warming, median of 5 (`calibrateArm`); a cold
  32 GB mmap is a serial SSD fault (`PrefetchPool`, `startWarm`); `--ple-gpu` gates the no-copy wrap BEFORE wrapping.
- Residual stream is bf16; the f32 fixture is the MATH oracle (`MLX_SERVE_DIAG=qwen4-stream-f32`); `qwen4 fixture bf16` pins
  streams at 0.999. GDN state + gate in f32 (`MLX_SERVE_GDN_STATE_F32=0` = bf16, `MLX_SERVE_GDN_STATE_FP16=1` = fp16 state
  with f32 gate under its own `"gdn-f16-state-v1"` SSD namespace).
- Persistent batched KV+QSA (`group_kv_qsa.zig`, `N >= 4` within QSA dense budget): live match runs BEFORE `eligible()` (per-slot
  buffers stay frozen at `init_len` until flush), per-tick QSA updates stage until `mlx_async_eval` succeeds, and `flushMember`
  evaluates flushed KV+QSA so prefix-cache snapshots never pin N-slot buffers.
- Tiny MoE oracles tie everywhere: fixtures dump the reference's own margins; `Qwen4Ties` acquits by those.
- MTP head state is a `Qwen4MtpState` swapped onto the module (`qwen4MtpActivate` before EVERY head touch); the head
  projects only the consumed row; its rounds stay solo (`mtpRoundsStaySolo`).
- A fast path keyed on one pack's quant layout is silent on another's: new pack layout => `tests/qwen4_engagement.sh`.
- A GGUF (`--mlx-gguf`, arch `qwen4exp`) loads affine-coded blocks as affine g32 (`sdk/quant/gguf/affine.zig`), so these
  kernels serve it (the grouped-verify arms keyed on 4-bit g64 still decline it); the table reads in place; its
  `mtp-*.gguf` head loads in our packs' head layout (experts 4-bit g64, the rest 8-bit g64: `requantHead`).
  Qwen4-35B-A3B's set (unsloth, 2 shards): the PLE table is the whole second shard, read in place from the page cache
  (never VRAM; same bytes in every quant, so a second quant's dir can symlink it); llama.cpp's fused `hc_*_down_inject`,
  `attn_qkv_gate` and `ssm_beta_alpha` split by rows at load (`qwen4exp.fused`); its own MTP block (`blk.<n_layers>`)
  is skipped. Fits a 16 GB card at 16k context: UD-IQ2_XXS and UD-IQ2_S (trunk 11 / 14 GB).
- Decode is kernel-time and dispatch bound: a kernel that replaces ONE dispatch loses to MLX's qmv; rows per simdgroup
  is an occupancy decision (sweep in situ). Meters: `tests/fwd_ubench.sh`, `MLX_SERVE_DIAG=step-trace`.

- `moe_affine4` uses `ROWS=2, SGS=4` (`decode`), `KL=8` sub-simdgroup downred for odd-512 `128 | I` (`I=640`), and multi-row `decodeRows`/`decodeFused` (`1..8` rows with mixed-width fused gated shared expert, non-NAX only to preserve `applegpu_g17d` proof tapes); Gate 5 M1/M2 limit for `gateup` is 576 threads.
- Non-NAX HC prefill uses single-pass batched 4-stream `hc_prefill_norm` (M1/M2 limit 768 threads -> `hc <= 4, H <= 3072`) and `hc_prefill_upmix_simd` (`BM=16, BN=32, sigtab`, all 6 affine widths); non-NAX sorted MoE keeps `BM=8` (`MAX_TM=1`) at `<= 2` routes/expert and uses `WK=1 WM=2` `rows_fused_dn` on dense odd-512 `K`.
- Wide batched groups (`N >= 64..512`) chunk axis-0 concats (`<= 64`) and layer evals in both `ssm/group.zig` (run-coalesced repack + bounded one-shot `pool.Cap.raise` past 8 GB SSM, restored unconditionally in `clear()`) and `group_kv_qsa.zig` (RAM-scaled `deadGapCapBytes` + per-member fallback on batched flush eval); `effectiveBatchedLadder` caps stride at 2 for `batch >= 256`.
- Past QSA budget (`kv > budget + ratio - 1`): batched S=1 decode runs `qsaMaskBatchedSparse` (24-slot SIMD `qsa_score_slots`, eliminating the f32 score bank on non-NAX) into `ctx.qsa_batched_blocks` and chunks 12-slot dense bf16 `msv_attn_qsa256_dsplit_slots` (`qsaAttnNSplitFor`: 16/8/4 splits; M1/M2 limit 448 threads); `qsaAppendKeys` slides in a `2 * QSA_RING_ROWS` buffer with `qsaResliceToKeep` preserving `old_start`; sparse-attention MTP stays on `.accept` past 8k (`mtpDepthPolicyForModel`).
- MTP specifics: the head projects only the consumed row (`Qwen4MtpProject`) and rides the slot's M-RoPE table on image turns; the grouped-expert NAX tile is a LOSS; solo greedy rounds pad the head history and pre-draft lazily, lagging one round at auto depth BY DESIGN.

## Nulls (measured, reverted)

One-expert gather kernels for the shared expert, tail ops folded into down+reduce, the uv hc kernel at one row,
grouped MTP rounds (#685: win only at 4 streams code), `mlx_depends` ordering of the q projection, top-k inside gate+up.
