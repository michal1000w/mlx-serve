# glm5_next plugin

Owns `glm5_next`, `glm5_next_text` (GLM-5.3-Flash: mlx-community, NVIDIA ModelOpt FP4 and streaming packs). It and
Ling 3.0 (`plugins/bailing_hybrid`) run on the KDA-hybrid base, `sdk/bases/kda_hybrid/` (the kit's
`kit.bases.kda_hybrid`): the family config and readers (`config.zig`), the trunk (`trunk.zig`), the KDA layer
(`kda.zig`), slot access (`slots.zig`), the table glue (`host.zig`), the MoE layers (`moe.zig`) and the fixture writer
(`fixture.zig`). Below, those six file names are the base's.

- Parse: this plugin's `config.zig` (MLX-free) claims GLM packs and reads every key the engine's GLM arm reads into
  the family's `Config`; `model_config.zig` maps it to the engine's `ModelConfig` field for field
  (`expectEngineParse`: equal on the two GLM fixtures, a flat pack, the refusals, and the file parse with processor
  + generation config). Refuses: a streaming pack without its `experts.bin`, `qk_rope_head_dim`, EXL3
  experts (`expert_quant`), any Gemma/BERT/sliding key (`foreign_keys`).
- Streaming pack (`Config.streamed_bank`): its claiming outside quant plugin runs the projections it stores and the
  head's experts (`sdk/quant/outside_model.zig`); its bank opens per phase (`Budget.fit`: `stream_room`, `decodeRoom()`,
  the pack's fit for this server's key, `bank-fit/<id>.json`, on its ceiling), binds each routed layer
  (`moe.bindRouted`), takes each forward's phase and settles after its eval. Serial decode, no images (`bankFacts`).
- Load (`trunk.zig`): reads the driver's resident source (`LoadCtx.weights`: the engine's map with the GLM
  adapter applied, `engines/mlx/load/glm_adapt.zig`) in the layout the deleted legacy load built: q|k|v and the convs joined, GLM's decode row
  group `[qkv | z | a | b]`, f32 KDA tables, DSA and MLA projections, the MoE block's weights, the `mtp.0` head.
  Quant params resolve per weight at load (`resolve`, the legacy `computeQuantParams` over known input widths).
  `Model` carries the helpers the forwards took from `Transformer` (`mm`, `rmsNorm`, `narrowAddNorm`, `embedding`,
  `lmHead`, `denseMlp`), same op order; `headMm` is `table_forward.zig`'s. The load takes `trunk.Hooks`: this plugin
  passes `fused_decode` (`moe_fused.zig`); `router` (a routed layer's
  own router) and the model's KDA stages (`KdaConsts.stages`) are for an outside plugin's own kernels.
- KDA (`kda.zig`): the per-channel-gate arms of the legacy `gatedDeltaNetProjected` on a slot's `Entry`: GLM's
  one-dispatch decode/verify (`kda_recurrence.decodeStep`), low-rank gates, the fused prework, the per-core prompt
  recurrence; Ling's softplus gate (compiled at load) and the stock vector-gate kernels.
- MoE (`moe.zig`, Ling's too, the MTP head's): the shared `sdk/bases/blocks/moe.zig` block; GLM's one-kernel decode
  (`glm5.moeDecode`, affine, up to 16 rows) is the block's `fused` arm, ModelOpt's per-expert up x down scale its
  `route_scale`.
- Forward (`table_forward.zig`): the [B,S,4,D] stream through KDA / DSA sublayers inside mHC; KV and recurrent state
  only through `CacheOps` (`slots.kda` writes conv, ssm and a verify's per-row capture back); positions from
  `Forward.positions`; captures = the stream MEAN; a batched tick is one forward of up to `BATCH_ROWS_MAX` rows: the KDA and
  DSA projections run once over every row, each slot's DSA cache append by its own call; when every slot reads all its
  rows, the pooled indexer keys and the latent attention take one dispatch per 24 slots (`latentDecode`,
  `withPooledKeysSlots`: a key buffer per slot, under Metal's 31 bound buffers), and sparse slots batch 22 per launch (`sparseLatentDecodeSlots`, gather-free); the KDA step runs 9 slots a launch with pre-projected gates and zero-slice offsets (`kda_recurrence.decodeSlotsPreAgAt`, opt-in fp16 state via `MLX_SERVE_KDA_STATE_FP16=1`); mHC fuses Sinkhorn collapse+RMSNorm (`collapseNorm`); the MoE takes its fused kernel up to 16 rows and the block's
  gathered/fused kernels past it (`rows_fused` / `rows_qmv` for `<= 3`-bit);
  a joined prefill (`Forward.row_counts`) lays several slots' prompts end to end: MoE, norms and projections over
  every row, each slot's KDA and DSA over its own span. With streamed experts rows go in groups of 16 (the fused MoE's width, so a 16-row batch is the in-memory forward), each evaluated before the next fetches (its
  misses rewrite the slot rows the group's last layer reads).
- Spec: `trunk_weight` (embedding table and head, both KDA hybrids); `SpecHooks.head` = `head.zig`, the `mtp.0` layer
  read with the trunk and made resident by `load`, its block over the head's one-layer cache at the cache's OWN length (`CacheOps.len`),
  never the trunk position. DFlash: captures through `Forward.capture_layers`; `.gguf` DFlash2 drafters load natively onto MLX (3D `base_kernel` reversed and normalized to BF16 so `dynConvFused` engages), large DFlash2 sidecars (`hidden >= 4096`) and off-NAX draft-only LM heads quantize to 4-bit/gs64, and `Transformer.dflash_plain` seeds plain-step cost per model load.
- Proof (`proof_test.zig`, tiny random pack at the release's DSA geometry, `fixture.zig`): every row's logits, both
  captured layers, every KDA state and verify capture bit-equal to the deleted legacy forward's tapes
  (`fixtures/*.tape`, same-device digests) over prefill, decodes, verify windows past the indexer budget, a later
  chunk; batched rows (two row groups); a device token; media rows over two chunks; the `mtp.0` head. Served (`served_test.zig`, the driver on the legacy config via
  `both.zig`): steps, pipelined greedy, media; the head through `MtpHeadRef.plugin` incl. a pinned-depth round loop.
- Bill: `kv_per_token` (latent + indexer key and gate per DSA layer), `ssm_checkpoint` (f32). The prefill bill stays
  `bill.zig`'s `glm5PrefillMemoryNeeded` (the served config is the legacy parse, so `isGlm5()` arms still read it).
- Discovery: caps advertise what legacy discovery did (no images for a `_text` pack's vestigial tower), with two
  changes: never video (a `video_token_id` is a token the engine never reads for GLM), and a ModelOpt pack's unloaded
  row names 4 bits, as its loaded row always did (legacy discovery read only `quantization.bits`).

Served, legacy forward deleted (`engines/mlx/plugin/served.zig` `legacy_removed`: a pack the plugin declines is
refused by name). GLM-5.3 (`glm_moe_dsa`) is not served in-tree.
Batched verify rows (`batched_rows`, rows > 1) are refused by name: the engine keeps GLM's MTP rounds solo
(`mtpRoundsStaySolo`), so nothing calls it.

## Rules (from root AGENTS.md)
- A norm's epsilon sits where the REFERENCE puts it: fla's l2norm adds it to the SUM (`gdnQkNormEps`: 1e-6/dk).
- A capture gate is a promise the forward keeps: GLM taps the MEAN of its hyper-connection streams.
- A sparse target's DFlash is policy-driven (`dflash_policy.zig`).
- Generation growth is billed to the KV reserve's HEADROOM, never the auto budget (`glm5PrefillMemoryNeeded`).
- A cache row no op reads is never computed: the indexer's rows below its budget ride `mlx_depends`.
- Partials crossing threadgroups in ONE dispatch go by atomic store/load (`hcPre`).
- jinja.cpp reads `x.0` as an INTEGER index (GLM-5 tool history).
- A prefix-cache HIT is not bit-identical on a hybrid: low-margin tokens move >1 nat with chunk width (numerics).

## Known issues
- With a vocab under 16384 rows the engine's served-head readout builds a 3-bit
  draft head the legacy GLM head never built (drafts only, never output): needs a `SpecFacts` fact.
- Kernel contracts for `collapse_norm`, `pooled_slots`, `latent_decode`, `dec_score_slots`, `topk_expand_slots`, `sparse_latent_decode`, and `indexer_simd` (portable 32×32 `simdgroup_matrix` prefill indexer eliminating `[1, S, H, P]` f32 score sheets on non-NAX GPUs) live in `contract.zig`; older legacy kernels remain unregistered.
- No `[dtype-trace]` or layer-cap diagnostics on the table forward.
- The dense layer's one-row decode takes the unclamped joined SwiGLU (`Model.denseMlp`), as the legacy forward did,
  though the config declares `swiglu_limit`; wider rows clamp. Kept for bit-equality; unverified against the reference.
- Not ported (no GLM or Ling pack uses them): the ternary 2-bit arm of `qmatmul`, the RHT arms, ANE prefill.
- `vision.zig` (the tower the engine calls) and `bill.zig` (the engine's prefill bill) still import the engine's
  `ModelConfig`/`Transformer`.

## The row from the root architecture table

GLM-5.3-Flash: KDA (f32 state) + DSA (absorbed NoPE MLA, indexer past position 2051) inside mHC, 288-expert MoE.
Thinking ON. Batches decode (`forwardGlmBatchedDecode`); MTP = its `mtp.0` layer. Vision = `vision.zig`, rows spliced
at `<|image|>` on 1-D positions.
- Streaming pack (`expert_streaming`, an `experts.bin` bank): served through the outside quant plugin that claims it.
