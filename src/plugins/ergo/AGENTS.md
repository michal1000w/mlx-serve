# Amazon Ergo

- For Ciru, check the safetensors index format `ciru_cvq_v23_slab128_sout_w8dense`. The config's legacy quantization label alone cannot identify the layout.
- Keep slab offsets byte-based and bounds-check before dispatch. Each 128-neuron slab has one rate. Trellis history resets at neuron boundaries. H1024 uses eight normalized blocks per hidden row.
- The router adds bias only for selecting eight experts. Normalize each expert output before the weighted sum. Preserve the FP32 residual and capture BF16 copies after zero-based blocks 1, 16, 31, 46 and 61.
- Every fourth layer uses global NoPE. The other layers use local RoPE at absolute positions with a 512-token window. Verify keeps rollback slack in the ring.
- Use the published Amazon checkpoint headers and the Transformers Ergo model as shape and arithmetic references. Shared projections use input-major storage. Ciru W8 shared scales apply to input channels, including for square matrices. Native BF16 expert weights also use input-major storage. MX experts are output-major and carry E8M0 scales.
- Exercise the Metal kernel contracts, the mixed-rate forward proof, and a real plain versus drafted greedy comparison before changing dispatch. The CVQ path keeps the full packed checkpoint in unified memory.
- A warm trunk hit without enough DSpark taps replays at most 64 cached rows and at most the remaining output budget. Larger hits stay warm and decode plain until the draft window fills.
