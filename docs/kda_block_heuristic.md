# KDA prefill block heuristic

The production entry points are `choose_kda_block_config` and `resolve_kda_block_sizes` in `flywheel_tpu/linear_attention/kda_block_heuristic.py`. `fused_conv1d_kda` uses them when the caller does not pass a block size. Only compile-time constants go in: total tokens, sequence count, head counts, head widths, convolution kernel size, and dtype. Per-sequence lengths appear only in the offline fit (`kda_varlen_offline.py`).

The two knobs are `mixed_tile_size` (rows moved by one DMA tile) and `compute_chunk_size` (math step inside a tile). Outside the measured domain, and for speculative verify or replay, the kernel keeps 128 / 64. The filled table is TPU v6 / bfloat16.

The cost is eight terms:

    cost = c_const + c_program * program + c_tiles * tiles + c_dma * dma
         + c_state * state + c_conv * conv + c_math * math + c_pad * pad

`program` counts sequences, `tiles` counts DMA tiles, `dma` / `state` / `conv` / `math` count the corresponding traffic and matmul work, and `pad` is the rows a tile reserves past the end of a sequence. Production prices the shared length prior at the batch mean. The pipeline cliff (the whole call slows once the explicit tile ring passes a threshold) is a multiplier on the total cost, not a term in the linear fit.

Equal-length held-out: 12/12 exact, mean 0%, max 0%. Ragged held-out2: 10/10 exact, mean 0%, max 0%.
