# GDN prefill block heuristic

The production entry points are `choose_gdn_block_config` and `resolve_gdn_block_sizes` in `flywheel_tpu/linear_attention/gdn_block_heuristic.py`. `fused_conv1d_gdn` uses them when the caller does not pass a block size. Only compile-time constants go in: total tokens, sequence count, head counts, head widths, and convolution kernel size. Per-sequence lengths stay in `gdn_varlen_offline.py`.

The two knobs are `mixed_tile_size` and `compute_chunk_size`. The chunk is a discrete rule (64 on most shapes, 128 when the value heads are narrow). The tile is ranked by cost over 128 / 256 / 512 / 1024 and is capped at the batch mean. Outside the domain the kernel keeps 128 / 64. The filled table is TPU v6 / bfloat16.

The cost is ten terms:

    cost = c_const + c_program * program + c_step * step + c_tile * tile
         + c_dma * dma + c_halo * halo
         + c_chunk_math * chunk_math + c_state_math * state_math
         + c_conv_math * conv_math + c_pad * pad

`program` counts sequences, `step` counts compute chunks, and `tile` counts DMA tiles. `dma` is qkv, output, and state traffic. `halo` is the convolution boundary each DMA tile moves. `chunk_math`, `state_math`, and `conv_math` are the three math blocks. `pad` is the rows a tile reserves past the end of a sequence. Production prices the shared length prior at the batch mean.
