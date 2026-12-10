# Softmax forward block heuristic (ragged batch)

The equal-length forward is [fwd_block_heuristic.md](fwd_block_heuristic.md). This note is a batch whose sequences have different lengths.

The production entry point is `choose_fwd_varlen_block_config` in the same module, `flywheel_tpu/softmax_attention/fwd_block_heuristic.py`. Compile time cannot see the per-sequence lengths, so production prices the shared length prior at the batch mean. It returns None outside the domain or when that chip has no constants.

The domain requires all of the following: a causal mask, equal q and kv head widths in {64, 128, 256}, query heads an integer multiple of kv heads, 4 to 64 sequences, mean length 512 to 8192, max sequence length at most 131072, and padded total tokens from 512 to 131072. The filled table is TPU v6e / bfloat16.

The cost is eight terms. The prices currently filled in are:

| term | price |
|---|---|
| const | 0 |
| program | 0.5337237731002588 |
| tiles | 0.1899931165054744 |
| q_dma | 0 |
| kv_dma | 0 |
| mma | 0.35289798493169877 |
| pad | 0 |
| processed | 942.1730435890811 |
