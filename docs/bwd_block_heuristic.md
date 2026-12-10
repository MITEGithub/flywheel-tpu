# Softmax backward block heuristic

The production entry point is `choose_bwd_config` in `flywheel_tpu/softmax_attention/bwd_block_heuristic.py`. Dispatch is `dispatch.py`. It returns None when no config is legal, and the caller keeps its previous selection.

Short sequences (length 512 or 1024) use one folded block over the whole sequence, a kv compute tile of 256, and `head_fold` 8 when the head count divides by 8, otherwise 4. Long sequences (length at least 2048) rank block size over 1024 and 2048, and the block must divide the sequence length. `head_fold` is 1 and there are two stages. For `head_dim` at most 128 the kv compute tile is 256. For `head_dim` 256 it is 1024 or 512 depending on the block size.

The cost terms are `compute`, `compute_underfill`, `compute_overflow`, `compute_d64_overflow`, `vector`, `mask`, `dma`, `steps`, and `tiles`. The first four price the matmul: a full score tile, a tile smaller than the standard score tile, a tile larger than it, and the d64 overflow. `vector` is the exp and normalization, `mask` is the causal mask, `dma` is traffic, and `steps` / `tiles` are schedule steps.

Held-out (15 shapes): mean 0.11%, max 0.80%.
