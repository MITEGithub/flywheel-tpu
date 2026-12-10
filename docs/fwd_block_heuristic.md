# Softmax forward block heuristic (equal lengths)

This note is the equal-length forward only. A batch whose sequences have different lengths is [fwd_varlen_block_heuristic.md](fwd_varlen_block_heuristic.md).

The production entry point is `choose_fwd_block_config` in `flywheel_tpu/softmax_attention/fwd_block_heuristic.py`. Dispatch is `dispatch.py`. It returns None outside the measured domain or when that chip has no constants, and the caller keeps its previous block sizes. The filled table is TPU v6e / bfloat16.

The lattice is `q_block x head_fold x q_cblock x kv_cblock`, with `kv_block = q_block`. The cost is four terms:

    cost = c_program * program + c_tiles * tiles + c_q_dma * q_dma + c_mma * mma

`program` is launch and program count, `tiles` is the compute-tile count, `q_dma` is query traffic, and `mma` is the matmul work.
