# Contiguous KV-cache decode block heuristic

The production entry point is `choose_contiguous_kvcache_config`. It takes only compile-time constants: `batch`, `capacity`, `num_query_heads`, `num_kv_heads`, `head_dim`, dtype, and device. Per-row `cache_seqlens` do not enter selection. Production prices the shared length prior at `capacity`. It returns None when `page_size` or `sliding_window` is set, or when the shape is outside the domain below, and the caller keeps its previous selection.

## Domain

- `block_kv` is a multiple of 128, divides `capacity`, and fits the VMEM budget (0.8 times the limit). Every legal B is kept.
- `block_kv_compute` is in {128, 256, 512, 1024, 2048, 4096, 8192} and divides `block_kv`.
- `num_kv_stages = 2`.
- Shapes: capacity 2048-32768, batch 2-512, head_dim in {128, 256}, kv heads 2-16, query heads at most 32 and an integer multiple of the kv heads.
- The SMEM budget is 0.59 times 1 MiB. A candidate over the budget but under the hard limit is used only when nothing better exists.

## Cost

`CONTIGUOUS_CALIBRATION` is filled for TPU v6 / bfloat16. One candidate (B, C) costs six terms, in milliseconds:

    cost = c_item * items + c_full * full + c_partial * partial
         + c_key * H_q * d * keys
         + c_occ_item * (items * occ / batch)
         + c_occ_stage * (B * items * occ * num_kv_heads)

`items` is the item count of one row. `full` and `partial` are the fragment counts of full blocks and of the tail block. `keys` is the number of key rows actually computed. Those quantities are expectations under the shared prior at capacity. `occ` is VMEM scratch divided by the VMEM limit, and it depends only on the static shape. In the filled table `c_partial` and `c_key` are 0, and the two occupancy prices are not:

| coefficient | value |
|---|---|
| c_item | 7.937985788952792e-04 |
| c_full | 1.915372286275315e-04 |
| c_partial | 0 |
| c_key | 0 |
| c_occ_item | 8.608532935481383e-02 |
| c_occ_stage | 2.752490284025427e-07 |

## Validation

Deployment held-out (V1-V5, prior at capacity, predictions frozen before measurement): mean 0.182%, max 0.783%.
