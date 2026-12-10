# Paged varlen attention block heuristic

`flash_attn_varlen_paged` chooses `(block_q, block_kv)` with a calibrated heuristic. Regret is the selected config's measured time divided by the fastest legal measured config on that shape, minus 1.

## Shape arguments (all compile-time)

`total_q`, `nseqs`, `max_seqlen_q`, `max_seqlen_k` (the caller must pass concrete integers; a tracer raises), `page_size`, `num_q_heads`, `num_kv_heads` (this sets `gqa_fold`), `head_dim`, `return_lse`, rotary dtype, kv dtype, and `has_window` (left bound only).

Per-sequence q and k lengths appear only in the offline fit (`paged_varlen_offline.py`). Production takes the expectation of the shared prior at `mean = total_q / nseqs`, and approximates k length as `k = q` (no prefix).

## Domain

The physical constraints of `resolve_paged_tiles` are kept, and the whole lattice is returned:

- `block_q` is in `FWD_BLOCKS`, and `block_q <= min(max(max_seqlen_q_bucket, 128), block_cap)`, with `block_cap = 512` when `has_window` else `2048`.
- `block_kv` is a whole number of pages, `page_size * 2^s`, and does not exceed the rounded-down `max(min(next_pow2(max_seqlen_k), block_cap), page_size)`. Blocks smaller than one full kv compute tile are dropped.
- `gqa_fold * block_q * block_kv <= MAX_PAGED_BLOCK_AREA`.
- Compute tiles stay derived: `block_kv_compute = pick_tile(FWD_KV_COMPUTE_BLOCKS, block_kv)`, and `block_q_compute = min(q_compute_cap, block_q // MIN_Q_TILES_PER_BLOCK)`.
- VMEM: `estimate_vmem_bytes(...) <= vmem_limit_bytes()`.

## Cost (7 linear terms)

For each q block j (the causal right edge `e_j` is that block's last row on the kv axis), let `visits` be the number of kv blocks the shape touches and `q_tiles = block_q / block_q_compute`:

- `const`: one per call
- `program`: `num_kv_heads * (padded_total_q // block_q + 2 * nseqs)` (grid programs)
- `kv_stage`: `visits * block_kv` (tokens staged for one whole kv block)
- `qtiles`: `visits * q_tiles` (MXU q-tile visits)
- `pad`: the sum of `(q_blocks * block_q - q_len)` plus the sum of `(kv_visits * block_kv - kv tokens covered)`
- `fragments`: `visits * q_tiles * (block_kv / block_kv_compute)` (kv operand reloads)
- `work`: `visits * block_q * block_kv` (MXU element work)

Both the fit and selection use the expectation of these terms under the shared prior. Per-sequence lengths stay in the offline module.

## Validation

Held-out (7 cells / 51 plans, disjoint from the fit): 7/7 exact, mean 0.000%, max 0.000%. Predictions were frozen before measurement.

Inside the domain, and when constants are filled, `resolve_paged_block_sizes` returns the heuristic choice. Outside the domain, or with no constants, it falls back to the analytic rule. The tool adapter is `flywheel_tpu/heuristic_tool/ops/paged.py`.
