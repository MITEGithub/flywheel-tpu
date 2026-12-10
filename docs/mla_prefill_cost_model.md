# MLA prefill block cost model

`default_mla_prefill_config` chooses `(block_q, block_kv, row_groups)` for one prefill call with this model. TPU v6e with a bfloat16 cache is enabled. A chip or dtype with no constants falls back to the old `max_seqlen` rule (one warning, and no warning when `CALIBRATION` is empty).

## Terms

- `block_q`: how many query tokens one q block covers. The kernel loops over q blocks.
- `block_kv`: how many key/value columns one KV item covers. The kernel then loops over items.
- `row_groups`: how many parallel groups the `block_q * H` rows of a q block are split into. H is the head count (32 here).
- `group_rows`: the row count of one group, `group_rows = (block_q / row_groups) * H`. The same `group_rows` can come from different `(block_q, row_groups)`. The model uses only its measured efficiency factor.
- VMEM: the TPU's on-chip vector memory. The KV ring, query staging, state, and score buffers of a config must fit in the budget (0.75 of the VMEM limit). A config that does not fit is not a candidate.
- Regret: the selected config's measured time divided by the fastest measured config on that workload, minus 1. The bar is that every validation group's regret is at most 2%.

## Formula

A call's static shape gives batch B, total query tokens T, longest chunk Qmax, longest context Kmax, page size, and capacity. The model expands that into (q, n) samples with the length prior (next section), then computes the expected time of each candidate:

    C(config) = p(block_q) * h(group_rows) * e(block_kv) * W
              + c_blocks * blocks + c_rows * rows
              + c_qcopy * q_tokens + c_item_rows * item_rows

- W = sum of block_q * H * cols, where cols is the number of key columns the kernel actually computes.
- blocks = sum of ceil(q / block_q), the number of q blocks in one call.
- rows = sum of block_q, and q_tokens = sum of q_count * H.
- item_rows = sum of m * block_q * H, where m is the item count of one q block.
- p, h, and e are measured efficiency factors, with p(128) = 1 and h(256) = 1. e is the cost of one score element (one query times one head times one key column). W already multiplies in block_q, H, and the column count.

The factors are separate because, on v6e, they can be measured separately: changing only the width, or only the row group, still changes time when the column count does not.

Item j of one q block covers this key range:

    F = n - q + j * block_q
    E = F + q_count
    m = max(ceil(E / block_kv), 1)

The first m - 1 items are full blocks and count block_kv columns. The last item takes the live-tile path only when block_kv is a multiple of 256 and greater than 256, and then counts 256 * ceil(span / 256) columns, with span = E - (m - 1) * block_kv. Otherwise it still counts a full block. When block_kv is a multiple of 256, this is the same as the whole q block counting 256 * ceil(E / 256) columns, so moving among the large candidate blocks (all multiples of 256) does not change W. It changes only the item count and the fixed cost of each item. Those two terms are how the model separates 512, 768, and 1024.

## Length prior

The prior is MLA decode's `WORKLOAD_PRIOR`: 12 components = 3 scales times 4 shapes (uniform / spiky / longtail / pareto), and each component uses 8 equal-mass quantiles. One call solves for a single scale s by 80 bisection steps so that

    E[min(s * w, Qmax)] = T / B

and then

    q = min(s * w, Qmax)
    n = min(s * w, Kmax, capacity), with n >= q

The sample weights sum to 1, and the result is deterministic. When the mean chunk is shorter than Qmax this mixes full prompts with requests that only received part of a chunk. When every request is a full chunk, context length extends out to Kmax. The prior is a deployment assumption, not a fitted parameter. Replace `WORKLOAD_PRIOR` when a real traffic distribution is available, rather than tuning the weights on the validation set.

## Legal candidates and pruning

- `block_kv` is page-aligned: `block_kv % page == 0` or `page % block_kv == 0`, and it does not exceed `min(2048, next_pow2(min(Kmax, capacity)))`. Page size only changes which blocks are legal.
- Only blocks listed in the constant table (128..2048, step 128) are candidates. An unmeasured block is not a candidate.
- Widths are 32 / 64 / 96 / 128 / 192 / 256. When `block_kv` is at least 1024, only 128 and 256 remain.
- Width caps: `block_q = 256` only up to `block_kv = 512`, and `block_q = 192` only up to 640.
- Row groups are 64 / 128 / 256 / 512 / 1024. Each `(block_q, block_kv)` is filtered by the VMEM budget, then only the feasible group with the smallest efficiency factor is kept. 256 is feasible on the whole pruned lattice and has the smallest factor (h(256) = 1), so the pick is always `group_rows = 256`. A larger group is used only when 256 does not fit.
- The cheapest config wins. A tie takes the longer `block_kv`, then the wider `block_q`.
- Width is also limited by `next_pow2(Qmax)`: a short-chunk batch is not priced for a q block it cannot fill.

## Calibrated constants (TPU v6e, bfloat16)

e(block_kv), in units of 1e-9 ms per score element:

| K | 128 | 256 | 384 | 512 | 640 | 768 | 896 | 1024 | 1152 | 1280 | 1408 | 1536 | 1664 | 1792 | 1920 | 2048 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e | 0 | 0.182 | 1.668 | 1.430 | 2.205 | 1.778 | 2.356 | 2.075 | 2.451 | 2.856 | 2.544 | 6.731 | 5.919 | 6.520 | 5.930 | 5.948 |

The maximum `block_kv` is 2048. The linear terms, e, and p are fit on cells with `group_rows = 256`. h(256) = 1 and p(128) = 1.

## Validation

Four workloads disjoint from calibration. The oracle is the fastest measured legal cell of that workload:

| workload | page | batch | pick | regret |
|---|---|---|---|---|
| v_uniform2k_p128 | 128 | 8 | bq128/K768/rg16 | 0.74% |
| v_spiky16k_p1024 | 1024 | 4 | bq128/K1024/rg16 | 0.00% |
| v_longtail32k_p512 | 512 | 2 | bq128/K1024/rg16 | 0.00% |
| v_pareto8k_p512 | 512 | 4 | bq128/K1024/rg16 | 0.00% |

Mean 0.19%, max 0.74%. `CALIBRATION["TPU v6e"]["bfloat16"]` holds the constants above, and the default path uses them. A chip or dtype with no constants still uses the old rule.
