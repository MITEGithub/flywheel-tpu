# MLA decode block cost model

`default_mla_config` chooses `(block_kv, items_per_step)` with this model. TPU v6e with a bfloat16 cache is enabled, and it takes priority over the old `tuned_configs.json` table. A chip or dtype with no constants checks that table, then falls back to the `max_seqlen` rule (with one warning).

## Formula

For a candidate (B, ips) on the call's page size:

    C(B, ips, page) = sum_i w_i * [ e(B, page) * g_i(B, page) * steps_i * ips * B
                                    + r_item * steps_i * ips
                                    + r_step(page) * steps_i ]

- i indexes one component of the length prior (12 components: 3 scales times 4 shapes), and w_i is its weight.
- steps_i = max(1, ceil(batch * E_i[ceil(w / B)] / ips)), where w is one request's length.
- e(B, page) is the per-column efficiency of a full block. r_item and r_step(page) are the fixed per-item and per-step costs. Calibration sets r_item = 0.
- g_i(B, page) is the fraction of a full block an item actually pays.

With x = the item's valid length / B:

    g(x, f) = f + (1 - f) * clamp(2x - 1, 0, 1)

f = f(B, page) is the floor fraction: an item pays f of a full block even when it holds few tokens, and the rest ramps in over the upper half of the block. f = 1 is the old model.

## Legal candidates

B is not a power of two. It is the integer lattice the kernel accepts:

- B is a multiple of 128 (`NUM_LANES`).
- B % page == 0 or page % B == 0 (the block is page-aligned, or the block is a whole fraction of a page).

The smallest legal block is B_min = 128 when page is a multiple of 128, otherwise B_min = lcm(page, 128). A page with B_min > 2048 has no candidate. Page 512 is 128/256/512/1024/1536/2048. Page 1024 is 128/256/512/1024/2048. Page 128 is all 16 multiples of 128 from 128 through 2048.

ips ranges over 1..max_items, with max_items = min(8, 16384 // B). When max_items is at least 4, candidates start at 3 and exclude 1 and 2. When max_items is below 4, 1..max_items are kept. After the VMEM and SMEM budget filter, a tie takes the longer block. When the constant table is non-empty, an unmeasured block is not a candidate.

## Length prior

The 12 components are 3 scales times 4 shapes. The scales are 512 / 2048 / 8192 with weights 0.40 / 0.45 / 0.15. The shapes and weights are the shared `WORKLOAD_PRIOR`.

## Measured constants (TPU v6e, page 128 base table)

| block | f(B, 128) | e(B, 128) |
|---|---|---|
| 128 | 0.923 | 1.000 |
| 256 | 0.882 | 0.759 |
| 384 | 0.877 | 0.702 |
| 512 | 0.809 | 0.714 |
| 640 | 0.780 | 0.701 |
| 768 | 0.731 | 0.696 |
| 896 | 0.734 | 0.695 |
| 1024 | 0.704 | 0.705 |
| 1152 | 0.693 | 0.707 |
| 1280 | 0.665 | 0.706 |
| 1408 | 0.670 | 0.709 |
| 1536 | 0.646 | 0.709 |
| 1664 | 0.647 | 0.711 |
| 1792 | 0.629 | 0.712 |
| 1920 | 0.635 | 0.714 |
| 2048 | 0.626 | 0.718 |

The page-128 step cost is r_step = 153.6. R^2 is 0.963 and MAPE is 7.9%.

Page 512 and page 1024 (the deployment pages) are calibrated on their own and stored as exact per-page overrides in `page_efficiency`, `page_floor`, and `page_r_step`. There is no interpolation. An unmeasured page falls back to the page-128 base table (`efficiency_with_source` marks it "fallback"). The measured page-to-page gaps are:

- r_step for page 128/512/1024 is 153.6 / 249.6 / 257.4.
- e(page)/e(128) is 1.05-1.14 on page 512 for blocks 256..2048, and 1.08-1.13 on page 1024 for blocks 512..2048.
- The largest floor gap is +0.070 (page 1024, block 256). Page 512 block 128 has floor 0.975, which is 0.052 above the base table.

Efficiency, floor, and step cost are overridden together per page. There is no interpolation.

## Calibration

```
PYTHONPATH=. python benchmarks/softmax_attention/calibrate_mla_decode_config.py \
    --out benchmarks/softmax_attention/results/mla_calibration_dense_p1024 \
    --page-size 1024 --floor-scan --validate
```

The same command is run with `--page-size 512` and `--page-size 128`. `--page-size` defaults to 1024 (the deployment page). `--blocks` defaults to that page's full legal lattice, and lengths snap down to a multiple of the block. `--floor-scan` measures, for each block, the fixed lengths at most B/2 and B itself, and fits f(B).

Validation is not limited to the heuristic's own candidate set. The oracle measures every legal (B, ips) cell on that page, compares the heuristic's choice with it, and reports the best, the pick, the regret, and mean/max regret for each group. The oracle includes the pruned ips 1 and 2, so the regret includes the cost of that prune.

Refit from saved measurements, without going back to the TPU:

```
PYTHONPATH=. python benchmarks/softmax_attention/refit_mla_floor.py
```

## Current state

- `CALIBRATION` holds the v4 constants for TPU v6e / bfloat16 (page-128 base table plus page 512 and 1024 overrides). The default path uses this heuristic.
- Full-lattice oracle (4 groups per page, batch 64, mean length 8192):
  - page 128: mean 0.92%, max 1.58%
  - page 512: mean 0.46%, max 0.56%
  - page 1024: mean 0.42%, max 0.61%
- Calibrated constants take priority over the old `tuned_configs.json` table. The old table is used only for a dtype or chip with no constants (for example an fp8 cache).
