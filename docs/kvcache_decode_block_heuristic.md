# Packed KV-cache decode block heuristic

The production heuristic is
`flywheel_tpu/softmax_attention/kvcache_decode_calibration.py`; the
measurements behind it come from
`benchmarks/softmax_attention/calibrate_kvcache_decode_config.py`.

## Problem

A paged merged-cache single-token decode (`flash_attn_with_kvcache` with a
block table and no separate value cache) builds
`flash_attn_kvcache_pallas` with a packed config
(block_kv, block_kv_compute, num_kv_stages, items_per_step) fixed at trace
time. The cache lengths are runtime data, yet the block size and the items a
step decide VMEM, SMEM and the number of steps. The analytic packed default
sizes the block from the VMEM budget alone, so it can cross the kernel's SMEM
slow regime, and at wide block tables it can exceed the hard 1 MiB SMEM limit.

The heuristic prices the reachable candidates at their prior-weighted average
time and returns the cheapest fast-regime one. Shapes it does not cover keep
the previous selection.

## Structural knobs

block_kv_compute = block_kv is structural: a packed step unrolls every
compute fragment of all its items and keeps them live for the merge. Only the
one-item kernel has the fragment pipeline. num_kv_stages = 2 is structural as well.

## Candidate lattice

A paged block is whole pages and a whole 128-lane tile, so candidates are the
page multiples of block_kv in [page_size, min(2048, capacity)] with
block_kv % 128 == 0. Only the measured domain is eligible: blocks 512 through
1280 everywhere, blocks 1408 through 2048 only at page_size ≤ 512 and
capacity ≥ 65536 (or page 1024 and block 2048), and blocks below 512 only when
no block of at least 512 fits VMEM at two items (many KV heads, for example).
Each eligible block takes the largest items_per_step in 2..8 whose exact VMEM
fits 0.8 · vmem_limit_bytes().

## Cost model

    T(B, I) = c_call + a · H_kv · d · L + c_step · S(B, I)

T is milliseconds around one jitted call. H_kv is the KV-head count and d the
head width. L is the prior-mean number of tokens the kernel stages from the
cache: each row stages its runtime length plus the appended token, rounded up
to the 8-token cache-tile granularity. A row's staged tokens sum to
ceil((len + 1) / 8) · 8 whatever the block, so the block changes only the step
count, SMEM and VMEM. S is the prior-mean step count, evaluated at the batch's
mean item count. There is no H_q term because packed decode is memory-bound:
the screening sweep measured H_q from 2 to 128 flat within 6.7%. The capacity
sizes the schedule and the block table, never T.

## Length prior

`WORKLOAD_PRIOR` has 12 bases: length scales 512, 2048 and 8192 with weights
0.40, 0.45 and 0.15, crossed with four shapes (log-normal cv 0.5 at 30%,
log-normal cv 1.5 at 40%, a Pareto mix at 20%, and a bimodal shape at 10%).
Each component is sampled at the midpoints of 128 equal-mass quantile bins,
clipped to [1, capacity]. A deployment can pass its own distribution; that
distribution is the length input of the model.

## SMEM cliff and budget

The packed schedule and the padded block table are flat int32 SMEM arrays.
The exact model is:

    max_items = round_up(batch · ceil(capacity / block_kv), items)
    schedule words = (5 + block_kv / page_size) · max_items
                     + max_items / items + 2 · batch + 1
    table words    = batch · round_up(ceil(capacity / page_size),
                                      block_kv / page_size)
    SMEM bytes     = 4 · (schedule + table + 2 · batch + 2 + 4)

The schedule's 2 · batch term is the write-row buffer and applies when append
is on, as it is for this decode path. Outside the schedule, 2 · batch + 2
words are cache_seqlens and cache_batch_idx (a batch each), num_active and
v_scale, and 4 more words hold the pending state.
`kernels/decode.py:kvcache_smem_bytes` implements this model.

Measured cliff: every cell at or below 0.5820 of the 1 MiB limit ran in the
fast regime, and the first clearly slow cell measured 0.5994 and was 1.755×
slower. The heuristic's budget is 0.59 MiB = 618,659 bytes.

## Constants

The table is keyed by `get_device_name()` and `jnp.dtype(dtype).name`.

| chip | dtype | a (ms per H_kv · d · staged token) | c_step (ms) | c_call (ms) |
|------|-------|-----------------------------------|-------------|-------------|
| TPU v6 | bfloat16 | 3.6091210250889426e-09 | 8.302076198851156e-05 | 5.135447654843104e-03 |

The fit uses 281 fast-regime packed cells across 6 shapes, pages 128 through
1024 and capacities 8192 through 131072: R² = 0.99912, MAPE = 1.468%. Per-page
overrides were unnecessary and are not part of the model. An unknown chip or
dtype looks the table up as empty and keeps the previous selection.

## Held-out validation

16 workloads: four (shape, page, capacity) settings crossed with uniform,
spiky, long-tail and Pareto lengths. Against the measured oracle on the same
lattice:

| selector | mean regret | max regret |
|----------|-------------|------------|
| heuristic | 0.31% | 0.58% |

## Fallbacks

- No constants for (chip, cache dtype): return None, so the caller keeps the
  tuned entry, then the packed default, then the analytic default.
- At least one candidate within the 0.59 MiB budget: the cheapest by T,
  preferring the longer block on an exact tie.
- None within the budget but some under the hard 1 MiB limit: the
  smallest-SMEM candidate, with one warning per (chip, cache dtype).
- None under the hard limit: return None and keep the previous selection.
