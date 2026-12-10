"""Calibrated block heuristics for single-token KV-cache decode.

A packed paged merged-cache decode build fixes (block_kv, num_kv_stages,
items_per_step) at trace time, but its cache lengths are runtime data. The
heuristic prices each candidate at the prior-weighted average time over a
workload prior and returns the cheapest, after pruning the candidates the
kernel cannot run well.

The model, in milliseconds of wall clock around one jitted call:

    T(B, I) = c_call + a · H_kv · d · L + c_step · S

L is the prior-mean number of tokens the kernel stages from the cache, over
the batch's rows and rounded to the cache-tile granularity; S is the
prior-mean step count. Both read runtime lengths: capacity only sizes the
schedule and the block table, never the step count. There is no H_q term
because packed decode is memory-bound (the screening sweep measured H_q from
2 to 128 flat within 6.7%).

Two knobs are structural rather than tuned. block_kv_compute = block_kv
because a packed step unrolls every compute fragment of all its items and
keeps their values live for the merge; the one-item kernel is the one with
the fragment pipeline. num_kv_stages = 2 because a third stage never won by
more than 0.33% in the screening sweep.

The packed schedule and the padded paged block table are one flat int32 SMEM
array each. Past about 0.60 MiB of SMEM the compiled step runs in a slow
regime (a 0.5994 cell was 1.755x slow), so candidates above a 0.59 MiB budget
are rejected. If none meets the budget, the smallest-SMEM candidate under the
hard 1 MiB limit is used with one warning; if none is under the limit, the
caller keeps its analytic default.

A contiguous K/V pair (merged_cache=False, page_size=None) is a separate
schedule with its own calibration. Its build fixes (block_kv,
block_kv_compute, num_kv_stages) and runs one item per step. For one batch
row of total length T the kernel runs ceil(T / B) items; every item but the
row's last is a full block, whose fragments run in one straight-line
pipeline, while the last is partial and runs its live fragments in a dynamic
loop. The prior-mean selection cost is therefore

    cost(B, C) = c_item · E[items] + c_full · E[full fragments]
                 + c_partial · E[partial fragments]
                 + c_key · H_q · d · E[C · fragments]

with the expectations over the length prior. C · fragments is exactly the
computed key-row count because C divides B. The cache load and the dispatch
floor are the same for every candidate, so a ranking does not need them: the
model is a selection cost, not a wall-time prediction. num_kv_stages = 2 for
the contiguous pair too. Its SMEM budget is measured on the contiguous
schedule, not inherited from the packed one. Every VMEM-legal block is a
candidate: the old "largest block per compute block" pruning lost at short
and spiky lengths and was falsified by the H2-H8 held-out.

The prior and the candidate domain come from the calibration in
benchmarks/softmax_attention/calibrate_kvcache_decode_config.py. The prior is
the project's shared one (flywheel_tpu/length_prior.py), imported below rather
than copied.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import warnings

import jax.numpy as jnp
from jax.typing import DTypeLike

from flywheel_tpu.core.tpu import NUM_SUBLANES
from flywheel_tpu.length_prior import (
    WORKLOAD_PRIOR,
    LengthBase,
    LengthComponent,
    component_quantiles,
)
from flywheel_tpu.softmax_attention.config import (
    KVCacheConfig,
    vmem_limit_bytes,
)
from flywheel_tpu.softmax_attention.kernels.decode import (
    kvcache_config_vmem_bytes,
    kvcache_smem_bytes,
)
from flywheel_tpu.softmax_attention.kv_layout import MIN_BLOCK_KV


# --------------------------------------------------------------------------
# Kernel facts and the measured candidate domain
# --------------------------------------------------------------------------

# The bf16 token-major merged cache stages whole 8-row tiles
# (DecodeTraits.cache_tile_rows is NUM_SUBLANES when not head-major).
CACHE_TILE_ROWS = NUM_SUBLANES
# The packed step's fixed knobs; see the module docstring.
NUM_KV_STAGES = 2
MAX_ITEMS_PER_STEP = 8
# The measured SMEM budget and hard limit. The budget keeps a margin below the
# cliff: fast cells reached 0.5820 of the limit, and a 0.5994 cell was 1.755x
# slow. Do not raise it without new measurements.
SMEM_BUDGET_FRACTION = 0.59
SMEM_LIMIT_BYTES = 1024 * 1024
# The measured candidate domain. Every measured block from 512 through 1280
# was within 1.0% of its group's best; smaller blocks lost up to 60% and enter
# only when VMEM forces them. Blocks from 1408 to 2048 paid only at a wide
# table (capacity >= 65536) on pages 128..512, or as page 1024's block 2048.
MIN_MEASURED_BLOCK_KV = 512
MAX_NARROW_BLOCK_KV = 1280
WIDE_BLOCK_KV = 1408
LARGE_CAPACITY = 65536
MAX_BLOCK_KV = 2048


def legal_block_kv(page_size: int, max_block_kv: int) -> tuple[int, ...]:
    """Every block_kv a paged packed decode accepts up to max_block_kv.

    A paged block is whole pages and a whole 128-lane tile, so the lattice is
    the page multiples that are 128-aligned. A page past max_block_kv leaves
    the lattice empty; the caller's feasibility filters decide what to do.
    """
    if page_size <= 0:
        raise ValueError(f"page_size must be positive; got {page_size}.")
    return tuple(
        block
        for block in range(page_size, max_block_kv + 1, page_size)
        if block % MIN_BLOCK_KV == 0
    )


def in_measured_domain(
    block_kv: int, *, page_size: int, capacity: int
) -> bool:
    """Whether the calibration covers block_kv at this page and capacity.

    A page and capacity outside these rules keeps the caller's analytic
    default instead of extrapolating the measurements.
    """
    if MIN_MEASURED_BLOCK_KV <= block_kv <= MAX_NARROW_BLOCK_KV:
        return True
    if page_size <= 512 and capacity >= LARGE_CAPACITY:
        return block_kv >= WIDE_BLOCK_KV
    return page_size == 1024 and block_kv == MAX_BLOCK_KV


def max_fit_items(
    block_kv: int,
    *,
    num_query_heads: int,
    num_kv_heads: int,
    head_dim: int,
    kv_itemsize: int,
    batch: int,
    constants: KvcacheDecodeCostConstants,
) -> int | None:
    """Largest items_per_step in 2..8 whose exact VMEM fits the budget."""
    budget = constants.vmem_fraction * vmem_limit_bytes()
    for items_per_step in range(MAX_ITEMS_PER_STEP, 1, -1):
        required = kvcache_config_vmem_bytes(
            block_kv,
            block_kv,
            NUM_KV_STAGES,
            items_per_step,
            num_query_heads=num_query_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            kv_itemsize=kv_itemsize,
            batch=batch,
        )
        if required <= budget:
            return items_per_step
    return None


def candidate_configs(
    *,
    batch: int,
    page_size: int,
    capacity: int,
    num_query_heads: int,
    num_kv_heads: int,
    head_dim: int,
    kv_itemsize: int,
    constants: KvcacheDecodeCostConstants,
) -> tuple[tuple[int, int], ...]:
    """The VMEM-legal (block, items per step) candidates, in domain.

    Each block takes the largest items_per_step that fits VMEM. Blocks below
    512 enter only when no measured block does: at many KV heads a 512-token
    block at two items exceeds the VMEM budget while smaller blocks still
    fit, and the kernel still needs a packed config. Every candidate here has
    pages_per_item = block_kv // page_size and at least two items, so its
    SMEM is exact.
    """
    general = []
    small = []
    for block_kv in legal_block_kv(
        page_size, min(constants.max_block_kv, capacity)
    ):
        items_per_step = max_fit_items(
            block_kv,
            num_query_heads=num_query_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            kv_itemsize=kv_itemsize,
            batch=batch,
            constants=constants,
        )
        if items_per_step is None:
            continue
        if block_kv < MIN_MEASURED_BLOCK_KV:
            small.append((block_kv, items_per_step))
        elif in_measured_domain(
            block_kv, page_size=page_size, capacity=capacity
        ):
            general.append((block_kv, items_per_step))
    return tuple(general if general else small)


# --------------------------------------------------------------------------
# Cost constants and model
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class KvcacheDecodeCostConstants:
    """The chip's fitted call, load and step costs, in milliseconds.

    a is the cost of one (KV head · head_dim · staged token); c_step and
    c_call are the per-step and per-call fixed costs. max_block_kv bounds the
    measured lattice, and the two fractions are the VMEM budget and the SMEM
    budget's share of the hard limit.
    """

    a: float
    c_step: float
    c_call: float
    max_block_kv: int = MAX_BLOCK_KV
    vmem_fraction: float = 0.8
    smem_budget_fraction: float = SMEM_BUDGET_FRACTION
    calibrated_on: str = ""


# Fitted on 281 fast-regime packed cells across 6 shapes, pages 128..1024 and
# capacities 8192..131072: R^2 0.99912, MAPE 1.468%. The held-out validation
# (16 workloads) put the heuristic 0.31% behind the measured best on average
# and 0.58% at worst; the analytic default was 18.18% and 69.91%. Per-page
# overrides were unnecessary and are not part of the model.
# heuristic-tool:begin kvcache TPU v6 bfloat16
CALIBRATION: dict[str, dict[str, KvcacheDecodeCostConstants]] = {
    "TPU v6": {
        "bfloat16": KvcacheDecodeCostConstants(
            a=3.6091210250889426e-09,
            c_step=8.302076198851156e-05,
            c_call=5.135447654843104e-03,
            calibrated_on=(
                "TPU v6e bfloat16, packed paged merged-cache decode,"
                " 2026-11-22"
            ),
        ),
    },
}
# heuristic-tool:end kvcache TPU v6 bfloat16


def get_kvcache_decode_cost_constants(
    device_name: str, cache_dtype: str
) -> KvcacheDecodeCostConstants | None:
    """The calibrated constants for (chip, cache dtype), or None.

    None means the analytic default applies unchanged; no warning is issued,
    because an uncalibrated chip or dtype is the feature's dormant state.
    """
    return CALIBRATION.get(device_name, {}).get(cache_dtype)


def _prior_component_means(
    block_kv: int,
    *,
    batch: int,
    capacity: int,
    bases: tuple[LengthBase, ...],
    quantile_count: int,
    cache_tile_rows: int,
    append: bool,
    compute_block: int | None,
) -> tuple[tuple[float, float, float, float], ...]:
    """Per-base prior means of (weight, staged tokens, items, fragments).

    A row stages its total length rounded up to the cache-tile granularity and
    splits it into ceil(total length / block_kv) items. With a compute block,
    each item is processed in ceil(item length / compute_block) fragments,
    which since compute_block divides block_kv is exactly
    ceil(total length / compute_block) per row. Fragments are zero when no
    compute block is given.
    """
    means = []
    for base in bases:
        base_load = 0.0
        base_items = 0.0
        base_fragments = 0.0
        for component in base.components:
            lengths = component.quantiles(
                capacity=capacity, count=quantile_count
            )
            total_lengths = [
                length + (1.0 if append else 0.0) for length in lengths
            ]
            base_load += component.weight * sum(
                math.ceil(length / cache_tile_rows) * cache_tile_rows
                for length in total_lengths
            ) / quantile_count
            base_items += component.weight * sum(
                math.ceil(length / block_kv) for length in total_lengths
            ) / quantile_count
            if compute_block is not None:
                base_fragments += component.weight * sum(
                    math.ceil(length / compute_block)
                    for length in total_lengths
                ) / quantile_count
        means.append(
            (
                base.weight,
                base.weight * batch * base_load,
                batch * base_items,
                base.weight * batch * base_fragments,
            )
        )
    return tuple(means)


def prior_load_and_steps(
    block_kv: int,
    items_per_step: int,
    *,
    batch: int,
    capacity: int,
    bases: tuple[LengthBase, ...] = WORKLOAD_PRIOR,
    quantile_count: int = 128,
    cache_tile_rows: int = CACHE_TILE_ROWS,
    append: bool = True,
) -> tuple[float, float]:
    """Prior-mean (staged tokens, steps) of one call.

    A row stages its cache length plus the appended token, rounded up to the
    kernel's cache-tile granularity. A step holds items_per_step items, and
    the step count is evaluated at the batch's mean item count, batch *
    E[ceil(total length / block_kv)], as the MLA calibration does: the mean
    of ceil(items / items_per_step) is within one step of that at these item
    counts.
    """
    means = _prior_component_means(
        block_kv,
        batch=batch,
        capacity=capacity,
        bases=bases,
        quantile_count=quantile_count,
        cache_tile_rows=cache_tile_rows,
        append=append,
        compute_block=None,
    )
    load = sum(base_load for _, base_load, _, _ in means)
    steps = sum(
        weight * max(1, math.ceil(items / items_per_step))
        for weight, _, items, _ in means
    )
    return load, steps


@functools.lru_cache(maxsize=32)
def _prior_samples(
    capacity: int, quantile_count: int, bases: tuple[LengthBase, ...]
) -> tuple[tuple[float, float], ...]:
    """Every (traffic share, length) draw of the prior at one capacity.

    The flat tuple lets a chooser score many (block, compute) candidates
    without recomputing the prior's quantiles for each one. The bases are
    frozen dataclasses, so the cache key is hashable.
    """
    samples = []
    for base in bases:
        for component in base.components:
            share = base.weight * component.weight / quantile_count
            for length in component.quantiles(
                capacity=capacity, count=quantile_count
            ):
                samples.append((share, length))
    return tuple(samples)


def config_cost(
    block_kv: int,
    items_per_step: int,
    *,
    batch: int,
    capacity: int,
    num_kv_heads: int,
    head_dim: int,
    constants: KvcacheDecodeCostConstants,
    bases: tuple[LengthBase, ...] = WORKLOAD_PRIOR,
) -> float:
    """The prior-weighted time of one (block, items per step), in ms."""
    load, steps = prior_load_and_steps(
        block_kv,
        items_per_step,
        batch=batch,
        capacity=capacity,
        bases=bases,
    )
    return (
        constants.c_call
        + constants.a * num_kv_heads * head_dim * load
        + constants.c_step * steps
    )


_WARNED: set[tuple[str, str, str]] = set()


def _warn_smem_fallback(
    chip: str, cache_dtype: str, budget_bytes: int, *, schedule: str = "packed"
) -> None:
    key = (chip, cache_dtype, schedule)
    if key in _WARNED:
        return
    _WARNED.add(key)
    warnings.warn(
        f"{schedule} KV-cache decode on {chip} / {cache_dtype} has no"
        f" calibrated candidate under its {budget_bytes}-byte SMEM budget;"
        " using the smallest-SMEM candidate under the hard"
        f" {SMEM_LIMIT_BYTES}-byte limit, which may run in the slow regime.",
        stacklevel=3,
    )


def choose_packed_kvcache_config(
    *,
    batch: int,
    page_size: int,
    capacity: int,
    num_query_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: DTypeLike,
    append: bool,
    device_name: str,
    constants: KvcacheDecodeCostConstants | None = None,
    prior: tuple[LengthBase, ...] = WORKLOAD_PRIOR,
) -> KVCacheConfig | None:
    """The calibrated packed (block_kv, block_kv, 2, items_per_step), or None.

    None tells the caller to keep its analytic default: no constants exist
    for (device_name, cache dtype), the batch has no packed step, or every
    VMEM-legal candidate exceeds the 1 MiB SMEM limit. A candidate over the
    measured SMEM budget but under the limit is used only when no candidate
    meets the budget, with one warning.

    batch, page_size, capacity, the head counts, the cache dtype and append
    are the build's; constants overrides the table entry for a trial fit;
    prior is the length distribution to average over.
    """
    if batch < 2:
        return None
    cache_dtype = jnp.dtype(dtype).name
    if constants is None:
        constants = get_kvcache_decode_cost_constants(device_name, cache_dtype)
    if constants is None:
        return None
    candidates = candidate_configs(
        batch=batch,
        page_size=page_size,
        capacity=capacity,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_itemsize=jnp.dtype(dtype).itemsize,
        constants=constants,
    )
    if not candidates:
        return None
    smem_bytes = {
        candidate: kvcache_smem_bytes(
            candidate[0],
            candidate[1],
            batch=batch,
            capacity=capacity,
            page_size=page_size,
            append=append,
        )
        for candidate in candidates
    }
    budget_bytes = int(constants.smem_budget_fraction * SMEM_LIMIT_BYTES)
    fast = [
        candidate
        for candidate in candidates
        if smem_bytes[candidate] <= budget_bytes
    ]
    if fast:

        def cost(candidate: tuple[int, int]) -> float:
            return config_cost(
                candidate[0],
                candidate[1],
                batch=batch,
                capacity=capacity,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                constants=constants,
                bases=prior,
            )

        block_kv, items_per_step = min(
            fast, key=lambda candidate: (cost(candidate), -candidate[0])
        )
    else:
        feasible = [
            candidate
            for candidate in candidates
            if smem_bytes[candidate] <= SMEM_LIMIT_BYTES
        ]
        if not feasible:
            return None
        block_kv, items_per_step = min(
            feasible,
            key=lambda candidate: (smem_bytes[candidate], -candidate[0]),
        )
        _warn_smem_fallback(device_name, cache_dtype, budget_bytes)
    return (block_kv, block_kv, NUM_KV_STAGES, items_per_step)


# --------------------------------------------------------------------------
# Contiguous K/V pair decode
# --------------------------------------------------------------------------

# The contiguous pair's measured domain. It spans the screening cells and the
# held-out validation; a build outside it keeps the tuned table or the
# analytic default instead of extrapolating. The SMEM budget and the largest
# block come from the contiguous screening, not the packed ones.
CONTIGUOUS_MIN_CAPACITY = 2048
CONTIGUOUS_MAX_CAPACITY = 32768
CONTIGUOUS_MAX_BATCH = 512
CONTIGUOUS_HEAD_DIMS = (128, 256)
CONTIGUOUS_MIN_KV_HEADS = 2
CONTIGUOUS_MAX_KV_HEADS = 16
CONTIGUOUS_MAX_QUERY_HEADS = 32
CONTIGUOUS_MAX_BLOCK_KV = 2048
CONTIGUOUS_SMEM_BUDGET_FRACTION = 0.59
CONTIGUOUS_COMPUTE_BLOCKS = (128, 256, 512, 1024, 2048, 4096, 8192)


def contiguous_in_measured_domain(
    *,
    batch: int,
    capacity: int,
    num_query_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> bool:
    """Whether the contiguous calibration covers this build's shape.

    The bounds are the screening and held-out cells': capacities 2048 through
    32768, batches 2 through 512, head dimensions 128 and 256, and 2 through
    16 KV heads. Query heads may exceed KV heads (GQA), up to the measured
    maximum and as a whole multiple of them.
    """
    if not 2 <= batch <= CONTIGUOUS_MAX_BATCH:
        return False
    if not CONTIGUOUS_MIN_CAPACITY <= capacity <= CONTIGUOUS_MAX_CAPACITY:
        return False
    if capacity % MIN_BLOCK_KV:
        return False
    if head_dim not in CONTIGUOUS_HEAD_DIMS:
        return False
    if not CONTIGUOUS_MIN_KV_HEADS <= num_kv_heads <= CONTIGUOUS_MAX_KV_HEADS:
        return False
    if not num_kv_heads <= num_query_heads <= CONTIGUOUS_MAX_QUERY_HEADS:
        return False
    return num_query_heads % num_kv_heads == 0


@dataclasses.dataclass(frozen=True)
class ContiguousKvcacheCostConstants:
    """The chip's fitted contiguous decode costs, in milliseconds.

    The four fitted terms separate the costs the old three-term model could
    not: c_item prices one batch row's item (one item is one step), c_full
    one fragment of a block whose keys all lie inside the row's length (the
    kernel's straight-line path), c_partial one fragment of a row's last,
    partial block (the dynamic loop, which drains the pipeline per tile), and
    c_key one (query head · head_dim · computed key) of MXU work. The staged
    cache load and the dispatch floor are identical for every candidate of a
    build, so they do not enter a ranking. max_block_kv bounds the measured
    lattice, and the two fractions are the VMEM budget and the SMEM budget's
    share of the hard limit.

    c_occ_item and c_occ_stage price the occupancy model's two extra terms: a
    per-row item count times the VMEM occupancy fraction, and a staged-token
    count times occupancy and KV heads. Both are zero on the legacy four-term
    fit, so old callers keep their exact behaviour; a nonzero value switches
    contiguous_config_cost to the occupancy model.
    """

    c_item: float
    c_full_fragment: float
    c_partial_fragment: float
    c_key: float
    c_occ_item: float = 0.0
    c_occ_stage: float = 0.0
    max_block_kv: int = CONTIGUOUS_MAX_BLOCK_KV
    vmem_fraction: float = 0.8
    smem_budget_fraction: float = CONTIGUOUS_SMEM_BUDGET_FRACTION
    calibrated_on: str = ""

    @property
    def uses_occupancy(self) -> bool:
        """Whether the fitted constants price the VMEM-occupancy terms."""
        return self.c_occ_item != 0.0 or self.c_occ_stage != 0.0


# TPU v6 / bfloat16 occupancy constants. Held-out V1-V5, deployment prior at
# capacity: mean 0.182%, max 0.783%.
# heuristic-tool:begin kvcache-contiguous TPU v6 bfloat16
CONTIGUOUS_CALIBRATION: dict[
    str, dict[str, ContiguousKvcacheCostConstants]
] = {
    "TPU v6": {
        "bfloat16": ContiguousKvcacheCostConstants(
            c_item=7.937985788952792e-04,
            c_full_fragment=1.915372286275315e-04,
            c_partial_fragment=0.0,
            c_key=0.0,
            c_occ_item=8.608532935481383e-02,
            c_occ_stage=2.752490284025427e-07,
            calibrated_on=(
                "TPU v6e bfloat16, contiguous occupancy decode, 2026-12-04"
            ),
        ),
    },
}
# heuristic-tool:end kvcache-contiguous TPU v6 bfloat16


def get_contiguous_kvcache_cost_constants(
    device_name: str, cache_dtype: str
) -> ContiguousKvcacheCostConstants | None:
    """The contiguous constants for (chip, cache dtype), or None."""
    return CONTIGUOUS_CALIBRATION.get(device_name, {}).get(cache_dtype)


def contiguous_candidate_configs(
    *,
    batch: int,
    capacity: int,
    num_query_heads: int,
    num_kv_heads: int,
    head_dim: int,
    kv_itemsize: int,
    constants: ContiguousKvcacheCostConstants,
) -> tuple[tuple[int, int], ...]:
    """The VMEM-legal (block_kv, block_kv_compute) candidates.

    Every VMEM-legal block is kept. The old pruning ("largest legal block per
    compute block") was falsified by the H2-H8 validation: a smaller block
    changes the item count, the number of partial blocks, and the staged
    buffer footprint, and can win at short or spiky lengths. Every block is
    128-aligned and divides the capacity; every compute block is a 128-aligned
    power of two that divides the block. The kernel runs one item a step, so
    VMEM is exact at one item.
    """
    max_block = min(capacity, constants.max_block_kv)
    max_block -= max_block % MIN_BLOCK_KV
    budget = constants.vmem_fraction * vmem_limit_bytes()
    candidates = []
    for compute_block in CONTIGUOUS_COMPUTE_BLOCKS:
        if compute_block > max_block or capacity % compute_block:
            continue
        for block_kv in range(max_block, compute_block - 1, -MIN_BLOCK_KV):
            if capacity % block_kv or block_kv % compute_block:
                continue
            required = kvcache_config_vmem_bytes(
                block_kv,
                compute_block,
                NUM_KV_STAGES,
                1,
                num_query_heads=num_query_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                kv_itemsize=kv_itemsize,
                batch=batch,
            )
            if required <= budget:
                candidates.append((block_kv, compute_block))
    return tuple(candidates)


def _contiguous_row_terms(
    total_length: float, block_kv: int, compute_block: int
) -> tuple[float, float, float, float]:
    """One row's (items, full fragments, partial fragments, computed keys).

    An item is one block. A block is full when all block_kv of its keys lie
    inside the row's total length; the kernel runs its fragments in one
    straight-line pipeline. Only a row's last block is partial, and the
    kernel runs its live fragments in a dynamic loop that drains the
    pipeline per tile. Because compute_block divides block_kv, the computed
    key rows are exactly compute_block * ceil(total_length / compute_block).
    """
    items = math.ceil(total_length / block_kv)
    fragments = math.ceil(total_length / compute_block)
    remainder = total_length - (items - 1) * block_kv
    partial = math.ceil(remainder / compute_block)
    return items, fragments - partial, partial, compute_block * fragments


def prior_contiguous_feature_terms(
    block_kv: int,
    compute_block: int,
    *,
    batch: int,
    capacity: int,
    bases: tuple[LengthBase, ...] = WORKLOAD_PRIOR,
    quantile_count: int = 128,
    append: bool = True,
) -> tuple[float, float, float, float]:
    """Prior-mean (items, full fragments, partial fragments, computed keys).

    The one-item contiguous decode kernel runs one item per step and one
    fragment per pipeline pass, so these are its step and fragment counts.
    Each row's terms are linear in its length ceil functions, so the batch
    expectation is the sum of the per-draw means times batch.
    """
    items = 0.0
    full = 0.0
    partial = 0.0
    keys = 0.0
    for share, length in _prior_samples(capacity, quantile_count, bases):
        total_length = length + (1.0 if append else 0.0)
        row = _contiguous_row_terms(
            total_length, block_kv, compute_block
        )
        items += share * row[0]
        full += share * row[1]
        partial += share * row[2]
        keys += share * row[3]
    return batch * items, batch * full, batch * partial, batch * keys


def prior_contiguous_occupancy_terms(
    block_kv: int,
    compute_block: int,
    *,
    batch: int,
    capacity: int,
    num_query_heads: int,
    num_kv_heads: int,
    head_dim: int,
    kv_itemsize: int,
    bases: tuple[LengthBase, ...] = WORKLOAD_PRIOR,
    quantile_count: int = 128,
    append: bool = True,
) -> tuple[float, float, float, float]:
    """Prior-mean occupancy terms of one (block, compute), in model units.

    Returns (items, full fragments, occ_item, occ_stage). The first two are
    exactly prior_contiguous_feature_terms' first two, so the legacy and
    occupancy models agree on the item and full-fragment counts. The occupancy
    fraction is the kernel's VMEM scratch over the chip's limit; it is a
    compile-time function of the shape and the config.

        occ_item  = items · occ / batch
        occ_stage = block_kv · items · occ · num_kv_heads

    occ_item is the prior-mean per-row item count times occupancy, and
    occ_stage is the prior-mean staged-token count (block_kv per item) times
    occupancy and the KV head count. Both are zero-free for an in-domain
    build, so a nonzero fitted coefficient always contributes.
    """
    items, full, _partial, _keys = prior_contiguous_feature_terms(
        block_kv,
        compute_block,
        batch=batch,
        capacity=capacity,
        bases=bases,
        quantile_count=quantile_count,
        append=append,
    )
    occurrence = (
        kvcache_config_vmem_bytes(
            block_kv,
            compute_block,
            NUM_KV_STAGES,
            1,
            num_query_heads=num_query_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            kv_itemsize=kv_itemsize,
            batch=batch,
        )
        / vmem_limit_bytes()
    )
    return (
        items,
        full,
        items * occurrence / batch,
        block_kv * items * occurrence * num_kv_heads,
    )


def contiguous_config_cost(
    block_kv: int,
    compute_block: int,
    *,
    batch: int,
    capacity: int,
    num_query_heads: int,
    head_dim: int,
    constants: ContiguousKvcacheCostConstants,
    append: bool = True,
    bases: tuple[LengthBase, ...] = WORKLOAD_PRIOR,
    num_kv_heads: int | None = None,
    kv_itemsize: int | None = None,
) -> float:
    """The prior-weighted selection cost of one (block, compute), in ms.

    Only the candidate-dependent terms are priced: the staged cache load and
    the per-call floor are the same for every candidate of a build. The
    computed keys are compute_block * ceil(T / compute_block) exactly, because
    compute_block divides block_kv divides the capacity.

    With occupancy constants (constants.uses_occupancy) the cost adds the
    occupancy terms, which need the KV head count and the cache element size;
    both are compile-time. With the legacy constants those terms are zero and
    the result is bit-for-bit the four-term model, so old callers that omit
    num_kv_heads and kv_itemsize are unchanged.
    """
    items, full, partial, keys = prior_contiguous_feature_terms(
        block_kv,
        compute_block,
        batch=batch,
        capacity=capacity,
        bases=bases,
        append=append,
    )
    cost = (
        constants.c_item * items
        + constants.c_full_fragment * full
        + constants.c_partial_fragment * partial
        + constants.c_key * num_query_heads * head_dim * keys
    )
    if constants.uses_occupancy:
        if num_kv_heads is None or kv_itemsize is None:
            raise ValueError(
                "occupancy constants need num_kv_heads and kv_itemsize;"
                f" got {num_kv_heads=} and {kv_itemsize=}."
            )
        _, _, occ_item, occ_stage = prior_contiguous_occupancy_terms(
            block_kv,
            compute_block,
            batch=batch,
            capacity=capacity,
            num_query_heads=num_query_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            kv_itemsize=kv_itemsize,
            bases=bases,
            append=append,
        )
        cost += constants.c_occ_item * occ_item
        cost += constants.c_occ_stage * occ_stage
    return cost


def choose_contiguous_kvcache_config(
    *,
    batch: int,
    page_size: int | None,
    capacity: int,
    num_query_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: DTypeLike,
    append: bool,
    device_name: str,
    sliding_window: int | None,
    constants: ContiguousKvcacheCostConstants | None = None,
    prior: tuple[LengthBase, ...] = WORKLOAD_PRIOR,
) -> KVCacheConfig | None:
    """The calibrated contiguous (block, compute, 2), or None.

    None tells the caller to keep its tuned or analytic default: the cache is
    not a contiguous pair, the build has a sliding window or lies outside the
    measured shape domain, no constants exist for (device_name, cache dtype),
    or every VMEM-legal candidate exceeds the 1 MiB SMEM limit. A candidate
    over the measured SMEM budget but under the limit is used only when none
    meets the budget, with one warning.

    batch, page_size, capacity, the head counts, the cache dtype and append
    are the build's; sliding_window is the variant's left window bound, None
    when the build has no window; constants overrides the table entry for a
    trial fit; prior is the length distribution to average over.
    """
    if page_size is not None or sliding_window is not None:
        return None
    if not contiguous_in_measured_domain(
        batch=batch,
        capacity=capacity,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    ):
        return None
    cache_dtype = jnp.dtype(dtype).name
    if constants is None:
        constants = get_contiguous_kvcache_cost_constants(
            device_name, cache_dtype
        )
    if constants is None:
        return None
    candidates = contiguous_candidate_configs(
        batch=batch,
        capacity=capacity,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_itemsize=jnp.dtype(dtype).itemsize,
        constants=constants,
    )
    if not candidates:
        return None
    smem_bytes = {
        candidate: kvcache_smem_bytes(
            candidate[0],
            1,
            batch=batch,
            capacity=capacity,
            page_size=None,
            append=append,
        )
        for candidate in candidates
    }
    budget_bytes = int(constants.smem_budget_fraction * SMEM_LIMIT_BYTES)
    fast = [
        candidate
        for candidate in candidates
        if smem_bytes[candidate] <= budget_bytes
    ]
    if fast:

        def cost(candidate: tuple[int, int]) -> float:
            return contiguous_config_cost(
                candidate[0],
                candidate[1],
                batch=batch,
                capacity=capacity,
                num_query_heads=num_query_heads,
                head_dim=head_dim,
                constants=constants,
                append=append,
                bases=prior,
                num_kv_heads=num_kv_heads,
                kv_itemsize=jnp.dtype(dtype).itemsize,
            )

        block_kv, compute_block = min(
            fast,
            key=lambda candidate: (
                cost(candidate), -candidate[0], -candidate[1]
            ),
        )
    else:
        feasible = [
            candidate
            for candidate in candidates
            if smem_bytes[candidate] <= SMEM_LIMIT_BYTES
        ]
        if not feasible:
            return None
        block_kv, compute_block = min(
            feasible,
            key=lambda candidate: (
                smem_bytes[candidate], -candidate[0], -candidate[1]
            ),
        )
        _warn_smem_fallback(
            device_name, cache_dtype, budget_bytes, schedule="contiguous"
        )
    return (block_kv, compute_block, NUM_KV_STAGES)
