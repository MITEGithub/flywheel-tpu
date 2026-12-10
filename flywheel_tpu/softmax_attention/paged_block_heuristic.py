"""Calibrated block sizes of paged varlen attention (static inputs only).

``flash_attn_varlen_paged`` compiles one kernel per ``BlockSizes``, so its
tiles are chosen before JAX traces the call and only compile-time constants
may enter the choice: ``total_q``, ``nseqs``, ``max_seqlen_q``,
``max_seqlen_k`` (the caller must pass concrete ints), ``page_size``, the head
counts, ``head_dim``, ``has_window`` and the dtype flags.  Per-sequence
lengths and ``seqused_k`` contents are runtime arrays and are never read here.
An unknown split is priced with the shared length prior scaled to
``total_q / nseqs``; the realized split appears only in the offline module
``paged_varlen_offline`` (fit / measurement / scoring).

The lattice mirrors ``dispatch.resolve_paged_tiles`` (VMEM budget, whole-page
kv blocks, area cap, derived compute tiles) but returns every legal build
instead of the analytic target pick.  ``choose_paged_block_sizes`` prices
them with the seven fitted terms below and returns None until a calibration
is installed; callers keep the analytic rule as fallback.
"""

from __future__ import annotations

import dataclasses
import functools
import math

from flywheel_tpu.core.tiling import round_up
from flywheel_tpu.core.tpu import BF16_TILE_ROWS, NUM_LANES
from flywheel_tpu.length_prior import bases_at_mean
from flywheel_tpu.softmax_attention.config import (
    BlockSizes,
    FWD_BLOCKS,
    FWD_KV_COMPUTE_BLOCKS,
    MIN_Q_TILES_PER_BLOCK,
    next_pow2,
    pick_tile,
    vmem_limit_bytes,
)
from flywheel_tpu.softmax_attention.kernels.fwd_paged import estimate_vmem_bytes

# Note (david): copies of dispatch.py's paged constants.  Keeping them here
# lets this module stay importable from dispatch without a cycle; dispatch
# re-exports these names so there is one set of numbers.
MAX_FRAGMENT_ROWS = 1024
MAX_PAGED_BLOCK_AREA = 2048 * 1024
PAGED_MAX_BLOCK_Q = 512
PAGED_KV_PER_Q_BLOCK = 4
PAGED_MAX_BLOCK_KV = 1024
PAGED_WINDOW_BLOCK = 512

FEATURE_KEYS = (
    "const",
    "program",
    "kv_stage",
    "qtiles",
    "pad",
    "fragments",
    "work",
)


@dataclasses.dataclass(frozen=True)
class PagedBlockHeuristic:
    """Fitted prices of the seven paged cost terms."""

    device: str
    dtype: str
    const: float
    program: float
    kv_stage: float
    qtiles: float
    pad: float
    fragments: float
    work: float

    def cost(self, terms: dict[str, float]) -> float:
        return sum(getattr(self, key) * terms[key] for key in FEATURE_KEYS)


# Note (david): fitted on TPU v6e bfloat16 at the 2026-12-01 paged sweep
# (benchmarks/softmax_attention/paged_block_sweep.py, 105 points over 12
# static cells, 0.066-126 ms).  The design row is the deployment
# (shared-prior expected) feature vector, so the prices rank what production
# can actually see; per-sequence lengths never enter.  Nonnegative
# relative-error least squares, ridge 1e-8; column-scaled condition 41.2,
# absolute MAPE 37.1% (the expected work of spiky/bimodal cells is below the
# realized one by construction).  Fit regret is 1.274% mean / 10.270% max,
# LOSO 0.782% / 4.362%.  The analytic resolve_paged_tiles rule scores 5.727%
# mean / 34.497% max on the same 12 cells.  Two known residual classes:
# a spiky split of a static shape (indistinguishable from uniform on static
# inputs) choosing (2048, 1024) over (1024, 2048), and fold 8 with nseqs=1
# choosing (256, 1024) over (512, 512).  These constants are
# results/paged_heuristic/model.json.
# heuristic-tool:begin paged TPU v6 bfloat16
TPU_V6_BF16 = PagedBlockHeuristic(
    device="TPU v6",
    dtype="bfloat16",
    const=1.5539045700381503e-21,
    program=0.0005217969083099761,
    kv_stage=1.2795220344691001e-24,
    qtiles=0.0005882329775843738,
    pad=1.6294155345365984e-06,
    fragments=0.00012198975497521119,
    work=8.99406308777745e-09,
)
# heuristic-tool:end paged TPU v6 bfloat16

# Note (david): the calibrated table; clearing it puts callers back on the
# analytic rule.
HEURISTICS: dict[tuple[str, str], PagedBlockHeuristic] = {
    (TPU_V6_BF16.device, TPU_V6_BF16.dtype): TPU_V6_BF16,
}


def _q_compute_cap(gqa_fold: int) -> int:
    head_tile_rows = MAX_FRAGMENT_ROWS // gqa_fold
    return max(BF16_TILE_ROWS, 1 << (head_tile_rows.bit_length() - 1))


def q_bucket(max_seqlen_q: int, total_q: int) -> int:
    """The static q bound dispatch buckets the tile cache on."""
    return min(next_pow2(max_seqlen_q), round_up(total_q, NUM_LANES))


def kv_bucket(max_seqlen_k: int, capacity: int) -> int:
    return min(next_pow2(max_seqlen_k), capacity)


def _lattice(
    *,
    max_seqlen_q_bucket: int,
    max_seqlen_k_bucket: int,
    page_size: int,
    head_dim: int,
    return_lse: bool,
    rotary_dtype: str | None,
    gqa_fold: int,
    has_window: bool,
    kv_dtype: str,
    cap_area: bool = True,
) -> list[BlockSizes]:
    """Every build the constraints admit, before the VMEM filter."""
    block_cap = PAGED_WINDOW_BLOCK if has_window else FWD_BLOCKS[0]
    kv_block_cap = max(min(max_seqlen_k_bucket, block_cap), page_size)
    max_kv_pages = kv_block_cap // page_size
    kv_blocks = [
        page_size * (max_kv_pages >> shift)
        for shift in range(max_kv_pages.bit_length())
    ]
    min_kv_block = min(FWD_KV_COMPUTE_BLOCKS[0], kv_blocks[0])
    kv_blocks = [block_kv for block_kv in kv_blocks if block_kv >= min_kv_block]
    q_block_cap = min(max(max_seqlen_q_bucket, FWD_BLOCKS[-1]), block_cap)
    q_compute_cap = _q_compute_cap(gqa_fold)
    blocks = [
        BlockSizes(
            block_q=block_q,
            block_kv=block_kv,
            block_kv_compute=pick_tile(FWD_KV_COMPUTE_BLOCKS, block_kv),
            block_q_compute=min(
                q_compute_cap, block_q // MIN_Q_TILES_PER_BLOCK
            ),
        )
        for block_q in FWD_BLOCKS
        if block_q <= q_block_cap
        for block_kv in kv_blocks
        if not cap_area or gqa_fold * block_q * block_kv <= MAX_PAGED_BLOCK_AREA
    ]
    return blocks


def candidates(
    *,
    total_q: int,
    nseqs: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    page_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    has_window: bool = False,
    return_lse: bool = False,
    rotary_dtype: str | None = None,
    kv_dtype: str = "bfloat16",
    capacity: int | None = None,
) -> tuple[BlockSizes, ...]:
    """Legal builds for one static shape, cheapest-first is left to the caller."""
    if capacity is None:
        capacity = max(max_seqlen_k, page_size)
    gqa_fold = num_q_heads // num_kv_heads
    q_bound = q_bucket(max_seqlen_q, total_q)
    kv_bound = kv_bucket(max_seqlen_k, capacity)
    blocks = _lattice(
        max_seqlen_q_bucket=q_bound,
        max_seqlen_k_bucket=kv_bound,
        page_size=page_size,
        head_dim=head_dim,
        return_lse=return_lse,
        rotary_dtype=rotary_dtype,
        gqa_fold=gqa_fold,
        has_window=has_window,
        kv_dtype=kv_dtype,
    )
    limit = vmem_limit_bytes()
    return tuple(
        block
        for block in blocks
        if estimate_vmem_bytes(
            block,
            head_dim=head_dim,
            return_lse=return_lse,
            rotary_dtype=rotary_dtype,
            gqa_fold=gqa_fold,
            kv_dtype=kv_dtype,
        )
        <= limit
    )


# Note (david): head pairs and dims the sweep measures; widen only with data.
HEAD_PAIRS = (
    (8, 8),
    (16, 16),
    (32, 32),
    (8, 1),
    (16, 2),
    (16, 4),
    (32, 4),
    (32, 8),
)
HEAD_DIMS = (128,)
PAGE_SIZES = (128,)


def fits_domain(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    device_name: str,
    dtype: str,
) -> bool:
    if (device_name, dtype) not in HEURISTICS:
        return False
    if (num_q_heads, num_kv_heads) not in HEAD_PAIRS:
        return False
    if head_dim not in HEAD_DIMS or page_size not in PAGE_SIZES:
        return False
    return True


def _feature_terms(
    *,
    q_lengths: tuple[int, ...],
    k_lengths: tuple[int, ...],
    causal: bool,
    block: BlockSizes,
    num_kv_heads: int,
    nseqs: int,
) -> dict[str, float]:
    """Exact prices of one realized split (also the offline module's core)."""
    block_q = block.block_q
    block_kv = block.block_kv
    q_tiles = block_q // block.block_q_compute
    kv_tiles = block_kv // block.block_kv_compute
    q_blocks = 0
    visits = 0
    covered = 0
    pad = 0
    for q_len, k_len in zip(q_lengths, k_lengths):
        seq_q_blocks = max(math.ceil(q_len / block_q), 0)
        q_blocks += seq_q_blocks
        pad += seq_q_blocks * block_q - q_len
        base_pages = math.ceil(k_len / block_kv)
        for j in range(seq_q_blocks):
            # The packed q rows of one sequence start at offset 0; a causal
            # q block sees kv up to the diagonal at its last row.  Rows of a
            # sequence's q blocks are consecutive, so block j ends at
            # min((j+1)*block_q, q_len) short of k_len when k >= q.
            end = min((j + 1) * block_q, q_len) + (k_len - q_len)
            if causal:
                seen = max(min(end, k_len), 0)
                hi = math.ceil(seen / block_kv)
                visits += hi
                covered += seen
                pad += hi * block_kv - seen
            else:
                visits += base_pages
                covered += k_len
                pad += base_pages * block_kv - k_len
    padded_total = round_up(sum(q_lengths), NUM_LANES)
    program = num_kv_heads * (padded_total // block_q + 2 * nseqs)
    return {
        "const": 1.0,
        "program": float(program),
        "kv_stage": float(visits * block_kv),
        # One MXU q-tile visit is the natural unit of the tiled inner loop:
        # gains from larger q_compute tiles show up as fewer qtiles, while
        # the fragment count prices reloads of the kv operand.
        "qtiles": float(visits * q_tiles),
        "pad": float(pad),
        "fragments": float(visits * q_tiles * kv_tiles),
        # Main MXU element work, kept in the fit as the physical basis even
        # when the solver prices it at zero.
        "work": float(visits * block_q * block_kv),
    }


@functools.lru_cache(maxsize=None)
def _expected_terms_cached(
    total_q: int,
    nseqs: int,
    num_kv_heads: int,
    block: BlockSizes,
    causal: bool,
) -> dict[str, float]:
    mean = total_q / nseqs
    bases = bases_at_mean(mean)
    count = 64
    len_capacity = max(int(mean * 8), 1024)
    totals = {key: 0.0 for key in FEATURE_KEYS}
    for base in bases:
        samples = tuple(
            max(int(round(base.quantile((k + 0.5) / count,
                                        capacity=len_capacity))), 1)
            for k in range(count)
        )
        acc = {key: 0.0 for key in FEATURE_KEYS}
        for q_len in samples:
            terms = _feature_terms(
                q_lengths=(q_len,) * nseqs,
                k_lengths=(q_len,) * nseqs,
                causal=causal,
                block=block,
                num_kv_heads=num_kv_heads,
                nseqs=nseqs,
            )
            for key in FEATURE_KEYS:
                acc[key] += terms[key]
        for key in FEATURE_KEYS:
            totals[key] += base.weight * acc[key] / count
    return totals


def expected_feature_terms(
    *,
    total_q: int,
    nseqs: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    page_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block: BlockSizes,
    causal: bool = True,
    has_window: bool = False,
    capacity: int | None = None,
) -> dict[str, float]:
    """Deployment prices: the prior at the batch mean, k length = q length.

    The static bounds only shaped the lattice; they do not enter the price
    beyond the mean, so a prefill with a long prefix is priced low.  That
    assumption is documented and measured in the held-out set.
    """
    del max_seqlen_q, max_seqlen_k, page_size, num_q_heads, head_dim
    del has_window, capacity
    return dict(
        _expected_terms_cached(
            int(total_q), int(nseqs), int(num_kv_heads), block, bool(causal)
        )
    )


def choose_paged_block_sizes(
    *,
    total_q: int,
    nseqs: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    page_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    has_window: bool = False,
    causal: bool = True,
    return_lse: bool = False,
    rotary_dtype: str | None = None,
    kv_dtype: str = "bfloat16",
    capacity: int | None = None,
    device_name: str,
    dtype: str = "bfloat16",
) -> BlockSizes | None:
    """The calibrated cheapest build, or None when uncalibrated / off-domain."""
    if not fits_domain(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        device_name=device_name,
        dtype=dtype,
    ):
        return None
    model = HEURISTICS[(device_name, dtype)]
    points = candidates(
        total_q=total_q,
        nseqs=nseqs,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        page_size=page_size,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        has_window=has_window,
        return_lse=return_lse,
        rotary_dtype=rotary_dtype,
        kv_dtype=kv_dtype,
        capacity=capacity,
    )
    if not points:
        return None
    kwargs = dict(
        total_q=total_q,
        nseqs=nseqs,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        page_size=page_size,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        causal=causal,
        has_window=has_window,
        capacity=capacity,
    )
    return min(
        points,
        key=lambda block: model.cost(
            expected_feature_terms(block=block, **kwargs)
        ),
    )
