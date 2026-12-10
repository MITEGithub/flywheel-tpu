"""Offline-only exact features of paged varlen attention.

The production module prices an unknown split with the shared prior at the
batch mean and never accepts per-sequence lengths.  Fitting, measurement and
scoring, however, need the realized split: this module exposes it without
widening any production entry point.  Nothing in ``flywheel_tpu`` outside
``benchmarks/`` may import this module.
"""

from __future__ import annotations

import math

from flywheel_tpu.softmax_attention.config import (
    BlockSizes,
    FWD_BLOCKS,
    FWD_KV_COMPUTE_BLOCKS,
    MIN_Q_TILES_PER_BLOCK,
    pick_tile,
)
from flywheel_tpu.softmax_attention.paged_block_heuristic import (
    FEATURE_KEYS,
    HEAD_DIMS,
    HEAD_PAIRS,
    PAGE_SIZES,
    _feature_terms,
    _q_compute_cap,
)


def feature_terms_for_lengths(
    *,
    q_lengths: tuple[int, ...],
    k_lengths: tuple[int, ...],
    causal: bool,
    block: BlockSizes,
    num_kv_heads: int,
    nseqs: int,
) -> dict[str, float]:
    """The exact seven terms of one realized (q, k) split."""
    return _feature_terms(
        q_lengths=q_lengths,
        k_lengths=k_lengths,
        causal=causal,
        block=block,
        num_kv_heads=num_kv_heads,
        nseqs=nseqs,
    )


def candidates_for_lengths(
    *,
    q_lengths: tuple[int, ...],
    k_lengths: tuple[int, ...],
    page_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    has_window: bool = False,
    cap_area: bool = True,
) -> list[BlockSizes]:
    """The measurement lattice, capped by the longest realized sequence."""
    from flywheel_tpu.softmax_attention.paged_block_heuristic import _lattice

    gqa_fold = num_q_heads // num_kv_heads
    blocks = _lattice(
        max_seqlen_q_bucket=max(q_lengths) if q_lengths else page_size,
        max_seqlen_k_bucket=max(k_lengths) if k_lengths else page_size,
        page_size=page_size,
        head_dim=head_dim,
        return_lse=False,
        rotary_dtype=None,
        gqa_fold=gqa_fold,
        has_window=has_window,
        kv_dtype="bfloat16",
        cap_area=cap_area,
    )
    from flywheel_tpu.softmax_attention.kernels.fwd_paged import (
        estimate_vmem_bytes,
    )
    from flywheel_tpu.softmax_attention.config import vmem_limit_bytes

    limit = vmem_limit_bytes()
    return [
        block
        for block in blocks
        if estimate_vmem_bytes(
            block,
            head_dim=head_dim,
            return_lse=False,
            rotary_dtype=None,
            gqa_fold=gqa_fold,
            kv_dtype="bfloat16",
        )
        <= limit
    ]


def domain_contains(
    *, num_q_heads: int, num_kv_heads: int, head_dim: int, page_size: int
) -> bool:
    return (
        (num_q_heads, num_kv_heads) in HEAD_PAIRS
        and head_dim in HEAD_DIMS
        and page_size in PAGE_SIZES
    )


def q_blocks_for_lengths(q_lengths: tuple[int, ...], block_q: int) -> int:
    return sum(math.ceil(length / block_q) for length in q_lengths)
