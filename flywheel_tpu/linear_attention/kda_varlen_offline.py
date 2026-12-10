"""Offline-only ragged helpers for the KDA prefill block heuristic.

The production heuristic (`kda_block_heuristic.py`) may only read compile-time
constants: the tile / chunk knobs it returns decide the kernel's compiled
shape, so they must be fixed before JAX traces the call. Per-sequence lengths
are device data and never reach it.

Fitting, measuring and scoring, however, do know the realized split of a cell.
This module prices a known split exactly and builds the measurement lattices.
It must not be imported by the production wrapper or by
`kda_block_heuristic.py`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from flywheel_tpu.linear_attention.kda.config import SUBLANE_ALIGN
from flywheel_tpu.linear_attention.kda_block_heuristic import (
    _lattice,
    _linear_terms,
)


def exact_tile_step_pad(
    lengths: Sequence[int], tile: int, chunk: int
) -> tuple[int, int, int]:
    """The kernel's exact per-sequence (tiles, steps, pad rows) sum.

    Mirrors flywheel_tpu/linear_attention/kda/metadata.py, whose PER_SEQ
    metadata sets `cfg.chunk_size = cfg.tile_size` (config.py), so a sequence's
    DMA tile is `tile` rows. Sequence i starts at packed row `start_i` and is
    `delta_i = start_i % SUBLANE_ALIGN` rows off the sublane grid; the kernel
    covers `l_i + delta_i` rows in ceil((l_i + delta_i) / tile) tiles:

        tile 0 holds delta_i + min(l_i, tile - delta_i) used rows,
        tile t > 0 holds min(l_i + delta_i - t*tile, tile) used rows,

    so the used rows telescope to l_i + delta_i. A full tile unrolls
    tile // chunk math chunks; the last tile runs ceil(last_used_rows / chunk)
    (wrapper.py `num_active_chunks`). Pad rows are the unused rows of each
    sequence's last tile, as in the GDN model.
    """
    if tile <= 0 or chunk <= 0 or tile % chunk:
        raise ValueError(
            f"need positive chunk dividing tile; got tile={tile}, chunk={chunk}."
        )
    chunks_per_tile = tile // chunk
    start = 0
    total_tiles = 0
    total_steps = 0
    total_pad = 0
    for length in lengths:
        delta = start % SUBLANE_ALIGN
        padded = length + delta
        seq_tiles = math.ceil(padded / tile)
        if seq_tiles > 0:
            last_rows = padded - (seq_tiles - 1) * tile
            total_steps += (seq_tiles - 1) * chunks_per_tile + math.ceil(
                last_rows / chunk
            )
            total_pad += seq_tiles * tile - padded
        total_tiles += seq_tiles
        start += length
    return total_tiles, total_steps, total_pad


def feature_terms_for_lengths(
    *,
    lengths: Sequence[int],
    nseqs: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    tile: int,
    chunk: int,
) -> dict[str, float]:
    """The cost-model terms of a candidate for known ragged sequence lengths."""
    lengths = tuple(int(length) for length in lengths)
    if nseqs <= 0:
        raise ValueError(f"nseqs must be positive; got {nseqs}.")
    if len(lengths) != nseqs:
        raise ValueError(
            f"len(lengths)={len(lengths)} must equal nseqs={nseqs}."
        )
    if any(length < 0 for length in lengths):
        raise ValueError("lengths must be non-negative.")
    tiles, _steps, pad = exact_tile_step_pad(lengths, tile, chunk)
    return _linear_terms(
        num_tokens=sum(lengths),
        nseqs=nseqs,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        chunk=chunk,
        tiles=tiles,
        pad_rows=pad,
    )


def mean_collapsed_feature_terms(
    *,
    num_tokens: int,
    nseqs: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    tile: int,
    chunk: int,
) -> dict[str, float]:
    """The pre-redesign "collapse to the mean length" pricing.

    Offline diagnostic only: it reproduces the old `feature_terms` fallback so
    the scoring script can still report its historical `legacy` mode. It is
    not the deployed pricing and no production entry point offers it.
    """
    seq = num_tokens / nseqs
    tiles = nseqs * math.ceil(seq / tile)
    return _linear_terms(
        num_tokens=num_tokens,
        nseqs=nseqs,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        chunk=chunk,
        tiles=tiles,
        pad_rows=max(0.0, tiles * tile - num_tokens),
    )


def candidates_for_lengths(
    *,
    lengths: Sequence[int],
    nseqs: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
) -> list[tuple[int, int]]:
    """The lattice capped by the realized longest sequence (fit/measure grids).

    Offline only: a production pick may not depend on `max(lengths)`.
    """
    lengths = tuple(int(length) for length in lengths)
    return _lattice(
        num_tokens=sum(lengths),
        nseqs=nseqs,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        cap_len=max(lengths) if lengths else 0,
    )


def candidates_for_bases(
    *,
    num_tokens: int,
    nseqs: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    bases,
) -> list[tuple[int, int]]:
    """The lattice capped by the prior's 99th percentile (measurement grids).

    Offline only: this reproduces the pre-redesign measurement design. It is
    also the deployed lattice rule (the production `_cap_len` uses the same
    prior, scaled to the batch mean), but is written here so fit/measure
    scripts can pass their own bases explicitly.
    """
    cap_len = max(base.quantile(0.99, capacity=num_tokens) for base in bases)
    return _lattice(
        num_tokens=num_tokens,
        nseqs=nseqs,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        cap_len=cap_len,
    )
