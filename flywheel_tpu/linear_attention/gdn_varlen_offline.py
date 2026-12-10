"""Offline-only ragged helpers for the GDN prefill block heuristic.

The production heuristic (`gdn_block_heuristic.py`) may only read compile-time
constants: the tile / chunk knobs it returns decide the kernel's compiled
shape, so they must be fixed before JAX traces the call. Per-sequence lengths
are device data and never reach it.

Fitting, measuring and scoring, however, do know the realized split of a cell.
This module prices a known split exactly and builds the measurement lattices.
It must not be imported by the production wrapper or by
`gdn_block_heuristic.py`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from flywheel_tpu.linear_attention.gdn.config import SUBLANE_ALIGN
from flywheel_tpu.linear_attention.gdn_block_heuristic import (
    _linear_terms,
    _lattice,
)


def exact_tile_and_step(
    lengths: Sequence[int], tile: int, chunk: int
) -> tuple[int, int, int]:
    """Sum the kernel's per-sequence (tiles, steps, pad rows).

    Mirrors flywheel_tpu/linear_attention/gdn/metadata.py: sequence i starts at
    `start_i`, is misaligned from the sublane grid by `delta_i = start_i %
    SUBLANE_ALIGN`, and occupies ceil((l_i + delta_i) / tile) tiles. Its steps
    are whole-tile chunks for every tile but the last, plus the last tile's
    occupied rows rounded up to a chunk. Pad rows are the unused rows of every
    sequence's last tile.
    """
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
    lengths = tuple(lengths)
    if nseqs <= 0:
        raise ValueError(f"nseqs must be positive; got {nseqs}.")
    if len(lengths) != nseqs:
        raise ValueError(
            f"len(lengths)={len(lengths)} must equal nseqs={nseqs}."
        )
    if any(length < 0 for length in lengths):
        raise ValueError("lengths must be non-negative.")
    num_tokens = sum(lengths)
    tiles, steps, pad_rows = exact_tile_and_step(lengths, tile, chunk)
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
        steps=steps,
        pad_rows=pad_rows,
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

    Offline only: this was the pre-mean-cap measurement design. The deployed
    lattice uses the batch mean (see gdn_block_heuristic.candidates).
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
