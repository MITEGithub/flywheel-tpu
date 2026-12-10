"""SMEM planning helpers shared by the MLA decode heuristic adapter.

The baseline ``kernels/mla_decode.py`` in this worktree predates the
calibrated block heuristic: it carries ``mla_vmem_bytes`` (identical to the
calibrated branch's) but not ``mla_smem_bytes`` or the SMEM budget it is
checked against. Those are copied here, minimally, so the calibration module
and the heuristic-tool adapter can reproduce the production candidate filter
without overwriting the baseline kernel file.

``mla_smem_bytes`` and ``SMEM_BUDGET_FRACTION`` are copied verbatim from
``flywheel_tpu/softmax_attention/kernels/mla_decode.py`` on the
``flywheel-mla-decode-clean`` branch (2026-12). ``smem_limit_bytes`` mirrors
``config.py`` there; off a TPU it returns the v6e limit.
"""

from __future__ import annotations

import functools

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Copied from kernels/mla_decode.py (clean branch).
SMEM_BUDGET_FRACTION = 0.55

# Copied from config.py (clean branch).
MAX_SMEM_LIMIT_BYTES = 1024 * 1024


@functools.cache
def smem_limit_bytes() -> int:
    """The scoped SMEM limit kernels are planned and compiled against.

    Asked on first use, not at import, so the Pallas interpreter keeps the
    v6e limit when there is no chip to ask.
    """
    if jax.default_backend() != "tpu":
        return MAX_SMEM_LIMIT_BYTES
    return min(MAX_SMEM_LIMIT_BYTES, pltpu.get_tpu_info().smem_capacity_bytes)


def mla_smem_bytes(
    config: tuple[int, int],
    *,
    batch: int,
    page_size: int,
    pages_per_seq: int,
) -> int:
    """SMEM bytes of the call's scalar prefetch arrays at config.

    The schedule (max_items + 1 int32), then kv_lens (batch int32), then the
    flat block table (batch * pages_per_seq int32) are the kernel's SMEM
    operands. The count leaves out Mosaic's small fixed SMEM use, which
    SMEM_BUDGET_FRACTION leaves room for.

    Copied verbatim from the clean branch, with ``config`` accepted as the
    ``(block_kv, items_per_step)`` pair the adapter uses.
    """
    block_kv, items_per_step = config
    blocks_per_request = pl.cdiv(pages_per_seq * page_size, block_kv)
    max_items = (
        pl.cdiv(batch * blocks_per_request, items_per_step) * items_per_step
    )
    return 4 * (max_items + 1 + batch + batch * pages_per_seq)
