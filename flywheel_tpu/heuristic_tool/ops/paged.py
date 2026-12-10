"""Paged varlen attention as a heuristic-tool operator.

Adapter only; the production module already splits deployment from offline:

  legal            <- paged.candidates(...)          (static, VMEM-filtered)
  features         <- paged_varlen_offline.feature_terms_for_lengths(...)
  predict_features <- paged.expected_feature_terms(...)
  default_config   <- a BlockSizes dict (analytic fallback sentinel)
  price_source     <- the existing ``paged TPU v6 bfloat16`` markers

The fit/measurement shape carries the realized split (``q_lengths`` /
``k_lengths``) because ``features`` prices it exactly.  ``predict_features``
never reads those lists: deployment prices the shared prior at the batch mean,
which is the hard compile-time constraint.  ``legal`` is the static lattice,
so a measurement cell cannot offer a config the runtime would never choose.

``default_config`` is only used when no model.json exists.  The paged module
has no single analytic default (``resolve_paged_tiles`` computes one per
static shape), so this is a documented sentinel at a mid-size static shape and
must not be treated as the production fallback -- the caller keeps
``resolve_paged_tiles`` for that.
"""

from __future__ import annotations

from typing import Any

from flywheel_tpu.softmax_attention import paged_block_heuristic as paged
from flywheel_tpu.softmax_attention import paged_varlen_offline as offline
from flywheel_tpu.softmax_attention.config import BlockSizes

from .. import contract

PRICE_FILE = "flywheel_tpu/softmax_attention/paged_block_heuristic.py"
BEGIN = "# heuristic-tool:begin paged TPU v6 bfloat16"
END = "# heuristic-tool:end paged TPU v6 bfloat16"
FEATURE_KEYS = paged.FEATURE_KEYS

# The analytic fallback the caller keeps when no calibration is installed.
# Verify against dispatch.resolve_paged_tiles at a representative shape before
# committing; the exact values only matter when no model exists.
DEFAULT_CONFIG = {
    "block_q": 512,
    "block_kv": 512,
    "block_kv_compute": 128,
    "block_q_compute": 128,
}

_STATIC_KEYS = (
    "total_q",
    "nseqs",
    "max_seqlen_q",
    "max_seqlen_k",
    "page_size",
    "num_q_heads",
    "num_kv_heads",
    "head_dim",
)


def _static_kwargs(shape: dict) -> dict:
    return {key: int(shape[key]) for key in _STATIC_KEYS}


def _capacity(shape: dict) -> int:
    """The kv capacity, defaulting like production: at least one page."""
    return int(
        shape.get("capacity", max(int(shape["max_seqlen_k"]), int(shape["page_size"])))
    )


def _device(shape: dict) -> tuple[str, str]:
    return (
        str(shape.get("device_name", "TPU v6")),
        str(shape.get("dtype", "bfloat16")),
    )


def _config_block(config: Any) -> BlockSizes:
    if isinstance(config, dict):
        return BlockSizes(
            block_q=int(config["block_q"]),
            block_kv=int(config["block_kv"]),
            block_kv_compute=int(config["block_kv_compute"]),
            block_q_compute=int(config["block_q_compute"]),
        )
    block_q, block_kv, block_kv_compute, block_q_compute = config
    return BlockSizes(block_q, block_kv, block_kv_compute, block_q_compute)


def _block_config(block: BlockSizes) -> dict[str, int]:
    return {
        "block_q": int(block.block_q),
        "block_kv": int(block.block_kv),
        "block_kv_compute": int(block.block_kv_compute),
        "block_q_compute": int(block.block_q_compute),
    }


def _lengths(shape: dict) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The realized split; a legacy static shape expands to equal lengths."""
    if shape.get("q_lengths") is not None:
        q = tuple(int(length) for length in shape["q_lengths"])
        k = tuple(int(length) for length in shape["k_lengths"])
        return q, k
    mean = max(int(shape["total_q"]) // int(shape["nseqs"]), 1)
    nseqs = int(shape["nseqs"])
    return (mean,) * nseqs, (mean,) * nseqs


class PagedOp:
    name = "paged"
    chip_dtype_key = ("TPU v6", "bfloat16")
    default_config = DEFAULT_CONFIG
    feature_keys = FEATURE_KEYS

    def legal(self, shape: dict) -> list[dict[str, int]]:
        device_name, dtype = _device(shape)
        if not paged.fits_domain(
            num_q_heads=int(shape["num_q_heads"]),
            num_kv_heads=int(shape["num_kv_heads"]),
            head_dim=int(shape["head_dim"]),
            page_size=int(shape["page_size"]),
            device_name=device_name,
            dtype=dtype,
        ):
            return []
        # The lattice depends only on static bounds; causality affects the
        # price, not which builds are legal.
        points = paged.candidates(
            **_static_kwargs(shape),
            has_window=bool(shape.get("has_window", False)),
            return_lse=bool(shape.get("return_lse", False)),
            rotary_dtype=shape.get("rotary_dtype"),
            kv_dtype=str(shape.get("kv_dtype", "bfloat16")),
            capacity=_capacity(shape),
        )
        return [_block_config(block) for block in points]

    def features(self, shape: dict, config: Any) -> dict[str, float]:
        q_lengths, k_lengths = _lengths(shape)
        return offline.feature_terms_for_lengths(
            q_lengths=q_lengths,
            k_lengths=k_lengths,
            causal=bool(shape.get("causal", True)),
            block=_config_block(config),
            num_kv_heads=int(shape["num_kv_heads"]),
            nseqs=int(shape["nseqs"]),
        )

    def predict_features(self, shape: dict, config: Any) -> dict[str, float]:
        # Static only: the realized split and the prior knob never reach
        # deployment. Only _static_kwargs() is read here, never lengths.
        return paged.expected_feature_terms(
            **_static_kwargs(shape),
            block=_config_block(config),
            causal=bool(shape.get("causal", True)),
            has_window=bool(shape.get("has_window", False)),
            capacity=_capacity(shape),
        )

    def price_source(self) -> contract.PriceSource:
        return contract.PriceSource(
            path=PRICE_FILE, begin_marker=BEGIN, end_marker=END
        )

    def render_prices(
        self, weights: dict[str, float], structural: dict
    ) -> str:
        del structural
        model = paged.TPU_V6_BF16
        lines = [
            "TPU_V6_BF16 = PagedBlockHeuristic(",
            f"    device={model.device!r},",
            f"    dtype={model.dtype!r},",
        ]
        for key in self.feature_keys:
            lines.append(f"    {key}={float(weights[key])!r},")
        lines.append(")")
        return "\n".join(lines) + "\n"

    def existing_tests(self) -> tuple[str, ...]:
        return ("tests/softmax_attention/test_paged_block_heuristic.py",)


OP = PagedOp()
