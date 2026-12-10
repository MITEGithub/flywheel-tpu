"""Dense backward as a heuristic-tool operator.

The production module is already a pure cost model with no length
distribution (one call is one square sequence), so the adapter is thin:

  legal            <- bwd.candidates(...) after bwd._fits_domain(...)
  features         <- BwdBlockHeuristic.feature_terms(...)  (9 terms)
  default_config   <- a BlockSizes + head_fold dict (sentinel; see below)
  price_source     <- the ``bwd TPU v6 bfloat16`` marker pair

There is no ``predict_features``: the shape is fully static, so selection and
fitting use the same terms.

``default_config`` is a fallback sentinel only.  The bwd lattice is
shape-dependent (the fold region at seq 512/1024 uses block_q = seq and a fold
of 8 or 4; the general region uses 1024/2048), so no single config is legal
everywhere.  ``default_config`` is unused whenever a model.json exists and is
only reported by ``list``; do not treat it as a production fallback.
"""

from __future__ import annotations

from typing import Any

from flywheel_tpu.softmax_attention import bwd_block_heuristic as bwd

from .. import contract

PRICE_FILE = "flywheel_tpu/softmax_attention/bwd_block_heuristic.py"
BEGIN = "# heuristic-tool:begin bwd TPU v6 bfloat16"
END = "# heuristic-tool:end bwd TPU v6 bfloat16"
FEATURE_KEYS = (
    "compute",
    "compute_underfill",
    "compute_overflow",
    "compute_d64_overflow",
    "vector",
    "mask",
    "dma",
    "steps",
    "tiles",
)
# feature key -> BwdBlockHeuristic field name
_FIELD = {
    "compute": "compute",
    "compute_underfill": "underfill",
    "compute_overflow": "overflow",
    "compute_d64_overflow": "d64_overflow",
    "vector": "vector",
    "mask": "mask",
    "dma": "dma",
    "steps": "step",
    "tiles": "tile",
}
DEFAULT_CONFIG = {
    "block_q": 1024,
    "block_kv": 1024,
    "block_kv_compute": 256,
    "block_q_compute": 1024,
    "num_stages": 2,
    "head_fold": 1,
}
_CONFIG_KEYS = tuple(DEFAULT_CONFIG)


def _parts(config: Any) -> dict[str, int]:
    if isinstance(config, dict):
        return {key: int(config[key]) for key in _CONFIG_KEYS}
    return {key: int(value) for key, value in zip(_CONFIG_KEYS, config)}


def _device(shape: dict) -> tuple[str, str]:
    return (
        str(shape.get("device_name", "TPU v6")),
        str(shape.get("dtype", "bfloat16")),
    )


def _domain_kwargs(shape: dict) -> dict:
    head_dim = int(shape["head_dim"])
    return {
        "num_heads": int(shape["num_heads"]),
        "q_seq_len": int(shape["seq_len"]),
        "kv_seq_len": int(shape.get("kv_seq_len", shape["seq_len"])),
        "head_dim": head_dim,
        "head_dim_v": int(shape.get("head_dim_v", head_dim)),
        "causal_offset": int(shape.get("causal_offset", 0)),
        "token_major": bool(shape.get("token_major", False)),
        "device_name": _device(shape)[0],
        "dtype": _device(shape)[1],
    }


def _model(shape: dict):
    return bwd.HEURISTICS[_device(shape)]


class BwdOp:
    name = "bwd"
    chip_dtype_key = ("TPU v6", "bfloat16")
    default_config = DEFAULT_CONFIG
    feature_keys = FEATURE_KEYS

    def legal(self, shape: dict) -> list[dict[str, int]]:
        if _device(shape) not in bwd.HEURISTICS:
            return []
        if not bwd._fits_domain(**_domain_kwargs(shape)):
            return []
        points = bwd.candidates(
            num_heads=int(shape["num_heads"]),
            seq_len=int(shape["seq_len"]),
            head_dim=int(shape["head_dim"]),
            causal=bool(shape.get("causal", True)),
        )
        out = []
        for point in points:
            block = point.block_sizes
            out.append(
                {
                    "block_q": int(block.block_q),
                    "block_kv": int(block.block_kv),
                    "block_kv_compute": int(block.block_kv_compute),
                    "block_q_compute": int(block.block_q_compute),
                    "num_stages": int(block.num_stages),
                    "head_fold": int(point.head_fold),
                }
            )
        return out

    def features(self, shape: dict, config: Any) -> dict[str, float]:
        parts = _parts(config)
        return _model(shape).feature_terms(
            num_heads=int(shape["num_heads"]),
            seq_len=int(shape["seq_len"]),
            head_dim=int(shape["head_dim"]),
            causal=bool(shape.get("causal", True)),
            fold=parts["head_fold"],
            block_q=parts["block_q"],
            block_kv=parts["block_kv"],
            block_kv_compute=parts["block_kv_compute"],
        )

    def price_source(self) -> contract.PriceSource:
        return contract.PriceSource(
            path=PRICE_FILE, begin_marker=BEGIN, end_marker=END
        )

    def render_prices(
        self, weights: dict[str, float], structural: dict
    ) -> str:
        del structural
        model = bwd.TPU_V6_BF16
        lines = [
            "TPU_V6_BF16 = BwdBlockHeuristic(",
            f"    device={model.device!r},",
            f"    dtype={model.dtype!r},",
        ]
        # The nine fitted prices; the key name and the dataclass field differ
        # for the underfill/overflow/step/tile terms.
        for key in self.feature_keys:
            lines.append(f"    {_FIELD[key]}={float(weights[key])!r},")
        # Structural constants are not fitted: keep the calibrated values.
        lines.append(f"    fold_underfill={model.fold_underfill!r},")
        lines.append(f"    fold_overflow={model.fold_overflow!r},")
        lines.append(f"    d64_threshold={model.d64_threshold!r},")
        lines.append(")")
        return "\n".join(lines) + "\n"

    def existing_tests(self) -> tuple[str, ...]:
        return ("tests/softmax_attention/test_bwd_block_heuristic.py",)


OP = BwdOp()
