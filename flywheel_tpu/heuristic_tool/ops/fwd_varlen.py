"""Ragged dense forward as a heuristic-tool operator.

The production module already owns the lattice and the cost. This adapter only
exposes them:

  legal            <- varlen_candidates, empty outside the measured domain
  features         <- varlen_feature_terms on the realized lengths
  predict_features <- the same terms under the deployment prior
  default_config   <- one square span-1024 sentinel
  price_source     <- the fwd-varlen TPU v6e bfloat16 markers

Deployment cannot see the per-sequence lengths. predict_features therefore
ignores shape["lengths"] and shape["bases"] and uses the same conditioned
prior choose_fwd_varlen_block_config installs when both are absent:
bases_at_mean_given_max at the batch mean. features prices a known split
exactly, and a shape["bases"] prior only when a fit asks for one.
"""

from __future__ import annotations

import pathlib
from typing import Any

from flywheel_tpu.length_prior import bases_at_mean_given_max
from flywheel_tpu.softmax_attention import fwd_block_heuristic as fwd

from .. import contract

PRICE_FILE = "flywheel_tpu/softmax_attention/fwd_block_heuristic.py"
BEGIN = "# heuristic-tool:begin fwd-varlen TPU v6e bfloat16"
END = "# heuristic-tool:end fwd-varlen TPU v6e bfloat16"
FEATURE_KEYS = (
    "const",
    "program",
    "tiles",
    "q_dma",
    "kv_dma",
    "mma",
    "pad",
    "processed",
)
_WEIGHT_FIELD = {key: key for key in FEATURE_KEYS}

DEFAULT_CONFIG = {
    "block_q": 1024,
    "block_kv": 1024,
    "block_q_compute": 512,
    "block_kv_compute": 512,
    "num_stages": 2,
    "head_fold": 1,
    "qkv_layout": "head_dim_minor",
    "transposed_pv": False,
}


def _device(shape: dict) -> tuple[str, str]:
    return (
        str(shape.get("device_name", "TPU v6e")),
        str(shape.get("dtype", "bfloat16")),
    )


def _config(config: Any) -> fwd.FwdBlockConfig:
    if isinstance(config, fwd.FwdBlockConfig):
        return config
    if isinstance(config, dict):
        return fwd.FwdBlockConfig(
            block_q=int(config["block_q"]),
            block_kv=int(config["block_kv"]),
            block_q_compute=int(config["block_q_compute"]),
            block_kv_compute=int(config["block_kv_compute"]),
            num_stages=int(config["num_stages"]),
            head_fold=int(config["head_fold"]),
            qkv_layout=str(config["qkv_layout"]),
            transposed_pv=bool(config["transposed_pv"]),
        )
    (
        block_q,
        block_kv,
        block_q_compute,
        block_kv_compute,
        num_stages,
        head_fold,
        qkv_layout,
        transposed_pv,
    ) = config
    return fwd.FwdBlockConfig(
        int(block_q),
        int(block_kv),
        int(block_q_compute),
        int(block_kv_compute),
        int(num_stages),
        int(head_fold),
        str(qkv_layout),
        bool(transposed_pv),
    )


def _config_dict(config: fwd.FwdBlockConfig) -> dict[str, Any]:
    return {
        "block_q": int(config.block_q),
        "block_kv": int(config.block_kv),
        "block_q_compute": int(config.block_q_compute),
        "block_kv_compute": int(config.block_kv_compute),
        "num_stages": int(config.num_stages),
        "head_fold": int(config.head_fold),
        "qkv_layout": str(config.qkv_layout),
        "transposed_pv": bool(config.transposed_pv),
    }


def _static(shape: dict) -> dict[str, Any]:
    head_dim = int(shape["head_dim"])
    return {
        "num_tokens": int(shape["num_tokens"]),
        "nseqs": int(shape["nseqs"]),
        "num_heads": int(shape["num_heads"]),
        "num_kv_heads": int(shape["num_kv_heads"]),
        "head_dim": head_dim,
        "head_dim_v": int(shape.get("head_dim_v", head_dim)),
        "causal": bool(shape.get("causal", True)),
        "max_seqlen": int(shape["max_seqlen"]),
        "padded_total": int(shape["padded_total"]),
    }


def _ordered(terms: dict[str, float]) -> dict[str, float]:
    return {key: float(terms[key]) for key in FEATURE_KEYS}


def _deployment_bases(shape: dict):
    static = _static(shape)
    return bases_at_mean_given_max(
        static["num_tokens"] / static["nseqs"],
        static["max_seqlen"],
        static["nseqs"],
        capacity=static["num_tokens"],
    )


def _terms(shape: dict, config: Any, *, lengths, bases) -> dict[str, float]:
    static = _static(shape)
    return _ordered(
        fwd.varlen_feature_terms(
            num_tokens=static["num_tokens"],
            nseqs=static["nseqs"],
            num_heads=static["num_heads"],
            num_kv_heads=static["num_kv_heads"],
            head_dim=static["head_dim"],
            config=_config(config),
            causal=static["causal"],
            lengths=lengths,
            bases=bases,
        )
    )


class FwdVarlenOp:
    name = "fwd_varlen"
    chip_dtype_key = ("TPU v6e", "bfloat16")
    default_config = DEFAULT_CONFIG
    feature_keys = FEATURE_KEYS

    def legal(self, shape: dict) -> list[dict[str, Any]]:
        static = _static(shape)
        lengths = shape.get("lengths")
        chip, dtype = _device(shape)
        if not fwd.varlen_fits_domain(
            num_tokens=static["num_tokens"],
            nseqs=static["nseqs"],
            num_heads=static["num_heads"],
            num_kv_heads=static["num_kv_heads"],
            head_dim=static["head_dim"],
            head_dim_v=static["head_dim_v"],
            causal=static["causal"],
            max_seqlen=static["max_seqlen"],
            padded_total=static["padded_total"],
            lengths=None if lengths is None else tuple(lengths),
        ):
            return []
        if fwd.VARLEN_CALIBRATION.get(chip, {}).get(dtype) is None:
            return []
        points = fwd.varlen_candidates(
            num_heads=static["num_heads"],
            num_kv_heads=static["num_kv_heads"],
            head_dim=static["head_dim"],
            head_dim_v=static["head_dim_v"],
            causal=static["causal"],
            max_seqlen=static["max_seqlen"],
            padded_total=static["padded_total"],
        )
        return [_config_dict(point) for point in points]

    def features(self, shape: dict, config: Any) -> dict[str, float]:
        lengths = shape.get("lengths")
        if lengths is not None:
            return _terms(shape, config, lengths=tuple(lengths), bases=None)
        bases = shape.get("bases")
        if bases is not None:
            return _terms(shape, config, lengths=None, bases=tuple(bases))
        return _terms(
            shape, config, lengths=None, bases=_deployment_bases(shape)
        )

    def predict_features(self, shape: dict, config: Any) -> dict[str, float]:
        # The realized split and a per-cell prior are offline only.
        return _terms(
            shape, config, lengths=None, bases=_deployment_bases(shape)
        )

    def price_source(self) -> contract.PriceSource:
        return contract.PriceSource(
            path=PRICE_FILE, begin_marker=BEGIN, end_marker=END
        )

    def render_prices(
        self, weights: dict[str, float], structural: dict
    ) -> str:
        del structural
        lines = [
            "VARLEN_CALIBRATION: dict[str, dict[str, VarlenFwdCostWeights]] = {",
            '    "TPU v6e": {',
            '        "bfloat16": VarlenFwdCostWeights(',
            '            device="TPU v6e",',
            '            dtype="bfloat16",',
        ]
        for key in self.feature_keys:
            lines.append(
                f"            {_WEIGHT_FIELD[key]}={float(weights[key])!r},"
            )
        lines.append("        ),")
        lines.append("    },")
        lines.append("}")
        return "\n".join(lines) + "\n"

    def existing_tests(self) -> tuple[str, ...]:
        return ("tests/heuristic_tool/test_fwd_varlen_op.py",)


OP = FwdVarlenOp()
