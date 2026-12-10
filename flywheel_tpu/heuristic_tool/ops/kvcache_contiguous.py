"""Contiguous KV-cache decode as a heuristic-tool operator.

Packed decode stays on the kvcache adapter. This one is the contiguous path
(no page table), and it calls the production occupancy cost rather than
re-deriving it:

  legal            <- contiguous_candidate_configs, then the production SMEM filter
  features         <- the six additive terms of contiguous_config_cost
  predict_features <- those terms with the prior pinned to WORKLOAD_PRIOR
  default_config   <- a (block_kv, block_kv_compute) sentinel
  price_source     <- the kvcache-contiguous TPU v6 bfloat16 markers

keys is num_query_heads * head_dim * computed key rows, so its fitted price
stays the production c_key. A build cannot see per-row lengths, so both
feature methods average the shared prior; features accepts shape["bases"] for
a fit that tries another distribution, and predict_features ignores it.
"""

from __future__ import annotations

import pathlib
from typing import Any

import jax.numpy as jnp

from flywheel_tpu.softmax_attention import (
    kvcache_decode_calibration as calibration,
)

from .. import contract

PRICE_FILE = "flywheel_tpu/softmax_attention/kvcache_decode_calibration.py"
BEGIN = "# heuristic-tool:begin kvcache-contiguous TPU v6 bfloat16"
END = "# heuristic-tool:end kvcache-contiguous TPU v6 bfloat16"
FEATURE_KEYS = (
    "items",
    "full",
    "partial",
    "keys",
    "occ_item",
    "occ_stage",
)
_FIELD = {
    "items": "c_item",
    "full": "c_full_fragment",
    "partial": "c_partial_fragment",
    "keys": "c_key",
    "occ_item": "c_occ_item",
    "occ_stage": "c_occ_stage",
}

DEFAULT_CONFIG = {"block_kv": 512, "block_kv_compute": 128}


def _device(shape: dict) -> tuple[str, str]:
    return (
        str(shape.get("device_name", "TPU v6")),
        str(shape.get("dtype", "bfloat16")),
    )


def _constants(shape: dict):
    device_name, dtype = _device(shape)
    return calibration.get_contiguous_kvcache_cost_constants(
        device_name, jnp.dtype(dtype).name
    )


def _kv_itemsize(shape: dict) -> int:
    if shape.get("kv_itemsize") is not None:
        return int(shape["kv_itemsize"])
    return jnp.dtype(str(shape.get("dtype", "bfloat16"))).itemsize


def _parts(config: Any) -> tuple[int, int]:
    if isinstance(config, dict):
        return int(config["block_kv"]), int(config["block_kv_compute"])
    block_kv, compute_block = config
    return int(block_kv), int(compute_block)


def _bases(shape: dict):
    bases = shape.get("bases")
    return calibration.WORKLOAD_PRIOR if bases is None else tuple(bases)


def _declines(shape: dict) -> bool:
    if shape.get("page_size") is not None:
        return True
    if shape.get("sliding_window") is not None:
        return True
    return not calibration.contiguous_in_measured_domain(
        batch=int(shape["batch"]),
        capacity=int(shape["capacity"]),
        num_query_heads=int(shape["num_query_heads"]),
        num_kv_heads=int(shape["num_kv_heads"]),
        head_dim=int(shape["head_dim"]),
    )


def _terms(shape: dict, config: Any, *, bases) -> dict[str, float]:
    block_kv, compute_block = _parts(config)
    batch = int(shape["batch"])
    capacity = int(shape["capacity"])
    num_query_heads = int(shape["num_query_heads"])
    num_kv_heads = int(shape["num_kv_heads"])
    head_dim = int(shape["head_dim"])
    append = bool(shape.get("append", True))
    itemsize = _kv_itemsize(shape)
    items, full, partial, keys = calibration.prior_contiguous_feature_terms(
        block_kv,
        compute_block,
        batch=batch,
        capacity=capacity,
        bases=bases,
        append=append,
    )
    _, _, occ_item, occ_stage = calibration.prior_contiguous_occupancy_terms(
        block_kv,
        compute_block,
        batch=batch,
        capacity=capacity,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_itemsize=itemsize,
        bases=bases,
        append=append,
    )
    return {
        "items": float(items),
        "full": float(full),
        "partial": float(partial),
        "keys": float(num_query_heads * head_dim * keys),
        "occ_item": float(occ_item),
        "occ_stage": float(occ_stage),
    }


class KvcacheContiguousOp:
    name = "kvcache_contiguous"
    chip_dtype_key = ("TPU v6", "bfloat16")
    default_config = DEFAULT_CONFIG
    feature_keys = FEATURE_KEYS

    def legal(self, shape: dict) -> list[dict[str, int]]:
        constants = _constants(shape)
        if constants is None or _declines(shape):
            return []
        batch = int(shape["batch"])
        capacity = int(shape["capacity"])
        append = bool(shape.get("append", True))
        candidates = calibration.contiguous_candidate_configs(
            batch=batch,
            capacity=capacity,
            num_query_heads=int(shape["num_query_heads"]),
            num_kv_heads=int(shape["num_kv_heads"]),
            head_dim=int(shape["head_dim"]),
            kv_itemsize=_kv_itemsize(shape),
            constants=constants,
        )
        if not candidates:
            return []
        smem_bytes = {
            candidate: calibration.kvcache_smem_bytes(
                candidate[0],
                1,
                batch=batch,
                capacity=capacity,
                page_size=None,
                append=append,
            )
            for candidate in candidates
        }
        budget = int(
            constants.smem_budget_fraction * calibration.SMEM_LIMIT_BYTES
        )
        chosen = [
            candidate
            for candidate in candidates
            if smem_bytes[candidate] <= budget
        ]
        if not chosen:
            chosen = [
                candidate
                for candidate in candidates
                if smem_bytes[candidate] <= calibration.SMEM_LIMIT_BYTES
            ]
        return [
            {"block_kv": int(block_kv), "block_kv_compute": int(compute)}
            for block_kv, compute in chosen
        ]

    def features(self, shape: dict, config: Any) -> dict[str, float]:
        return _terms(shape, config, bases=_bases(shape))

    def predict_features(self, shape: dict, config: Any) -> dict[str, float]:
        # Deployment: the canonical prior only. append is a build flag.
        return _terms(shape, config, bases=calibration.WORKLOAD_PRIOR)

    def structural_constants(self) -> dict[str, Any]:
        model = calibration.CONTIGUOUS_CALIBRATION["TPU v6"]["bfloat16"]
        return {
            "max_block_kv": model.max_block_kv,
            "vmem_fraction": model.vmem_fraction,
            "smem_budget_fraction": model.smem_budget_fraction,
            "num_kv_stages": calibration.NUM_KV_STAGES,
            "smem_limit_bytes": calibration.SMEM_LIMIT_BYTES,
        }

    def price_source(self) -> contract.PriceSource:
        return contract.PriceSource(
            path=PRICE_FILE, begin_marker=BEGIN, end_marker=END
        )

    def render_prices(
        self, weights: dict[str, float], structural: dict
    ) -> str:
        del structural
        model = calibration.CONTIGUOUS_CALIBRATION["TPU v6"]["bfloat16"]
        lines = [
            "CONTIGUOUS_CALIBRATION: dict[",
            "    str, dict[str, ContiguousKvcacheCostConstants]",
            "] = {",
            '    "TPU v6": {',
            '        "bfloat16": ContiguousKvcacheCostConstants(',
        ]
        for key in self.feature_keys:
            lines.append(f"            {_FIELD[key]}={float(weights[key])!r},")
        lines.append(f"            max_block_kv={model.max_block_kv!r},")
        lines.append(f"            vmem_fraction={model.vmem_fraction!r},")
        lines.append(
            "            smem_budget_fraction="
            f"{model.smem_budget_fraction!r},"
        )
        lines.append(f"            calibrated_on={model.calibrated_on!r},")
        lines.append("        ),")
        lines.append("    },")
        lines.append("}")
        return "\n".join(lines) + "\n"

    def existing_tests(self) -> tuple[str, ...]:
        return ("tests/heuristic_tool/test_kvcache_contiguous_op.py",)


OP = KvcacheContiguousOp()
