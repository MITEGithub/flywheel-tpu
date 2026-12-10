"""Packed KV-cache decode as a heuristic-tool operator.

The production module already separates the fitted physics from the runtime
data, so this adapter is thin:

  legal            <- candidate_configs(...) then the production SMEM filter
  features         <- config_cost's three additive terms
  predict_features <- the same terms with the prior pinned to WORKLOAD_PRIOR
  default_config   <- a (block_kv, items_per_step) sentinel
  price_source     <- the ``kvcache TPU v6 bfloat16`` marker pair

The model is ``T(B, I) = c_call + a * H_kv * d * L + c_step * S``. ``load`` is
``num_kv_heads * head_dim * staged_tokens`` where the staged-token count is the
prior mean rounded up to the kernel's cache-tile granularity, and ``steps`` is
the prior-mean step count. Both read the length prior, never realized lengths:
a packed decode build cannot see them.

``features`` prices the measured cell exactly, and accepts an optional
``shape["bases"]`` prior (the fit/measurement grid may use a trial
distribution). ``predict_features`` always pins ``WORKLOAD_PRIOR`` and reads
only static shape constants, so deployment never sees a per-cell prior or any
per-item length.

``legal`` reproduces the production decision lattice: ``candidate_configs``
(the VMEM-legal, measured-domain (block, items) pairs) filtered to the SMEM
budget, or -- when none meets it -- the least-SMEM candidates under the hard
limit. Production only ever launches a config from that set.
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
BEGIN = "# heuristic-tool:begin kvcache TPU v6 bfloat16"
END = "# heuristic-tool:end kvcache TPU v6 bfloat16"
FEATURE_KEYS = ("const", "load", "steps")
# feature key -> KvcacheDecodeCostConstants field
_FIELD = {"const": "c_call", "load": "a", "steps": "c_step"}

DEFAULT_CONFIG = {"block_kv": 512, "items_per_step": 2}


def _device(shape: dict) -> tuple[str, str]:
    return (
        str(shape.get("device_name", "TPU v6")),
        str(shape.get("dtype", "bfloat16")),
    )


def _constants(shape: dict):
    return calibration.get_kvcache_decode_cost_constants(*_device(shape))


def _kv_itemsize(shape: dict) -> int:
    if shape.get("kv_itemsize") is not None:
        return int(shape["kv_itemsize"])
    return jnp.dtype(str(shape.get("dtype", "bfloat16"))).itemsize


def _config_parts(config: Any) -> tuple[int, int]:
    if isinstance(config, dict):
        return int(config["block_kv"]), int(config["items_per_step"])
    block_kv, items_per_step = config
    return int(block_kv), int(items_per_step)


def _bases(shape: dict):
    bases = shape.get("bases")
    return calibration.WORKLOAD_PRIOR if bases is None else tuple(bases)


def _terms(shape: dict, config: Any, *, bases) -> dict[str, float]:
    block_kv, items_per_step = _config_parts(config)
    load, steps = calibration.prior_load_and_steps(
        block_kv,
        items_per_step,
        batch=int(shape["batch"]),
        capacity=int(shape["capacity"]),
        bases=bases,
    )
    return {
        "const": 1.0,
        "load": float(shape["num_kv_heads"]) * float(shape["head_dim"]) * load,
        "steps": steps,
    }


class KvcacheOp:
    name = "kvcache"
    chip_dtype_key = ("TPU v6", "bfloat16")
    default_config = DEFAULT_CONFIG
    feature_keys = FEATURE_KEYS

    def legal(self, shape: dict) -> list[dict[str, int]]:
        constants = _constants(shape)
        if constants is None:
            return []
        batch = int(shape["batch"])
        if batch < 2:
            return []
        page_size = int(shape["page_size"])
        capacity = int(shape["capacity"])
        append = bool(shape.get("append", True))
        candidates = calibration.candidate_configs(
            batch=batch,
            page_size=page_size,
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
                candidate[1],
                batch=batch,
                capacity=capacity,
                page_size=page_size,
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
            {"block_kv": int(block_kv), "items_per_step": int(items)}
            for block_kv, items in chosen
        ]

    def features(self, shape: dict, config: Any) -> dict[str, float]:
        return _terms(shape, config, bases=_bases(shape))

    def predict_features(self, shape: dict, config: Any) -> dict[str, float]:
        # Deployment: the canonical prior only, static shape constants only.
        return _terms(shape, config, bases=calibration.WORKLOAD_PRIOR)

    def structural_constants(self) -> dict[str, Any]:
        model = calibration.CALIBRATION["TPU v6"]["bfloat16"]
        return {
            "max_block_kv": model.max_block_kv,
            "vmem_fraction": model.vmem_fraction,
            "smem_budget_fraction": model.smem_budget_fraction,
            "cache_tile_rows": calibration.CACHE_TILE_ROWS,
            "num_kv_stages": calibration.NUM_KV_STAGES,
            "max_items_per_step": calibration.MAX_ITEMS_PER_STEP,
            "smem_limit_bytes": calibration.SMEM_LIMIT_BYTES,
        }

    def price_source(self) -> contract.PriceSource:
        return contract.PriceSource(
            path=PRICE_FILE, begin_marker=BEGIN, end_marker=END
        )

    def render_prices(
        self, weights: dict[str, float], structural: dict
    ) -> str:
        del structural  # only the fitted prices are written; the rest is fixed
        model = calibration.CALIBRATION["TPU v6"]["bfloat16"]
        lines = [
            "CALIBRATION: dict[str, dict[str, KvcacheDecodeCostConstants]] = {",
            '    "TPU v6": {',
            '        "bfloat16": KvcacheDecodeCostConstants(',
        ]
        for key in self.feature_keys:
            lines.append(f"            {_FIELD[key]}={float(weights[key])!r},")
        lines.append(f"            max_block_kv={model.max_block_kv!r},")
        lines.append(f"            vmem_fraction={model.vmem_fraction!r},")
        lines.append(
            f"            smem_budget_fraction={model.smem_budget_fraction!r},"
        )
        lines.append(f"            calibrated_on={model.calibrated_on!r},")
        lines.append("        ),")
        lines.append("    },")
        lines.append("}")
        return "\n".join(lines) + "\n"

    def existing_tests(self) -> tuple[str, ...]:
        return ("tests/heuristic_tool/test_kvcache_op.py",)


OP = KvcacheOp()
