"""MLA prefill as a heuristic-tool operator.

The production cost model is already the five additive terms the tool fits,
so the adapter exposes them directly:

  T = work + c_blocks * blocks + c_rows * rows
        + c_qcopy * q_tokens + c_item_rows * item_rows

``work`` already folds the measured ``block_q`` / ``group_rows`` / ``block_kv``
efficiency factors and is a computed-column count, so its price is pinned at
1.0 and the four fixed costs are solved:

  feature_keys  = ("work", "blocks", "rows", "q_tokens", "item_rows")
  fixed_weights = {"work": 1.0}

  legal            <- candidate_lattice + width cap + VMEM, lowest-factor group
  features         <- config_cost_terms
  default_config   <- a (block_q, block_kv, row_groups) sentinel
  price_source     <- the ``mla_prefill TPU v6e bfloat16`` marker pair

The lattice reproduces ``_calibrated_default_mla_prefill_config``: the
calibration's candidate lattice, each ``block_q`` capped at the longest chunk's
next power of two, filtered by VMEM, keeping for each ``(block_q, block_kv)``
the least measured ``group_rows`` factor that fits. Production only launches a
config from that set.

Every term is a prior expectation: a prefill build cannot see the individual
``(q_len, kv_len)`` pairs. The three efficiency tables are structural constants
recorded in ``model.json`` and rewritten verbatim by ``render_prices``.
"""

from __future__ import annotations

import pathlib
from typing import Any

from flywheel_tpu.softmax_attention import (
    mla_prefill_calibration as calibration,
)
from flywheel_tpu.softmax_attention.config import next_pow2, vmem_limit_bytes
from flywheel_tpu.softmax_attention.kernels.mla_prefill import (
    mla_prefill_vmem_bytes,
)

from .. import contract

PRICE_FILE = "flywheel_tpu/softmax_attention/mla_prefill_calibration.py"
BEGIN = "# heuristic-tool:begin mla_prefill TPU v6e bfloat16"
END = "# heuristic-tool:end mla_prefill TPU v6e bfloat16"
FEATURE_KEYS = ("work", "blocks", "rows", "q_tokens", "item_rows")
FIXED_WEIGHTS = {"work": 1.0}
# feature key -> MlaPrefillCostConstants field (``work`` is the fixed 1.0 term)
_FIELD = {
    "blocks": "c_blocks",
    "rows": "c_rows",
    "q_tokens": "c_qcopy",
    "item_rows": "c_item_rows",
}

DEFAULT_CONFIG = {"block_q": 128, "block_kv": 512, "row_groups": 1}


def _device(shape: dict) -> tuple[str, str]:
    return (
        str(shape.get("device_name", "TPU v6e")),
        str(shape.get("dtype", "bfloat16")),
    )


def _constants(shape: dict):
    return calibration.get_mla_prefill_cost_constants(*_device(shape))


def _capacity(shape: dict) -> int:
    return int(shape["pages_per_seq"]) * int(shape["page_size"])


def _workload(shape: dict) -> calibration.MlaPrefillWorkload:
    return calibration.MlaPrefillWorkload(
        batch=int(shape["batch"]),
        num_tokens=int(shape["num_tokens"]),
        max_seqlen_q=int(shape["max_seqlen_q"]),
        max_seqlen_k=int(shape["max_seqlen_k"]),
        capacity=_capacity(shape),
    )


def _config_parts(config: Any) -> tuple[int, int, int]:
    if isinstance(config, dict):
        return (
            int(config["block_q"]),
            int(config["block_kv"]),
            int(config["row_groups"]),
        )
    block_q, block_kv, row_groups = config
    return int(block_q), int(block_kv), int(row_groups)


class MlaPrefillOp:
    name = "mla_prefill"
    chip_dtype_key = ("TPU v6e", "bfloat16")
    default_config = DEFAULT_CONFIG
    feature_keys = FEATURE_KEYS
    fixed_weights = FIXED_WEIGHTS

    def legal(self, shape: dict) -> list[dict[str, int]]:
        constants = _constants(shape)
        if constants is None:
            return []
        num_heads = int(shape["num_heads"])
        page_size = int(shape["page_size"])
        pages_per_seq = int(shape["pages_per_seq"])
        capacity = _capacity(shape)
        try:
            calibration.workload_samples(_workload(shape))
        except ValueError:
            return []
        width_cap = max(32, next_pow2(int(shape["max_seqlen_q"])))
        vmem_budget = constants.vmem_fraction * vmem_limit_bytes()
        # group_rows has no cost of its own, only its measured factor, so only
        # the least-factor VMEM-feasible group of a (block_q, block_kv) can win.
        groups: dict[tuple[int, int], tuple[float, tuple[int, int, int]]] = {}
        for block_q, block_kv, row_groups in calibration.candidate_lattice(
            page_size=page_size,
            max_seqlen_k=int(shape["max_seqlen_k"]),
            capacity=capacity,
            constants=constants,
            num_heads=num_heads,
        ):
            if block_q > width_cap:
                continue
            config = (block_q, block_kv, row_groups)
            if (
                mla_prefill_vmem_bytes(
                    config,
                    num_heads=num_heads,
                    cache_dtype=_device(shape)[1],
                    return_lse=bool(shape.get("return_lse", False)),
                )
                > vmem_budget
            ):
                continue
            group_rows = (block_q // row_groups) * num_heads
            key = (block_q, block_kv)
            entry = (constants.group_rows_factor(group_rows), config)
            if key not in groups or entry[0] < groups[key][0]:
                groups[key] = entry
        return [
            {
                "block_q": int(block_q),
                "block_kv": int(block_kv),
                "row_groups": int(row_groups),
            }
            for _factor, (block_q, block_kv, row_groups) in groups.values()
        ]

    def features(self, shape: dict, config: Any) -> dict[str, float]:
        constants = _constants(shape)
        if constants is None:
            raise contract.ContractError(
                f"mla_prefill has no calibrated constants for {_device(shape)}"
            )
        block_q, block_kv, row_groups = _config_parts(config)
        num_heads = int(shape["num_heads"])
        group_rows = (block_q // row_groups) * num_heads
        samples = calibration.workload_samples(_workload(shape))
        work, blocks, rows, q_tokens, item_rows = (
            calibration.config_cost_terms(
                block_q,
                block_kv,
                group_rows,
                samples=samples,
                constants=constants,
                num_heads=num_heads,
            )
        )
        return {
            "work": work,
            "blocks": blocks,
            "rows": rows,
            "q_tokens": q_tokens,
            "item_rows": item_rows,
        }

    def structural_constants(self) -> dict[str, Any]:
        model = calibration.CALIBRATION["TPU v6e"]["bfloat16"]
        return {
            "block_efficiency": [
                list(pair) for pair in model.block_efficiency
            ],
            "group_efficiency": [
                list(pair) for pair in model.group_efficiency
            ],
            "block_q_efficiency": [
                list(pair) for pair in model.block_q_efficiency
            ],
            "block_qs": list(model.block_qs),
            "large_kv_block_qs": list(model.large_kv_block_qs),
            "group_rows_set": list(model.group_rows_set),
            "width_block_kv_caps": [
                list(pair) for pair in model.width_block_kv_caps
            ],
            "max_block_kv": model.max_block_kv,
            "large_kv_from": model.large_kv_from,
            "vmem_fraction": model.vmem_fraction,
            "calibrated_on": model.calibrated_on,
        }

    def price_source(self) -> contract.PriceSource:
        return contract.PriceSource(
            path=PRICE_FILE, begin_marker=BEGIN, end_marker=END
        )

    def render_prices(
        self, weights: dict[str, float], structural: dict
    ) -> str:
        del structural  # the tables are read from the calibrated module
        model = calibration.CALIBRATION["TPU v6e"]["bfloat16"]
        lines = [
            "CALIBRATION: dict[str, dict[str, MlaPrefillCostConstants]] = {",
            '    "TPU v6e": {',
            '        "bfloat16": MlaPrefillCostConstants(',
        ]
        for key in self.feature_keys:
            if key in _FIELD:
                lines.append(
                    f"            {_FIELD[key]}={float(weights[key])!r},"
                )
        lines += _pairs("block_efficiency", model.block_efficiency)
        lines += _pairs("group_efficiency", model.group_efficiency)
        lines += _pairs("block_q_efficiency", model.block_q_efficiency)
        lines += _ints("block_qs", model.block_qs)
        lines += _ints("large_kv_block_qs", model.large_kv_block_qs)
        lines += _ints("group_rows_set", model.group_rows_set)
        lines += _pairs("width_block_kv_caps", model.width_block_kv_caps)
        lines.append(f"            max_block_kv={model.max_block_kv!r},")
        lines.append(f"            large_kv_from={model.large_kv_from!r},")
        lines.append(f"            vmem_fraction={model.vmem_fraction!r},")
        lines.append(f"            calibrated_on={model.calibrated_on!r},")
        lines.append("        ),")
        lines.append("    },")
        lines.append("}")
        return "\n".join(lines) + "\n"

    def existing_tests(self) -> tuple[str, ...]:
        return ("tests/heuristic_tool/test_mla_prefill_op.py",)


def _pairs(name: str, values) -> list[str]:
    lines = [f"            {name}=("]
    for first, second in values:
        lines.append(f"                ({int(first)!r}, {float(second)!r}),")
    lines.append("            ),")
    return lines


def _ints(name: str, values) -> list[str]:
    lines = [f"            {name}=("]
    for value in values:
        lines.append(f"                {int(value)!r},")
    lines.append("            ),")
    return lines


OP = MlaPrefillOp()
