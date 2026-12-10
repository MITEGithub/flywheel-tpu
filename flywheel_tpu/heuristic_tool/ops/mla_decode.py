"""MLA decode as a heuristic-tool operator.

The production cost model is linear in two computed-column terms, so the
adapter exposes exactly those:

  C = columns + r_step * steps            (r_item is fixed at 0)

where ``columns`` already folds the page-aware block efficiency, the measured
floor work fraction, the prior-mean item/step counts and ``items_per_step``.
The calibration fixes the ``columns`` price at 1.0 (it is a column count, not a
fitted millisecond cost), so only ``r_step`` is solved:

  feature_keys  = ("columns", "steps")
  fixed_weights = {"columns": 1.0}

  legal            <- the calibrated production lattice
  features         <- config_cost's two additive terms
  default_config   <- a (block_kv, items_per_step) sentinel
  price_source     <- the ``mla_decode TPU v6e bfloat16`` marker pair

The lattice reproduces ``_calibrated_default_mla_config``: the kernel's
page-aligned blocks up to ``min(constants.max_block_kv, next_pow2(capacity))``,
only blocks with measured (non-placeholder) costs, items ``3..min(8,
TARGET_STEP_TOKENS // block)`` (or every integer when that cap is below 4), and
both the VMEM and the SMEM budget. Production only launches a config from that
set, so a measurement cell cannot offer one it would never pick.

All feature terms are prior expectations: a decode build cannot see the batch's
lengths. The block-width efficiency and floor tables are structural constants
recorded in ``model.json`` and rewritten verbatim by ``render_prices``.
"""

from __future__ import annotations

import math
import pathlib
from typing import Any

from flywheel_tpu.softmax_attention import (
    mla_decode_calibration as calibration,
)
from flywheel_tpu.softmax_attention.config import next_pow2, vmem_limit_bytes
from flywheel_tpu.softmax_attention.kernels.mla_decode import (
    MAX_ITEMS_PER_STEP,
    NUM_LANES,
    TARGET_STEP_TOKENS,
    mla_vmem_bytes,
)
from flywheel_tpu.softmax_attention.mla_decode_helper import (
    SMEM_BUDGET_FRACTION,
    mla_smem_bytes,
    smem_limit_bytes,
)

from .. import contract

PRICE_FILE = "flywheel_tpu/softmax_attention/mla_decode_calibration.py"
BEGIN = "# heuristic-tool:begin mla_decode TPU v6e bfloat16"
END = "# heuristic-tool:end mla_decode TPU v6e bfloat16"
FEATURE_KEYS = ("columns", "steps")
FIXED_WEIGHTS = {"columns": 1.0}

DEFAULT_CONFIG = {"block_kv": 512, "items_per_step": 4}


def _device(shape: dict) -> tuple[str, str]:
    return (
        str(shape.get("device_name", "TPU v6e")),
        str(shape.get("dtype", "bfloat16")),
    )


def _constants(shape: dict):
    return calibration.get_mla_cost_constants(*_device(shape))


def _capacity(shape: dict) -> int:
    return int(shape["pages_per_seq"]) * int(shape["page_size"])


def _shape_kwargs(shape: dict) -> dict:
    return {
        "batch": int(shape["batch"]),
        "num_query_rows": int(shape["num_query_rows"]),
        "query_tokens": int(shape.get("query_tokens", 1)),
        "cache_dtype": str(shape.get("dtype", "bfloat16")),
        "return_lse": bool(shape.get("return_lse", False)),
    }


def _config_parts(config: Any) -> tuple[int, int]:
    if isinstance(config, dict):
        return int(config["block_kv"]), int(config["items_per_step"])
    block_kv, items_per_step = config
    return int(block_kv), int(items_per_step)


class MlaDecodeOp:
    name = "mla_decode"
    chip_dtype_key = ("TPU v6e", "bfloat16")
    default_config = DEFAULT_CONFIG
    feature_keys = FEATURE_KEYS
    fixed_weights = FIXED_WEIGHTS

    def legal(self, shape: dict) -> list[dict[str, int]]:
        constants = _constants(shape)
        if constants is None:
            return []
        batch = int(shape["batch"])
        page_size = int(shape["page_size"])
        pages_per_seq = int(shape["pages_per_seq"])
        capacity = pages_per_seq * page_size
        vmem_budget = constants.vmem_fraction * vmem_limit_bytes()
        smem_budget = SMEM_BUDGET_FRACTION * smem_limit_bytes()
        kwargs = _shape_kwargs(shape)
        max_target = min(
            constants.max_block_kv, max(NUM_LANES, next_pow2(capacity))
        )
        out: list[dict[str, int]] = []
        for block_kv in calibration.legal_block_kv(page_size, max_target):
            # A block the calibration never measured is only a placeholder.
            if (
                constants.block_efficiency
                and constants.efficiency_with_source(block_kv, page_size)[1]
                == "unlisted"
            ):
                continue
            max_items = min(
                MAX_ITEMS_PER_STEP, TARGET_STEP_TOKENS // block_kv
            )
            first_items = 3 if max_items >= 4 else 1
            for items_per_step in range(first_items, max_items + 1):
                config = (block_kv, items_per_step)
                if mla_vmem_bytes(config, **kwargs) > vmem_budget:
                    continue
                if (
                    mla_smem_bytes(
                        config,
                        batch=batch,
                        page_size=page_size,
                        pages_per_seq=pages_per_seq,
                    )
                    > smem_budget
                ):
                    continue
                out.append(
                    {
                        "block_kv": int(block_kv),
                        "items_per_step": int(items_per_step),
                    }
                )
        return out

    def features(self, shape: dict, config: Any) -> dict[str, float]:
        constants = _constants(shape)
        if constants is None:
            raise contract.ContractError(
                f"mla_decode has no calibrated constants for {_device(shape)}"
            )
        block_kv, items_per_step = _config_parts(config)
        page_size = int(shape["page_size"])
        capacity = _capacity(shape)
        efficiency = constants.efficiency(block_kv, page_size)
        floor_fraction = constants.floor_fraction(block_kv, page_size)
        columns = 0.0
        steps_term = 0.0
        for base in calibration.WORKLOAD_PRIOR:
            items = int(shape["batch"]) * base.expected_ceil(
                block_kv, capacity=capacity
            )
            steps = max(1, math.ceil(items / items_per_step))
            work = base.expected_work_fraction(
                block_kv, floor_fraction, capacity=capacity
            )
            columns += base.weight * (
                efficiency
                * work
                * steps
                * items_per_step
                * block_kv
            )
            steps_term += base.weight * steps
        return {"columns": columns, "steps": steps_term}

    def structural_constants(self) -> dict[str, Any]:
        model = calibration.CALIBRATION["TPU v6e"]["bfloat16"]
        return {
            "r_item": model.r_item,
            "block_efficiency": [list(pair) for pair in model.block_efficiency],
            "block_floor": [list(pair) for pair in model.block_floor],
            "page_efficiency": [
                list(triple) for triple in model.page_efficiency
            ],
            "page_r_step": [list(pair) for pair in model.page_r_step],
            "page_floor": [list(triple) for triple in model.page_floor],
            "base_page": model.base_page,
            "max_block_kv": model.max_block_kv,
            "vmem_fraction": model.vmem_fraction,
            "smem_budget_fraction": SMEM_BUDGET_FRACTION,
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
            "CALIBRATION: dict[str, dict[str, MlaDecodeCostConstants]] = {",
            '    "TPU v6e": {',
            '        "bfloat16": MlaDecodeCostConstants(',
            f"            r_item={model.r_item!r},",
            f"            r_step={float(weights['steps'])!r},",
        ]
        lines += _pairs("block_efficiency", model.block_efficiency)
        lines.append(f"            max_block_kv={model.max_block_kv!r},")
        lines.append(f"            vmem_fraction={model.vmem_fraction!r},")
        lines.append(f"            calibrated_on={model.calibrated_on!r},")
        lines += _pairs("block_floor", model.block_floor)
        lines += _triples("page_efficiency", model.page_efficiency)
        lines += _pairs("page_r_step", model.page_r_step)
        lines += _triples("page_floor", model.page_floor)
        lines.append(f"            base_page={model.base_page!r},")
        lines.append("        ),")
        lines.append("    },")
        lines.append("}")
        return "\n".join(lines) + "\n"

    def existing_tests(self) -> tuple[str, ...]:
        return ("tests/heuristic_tool/test_mla_decode_op.py",)


def _pairs(name: str, values) -> list[str]:
    lines = [f"            {name}=("]
    for first, second in values:
        lines.append(f"                ({int(first)!r}, {float(second)!r}),")
    lines.append("            ),")
    return lines


def _triples(name: str, values) -> list[str]:
    lines = [f"            {name}=("]
    for first, second, third in values:
        lines.append(
            f"                ({int(first)!r}, {int(second)!r}, "
            f"{float(third)!r}),"
        )
    lines.append("            ),")
    return lines


OP = MlaDecodeOp()
