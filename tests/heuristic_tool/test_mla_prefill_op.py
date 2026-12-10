"""The MLA prefill adapter: contract, calibrated lattice, cost parity."""

from __future__ import annotations

import math
import pathlib

import pytest

from flywheel_tpu.heuristic_tool import contract, ops
from flywheel_tpu.heuristic_tool.ops import mla_prefill as prefill_op
from flywheel_tpu.softmax_attention import (
    mla_prefill_calibration as calibration,
)
from flywheel_tpu.softmax_attention.config import next_pow2, vmem_limit_bytes
from flywheel_tpu.softmax_attention.kernels.mla_prefill import (
    mla_prefill_vmem_bytes,
)

SHAPE = {
    "batch": 4,
    "num_tokens": 8192,
    "max_seqlen_q": 2048,
    "max_seqlen_k": 8192,
    "page_size": 512,
    "pages_per_seq": 64,
    "num_heads": 32,
    "dtype": "bfloat16",
    "return_lse": False,
    "device_name": "TPU v6e",
}
CONFIG = {"block_q": 128, "block_kv": 512, "row_groups": 16}


def constants():
    return calibration.CALIBRATION["TPU v6e"]["bfloat16"]


def workload(shape):
    return calibration.MlaPrefillWorkload(
        batch=int(shape["batch"]),
        num_tokens=int(shape["num_tokens"]),
        max_seqlen_q=int(shape["max_seqlen_q"]),
        max_seqlen_k=int(shape["max_seqlen_k"]),
        capacity=int(shape["pages_per_seq"]) * int(shape["page_size"]),
    )


def expected_legal(shape, con):
    """The production ``_calibrated_default_mla_prefill_config`` lattice."""
    num_heads = int(shape["num_heads"])
    page_size = int(shape["page_size"])
    capacity = int(shape["pages_per_seq"]) * page_size
    calibration.workload_samples(workload(shape))
    width_cap = max(32, next_pow2(int(shape["max_seqlen_q"])))
    vmem_budget = con.vmem_fraction * vmem_limit_bytes()
    groups: dict[tuple[int, int], tuple[float, tuple[int, int, int]]] = {}
    for block_q, block_kv, row_groups in calibration.candidate_lattice(
        page_size=page_size,
        max_seqlen_k=int(shape["max_seqlen_k"]),
        capacity=capacity,
        constants=con,
        num_heads=num_heads,
    ):
        if block_q > width_cap:
            continue
        config = (block_q, block_kv, row_groups)
        if (
            mla_prefill_vmem_bytes(
                config,
                num_heads=num_heads,
                cache_dtype=shape["dtype"],
                return_lse=bool(shape["return_lse"]),
            )
            > vmem_budget
        ):
            continue
        group_rows = (block_q // row_groups) * num_heads
        key = (block_q, block_kv)
        entry = (con.group_rows_factor(group_rows), config)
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


def test_contract_surface():
    op = prefill_op.OP
    assert contract.validate(op) is op
    assert op.name == "mla_prefill"
    assert op.chip_dtype_key == ("TPU v6e", "bfloat16")
    assert op.feature_keys == (
        "work",
        "blocks",
        "rows",
        "q_tokens",
        "item_rows",
    )
    assert op.fixed_weights == {"work": 1.0}
    terms = op.features(SHAPE, CONFIG)
    assert tuple(terms) == op.feature_keys
    assert set(terms) == set(op.feature_keys)


def test_fixed_weight_names_a_fitted_feature_key():
    op = prefill_op.OP
    assert set(op.fixed_weights) <= set(op.feature_keys)


def test_legal_matches_the_production_lattice():
    con = constants()
    legal = prefill_op.OP.legal(SHAPE)
    assert legal == expected_legal(SHAPE, con)
    assert legal
    vmem_budget = con.vmem_fraction * vmem_limit_bytes()
    for config in legal:
        assert set(config) == {"block_q", "block_kv", "row_groups"}
        # Every kept config is VMEM-feasible and its group is measured.
        assert (
            mla_prefill_vmem_bytes(
                (config["block_q"], config["block_kv"], config["row_groups"]),
                num_heads=SHAPE["num_heads"],
                cache_dtype=SHAPE["dtype"],
                return_lse=SHAPE["return_lse"],
            )
            <= vmem_budget
        )
        group_rows = (
            config["block_q"] // config["row_groups"]
        ) * SHAPE["num_heads"]
        assert group_rows in set(con.group_rows_set)


def test_legal_declines_uncalibrated_and_invalid_workloads():
    assert prefill_op.OP.legal(dict(SHAPE, device_name="TPU v7")) == []
    # A mean chunk past max_seqlen_q makes the prior reject the call.
    assert (
        prefill_op.OP.legal(dict(SHAPE, num_tokens=8192, batch=1)) == []
    )


def test_features_reconstruct_the_production_cost():
    con = constants()
    terms = prefill_op.OP.features(SHAPE, CONFIG)
    group_rows = (
        CONFIG["block_q"] // CONFIG["row_groups"]
    ) * SHAPE["num_heads"]
    samples = calibration.workload_samples(workload(SHAPE))
    rebuilt = (
        terms["work"]
        + con.c_blocks * terms["blocks"]
        + con.c_rows * terms["rows"]
        + con.c_qcopy * terms["q_tokens"]
        + con.c_item_rows * terms["item_rows"]
    )
    expected = calibration.config_cost(
        CONFIG["block_q"],
        CONFIG["block_kv"],
        group_rows,
        samples=samples,
        constants=con,
        num_heads=SHAPE["num_heads"],
    )
    assert math.isclose(rebuilt, expected, rel_tol=1e-12)


def test_features_match_config_cost_terms():
    con = constants()
    terms = prefill_op.OP.features(SHAPE, CONFIG)
    group_rows = (
        CONFIG["block_q"] // CONFIG["row_groups"]
    ) * SHAPE["num_heads"]
    work, blocks, rows, q_tokens, item_rows = calibration.config_cost_terms(
        CONFIG["block_q"],
        CONFIG["block_kv"],
        group_rows,
        samples=calibration.workload_samples(workload(SHAPE)),
        constants=con,
        num_heads=SHAPE["num_heads"],
    )
    assert terms == {
        "work": work,
        "blocks": blocks,
        "rows": rows,
        "q_tokens": q_tokens,
        "item_rows": item_rows,
    }


def test_render_prices_round_trips():
    weights = {
        key: float(index + 1)
        for index, key in enumerate(prefill_op.OP.feature_keys)
    }
    text = prefill_op.OP.render_prices(weights, {})
    namespace: dict = {
        "MlaPrefillCostConstants": calibration.MlaPrefillCostConstants
    }
    exec(text, namespace)  # noqa: S102 - generated literal, not user input
    model = namespace["CALIBRATION"]["TPU v6e"]["bfloat16"]
    original = constants()
    assert isinstance(model, calibration.MlaPrefillCostConstants)
    assert model.c_blocks == weights["blocks"]
    assert model.c_rows == weights["rows"]
    assert model.c_qcopy == weights["q_tokens"]
    assert model.c_item_rows == weights["item_rows"]
    # The three efficiency tables and the candidate domain survive verbatim.
    assert model.block_efficiency == original.block_efficiency
    assert model.group_efficiency == original.group_efficiency
    assert model.block_q_efficiency == original.block_q_efficiency
    assert model.block_qs == original.block_qs
    assert model.large_kv_block_qs == original.large_kv_block_qs
    assert model.group_rows_set == original.group_rows_set
    assert model.width_block_kv_caps == original.width_block_kv_caps
    assert model.max_block_kv == original.max_block_kv
    assert model.large_kv_from == original.large_kv_from
    assert model.vmem_fraction == original.vmem_fraction
    assert model.calibrated_on == original.calibrated_on


def test_price_source_markers_pair():
    source = prefill_op.OP.price_source()
    root = pathlib.Path(__file__).resolve().parents[2]
    text = (root / source.path).read_text()
    assert text.count(source.begin_marker) == 1
    assert text.count(source.end_marker) == 1
    begin = text.index(source.begin_marker)
    end = text.index(source.end_marker)
    assert begin < end
    assert "CALIBRATION:" in text[begin:end]


def test_registered():
    assert "mla_prefill" in ops.names()
    assert ops.get("mla_prefill") is prefill_op.OP
