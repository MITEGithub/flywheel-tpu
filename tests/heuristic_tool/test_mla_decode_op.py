"""The MLA decode adapter: contract, calibrated lattice, cost parity."""

from __future__ import annotations

import math
import pathlib

import pytest

from flywheel_tpu.heuristic_tool import contract, ops
from flywheel_tpu.heuristic_tool.ops import mla_decode as decode_op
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

SHAPE = {
    "batch": 64,
    "page_size": 128,
    "pages_per_seq": 256,
    "num_query_rows": 128,
    "query_tokens": 1,
    "dtype": "bfloat16",
    "return_lse": False,
    "max_seqlen_k": 8192,
    "device_name": "TPU v6e",
}
CONFIG = {"block_kv": 512, "items_per_step": 4}


def constants():
    return calibration.CALIBRATION["TPU v6e"]["bfloat16"]


def expected_legal(shape, con):
    """The production ``_calibrated_default_mla_config`` lattice, verbatim."""
    batch = int(shape["batch"])
    page_size = int(shape["page_size"])
    pages_per_seq = int(shape["pages_per_seq"])
    capacity = pages_per_seq * page_size
    vmem_budget = con.vmem_fraction * vmem_limit_bytes()
    smem_budget = SMEM_BUDGET_FRACTION * smem_limit_bytes()
    kwargs = {
        "batch": batch,
        "num_query_rows": int(shape["num_query_rows"]),
        "query_tokens": int(shape["query_tokens"]),
        "cache_dtype": shape["dtype"],
        "return_lse": bool(shape["return_lse"]),
    }
    max_target = min(con.max_block_kv, max(NUM_LANES, next_pow2(capacity)))
    out = []
    for block_kv in calibration.legal_block_kv(page_size, max_target):
        if (
            con.block_efficiency
            and con.efficiency_with_source(block_kv, page_size)[1]
            == "unlisted"
        ):
            continue
        max_items = min(MAX_ITEMS_PER_STEP, TARGET_STEP_TOKENS // block_kv)
        first_items = 3 if max_items >= 4 else 1
        for items in range(first_items, max_items + 1):
            config = (block_kv, items)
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
            out.append({"block_kv": int(block_kv), "items_per_step": int(items)})
    return out


def test_contract_surface():
    op = decode_op.OP
    assert contract.validate(op) is op
    assert op.name == "mla_decode"
    assert op.chip_dtype_key == ("TPU v6e", "bfloat16")
    assert op.feature_keys == ("columns", "steps")
    assert op.fixed_weights == {"columns": 1.0}
    terms = op.features(SHAPE, CONFIG)
    assert tuple(terms) == op.feature_keys
    assert set(terms) == set(op.feature_keys)


def test_fixed_weight_names_a_fitted_feature_key():
    op = decode_op.OP
    assert set(op.fixed_weights) <= set(op.feature_keys)


def test_legal_matches_the_production_lattice():
    legal = decode_op.OP.legal(SHAPE)
    assert legal == expected_legal(SHAPE, constants())
    assert legal
    for config in legal:
        assert set(config) == {"block_kv", "items_per_step"}
        assert config["items_per_step"] >= 3


def test_legal_declines_uncalibrated_devices():
    assert decode_op.OP.legal(dict(SHAPE, device_name="TPU v7")) == []
    assert decode_op.OP.legal(dict(SHAPE, dtype="float8_e4m3fn")) == []


def test_features_reconstruct_the_production_cost():
    con = constants()
    terms = decode_op.OP.features(SHAPE, CONFIG)
    rebuilt = (
        1.0 * terms["columns"]
        + con.r_step_for_page(SHAPE["page_size"]) * terms["steps"]
    )
    expected = calibration.config_cost(
        CONFIG["block_kv"],
        CONFIG["items_per_step"],
        batch=SHAPE["batch"],
        capacity=SHAPE["pages_per_seq"] * SHAPE["page_size"],
        constants=con,
        page_size=SHAPE["page_size"],
    )
    assert math.isclose(rebuilt, expected, rel_tol=1e-12)


def test_render_prices_round_trips():
    weights = {
        key: float(index + 1)
        for index, key in enumerate(decode_op.OP.feature_keys)
    }
    text = decode_op.OP.render_prices(weights, {})
    namespace: dict = {
        "MlaDecodeCostConstants": calibration.MlaDecodeCostConstants
    }
    exec(text, namespace)  # noqa: S102 - generated literal, not user input
    model = namespace["CALIBRATION"]["TPU v6e"]["bfloat16"]
    original = constants()
    assert isinstance(model, calibration.MlaDecodeCostConstants)
    assert model.r_item == 0.0
    assert model.r_step == weights["steps"]
    # Every structural table survives the round trip verbatim.
    assert model.block_efficiency == original.block_efficiency
    assert model.block_floor == original.block_floor
    assert model.page_efficiency == original.page_efficiency
    assert model.page_r_step == original.page_r_step
    assert model.page_floor == original.page_floor
    assert model.base_page == original.base_page
    assert model.max_block_kv == original.max_block_kv
    assert model.vmem_fraction == original.vmem_fraction
    assert model.calibrated_on == original.calibrated_on


def test_price_source_markers_pair():
    source = decode_op.OP.price_source()
    root = pathlib.Path(__file__).resolve().parents[2]
    text = (root / source.path).read_text()
    assert text.count(source.begin_marker) == 1
    assert text.count(source.end_marker) == 1
    begin = text.index(source.begin_marker)
    end = text.index(source.end_marker)
    assert begin < end
    assert "CALIBRATION:" in text[begin:end]


def test_registered():
    assert "mla_decode" in ops.names()
    assert ops.get("mla_decode") is decode_op.OP
