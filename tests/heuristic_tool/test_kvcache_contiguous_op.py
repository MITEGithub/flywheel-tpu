"""The contiguous KV-cache adapter uses the production occupancy cost."""

from __future__ import annotations

import pathlib

import pytest

from flywheel_tpu.heuristic_tool import contract, ops
from flywheel_tpu.heuristic_tool.ops import kvcache_contiguous as contiguous_op
from flywheel_tpu.softmax_attention import (
    kvcache_decode_calibration as calibration,
)

SHAPE = {
    "batch": 64,
    "capacity": 8192,
    "num_query_heads": 8,
    "num_kv_heads": 4,
    "head_dim": 128,
    "dtype": "bfloat16",
    "device_name": "TPU v6",
    "append": True,
}
CONFIG = {"block_kv": 512, "block_kv_compute": 128}


def fixed(mean):
    return calibration.LengthBase(
        "fixed",
        1.0,
        mean,
        (calibration.LengthComponent(1.0, mean, cv=0.0),),
    )


def constants():
    return calibration.CONTIGUOUS_CALIBRATION["TPU v6"]["bfloat16"]


def test_contract_surface():
    op = contiguous_op.OP
    assert contract.validate(op) is op
    assert op.name == "kvcache_contiguous"
    assert op.chip_dtype_key == ("TPU v6", "bfloat16")
    assert op.feature_keys == (
        "items",
        "full",
        "partial",
        "keys",
        "occ_item",
        "occ_stage",
    )
    terms = op.features(SHAPE, CONFIG)
    assert tuple(terms) == op.feature_keys


def test_legal_reproduces_the_production_smem_filter():
    con = constants()
    candidates = calibration.contiguous_candidate_configs(
        batch=SHAPE["batch"],
        capacity=SHAPE["capacity"],
        num_query_heads=SHAPE["num_query_heads"],
        num_kv_heads=SHAPE["num_kv_heads"],
        head_dim=SHAPE["head_dim"],
        kv_itemsize=2,
        constants=con,
    )
    budget = int(con.smem_budget_fraction * calibration.SMEM_LIMIT_BYTES)
    fast = [
        (block, compute)
        for block, compute in candidates
        if calibration.kvcache_smem_bytes(
            block,
            1,
            batch=SHAPE["batch"],
            capacity=SHAPE["capacity"],
            page_size=None,
            append=True,
        )
        <= budget
    ]
    expected = [
        {"block_kv": int(block), "block_kv_compute": int(compute)}
        for block, compute in fast
    ]
    assert contiguous_op.OP.legal(SHAPE) == expected
    assert expected
    chosen = calibration.choose_contiguous_kvcache_config(
        batch=SHAPE["batch"],
        page_size=None,
        capacity=SHAPE["capacity"],
        num_query_heads=SHAPE["num_query_heads"],
        num_kv_heads=SHAPE["num_kv_heads"],
        head_dim=SHAPE["head_dim"],
        dtype=SHAPE["dtype"],
        append=True,
        device_name=SHAPE["device_name"],
        sliding_window=None,
    )
    assert {
        "block_kv": chosen[0],
        "block_kv_compute": chosen[1],
    } in expected


def test_legal_declines_off_domain():
    assert contiguous_op.OP.legal(dict(SHAPE, batch=1)) == []
    assert contiguous_op.OP.legal(dict(SHAPE, head_dim=64)) == []
    assert contiguous_op.OP.legal(dict(SHAPE, page_size=128)) == []
    assert contiguous_op.OP.legal(dict(SHAPE, sliding_window=128)) == []
    assert contiguous_op.OP.legal(dict(SHAPE, device_name="TPU v7")) == []


def test_features_reconstruct_the_production_cost():
    con = constants()
    terms = contiguous_op.OP.features(SHAPE, CONFIG)
    rebuilt = (
        con.c_item * terms["items"]
        + con.c_full_fragment * terms["full"]
        + con.c_partial_fragment * terms["partial"]
        + con.c_key * terms["keys"]
        + con.c_occ_item * terms["occ_item"]
        + con.c_occ_stage * terms["occ_stage"]
    )
    expected = calibration.contiguous_config_cost(
        CONFIG["block_kv"],
        CONFIG["block_kv_compute"],
        batch=SHAPE["batch"],
        capacity=SHAPE["capacity"],
        num_query_heads=SHAPE["num_query_heads"],
        head_dim=SHAPE["head_dim"],
        constants=con,
        append=True,
        num_kv_heads=SHAPE["num_kv_heads"],
        kv_itemsize=2,
    )
    assert rebuilt == pytest.approx(expected, rel=1e-12)


def test_features_accept_an_offline_prior():
    bases = (fixed(1024.0),)
    terms = contiguous_op.OP.features(dict(SHAPE, bases=bases), CONFIG)
    items, full, partial, keys = calibration.prior_contiguous_feature_terms(
        CONFIG["block_kv"],
        CONFIG["block_kv_compute"],
        batch=SHAPE["batch"],
        capacity=SHAPE["capacity"],
        bases=bases,
        append=True,
    )
    assert terms["items"] == pytest.approx(items)
    assert terms["full"] == pytest.approx(full)
    assert terms["partial"] == pytest.approx(partial)
    assert terms["keys"] == pytest.approx(
        SHAPE["num_query_heads"] * SHAPE["head_dim"] * keys
    )


def test_predict_features_pin_the_canonical_prior_and_ignore_bases():
    base = contiguous_op.OP.predict_features(SHAPE, CONFIG)
    other = dict(SHAPE, bases=(fixed(1.0),))
    assert contiguous_op.OP.predict_features(other, CONFIG) == base
    assert contiguous_op.OP.features(other, CONFIG) != base


def test_render_prices_round_trips():
    weights = {
        key: float(index + 1)
        for index, key in enumerate(contiguous_op.OP.feature_keys)
    }
    text = contiguous_op.OP.render_prices(weights, {})
    namespace = {
        "ContiguousKvcacheCostConstants": (
            calibration.ContiguousKvcacheCostConstants
        )
    }
    exec(text, namespace)  # noqa: S102 - generated literal, not user input
    model = namespace["CONTIGUOUS_CALIBRATION"]["TPU v6"]["bfloat16"]
    assert isinstance(model, calibration.ContiguousKvcacheCostConstants)
    assert model.c_item == weights["items"]
    assert model.c_full_fragment == weights["full"]
    assert model.c_partial_fragment == weights["partial"]
    assert model.c_key == weights["keys"]
    assert model.c_occ_item == weights["occ_item"]
    assert model.c_occ_stage == weights["occ_stage"]
    original = constants()
    assert model.max_block_kv == original.max_block_kv
    assert model.vmem_fraction == original.vmem_fraction
    assert model.smem_budget_fraction == original.smem_budget_fraction
    assert model.calibrated_on == original.calibrated_on


def test_price_source_markers_pair():
    source = contiguous_op.OP.price_source()
    root = pathlib.Path(__file__).resolve().parents[2]
    text = (root / source.path).read_text()
    assert text.count(source.begin_marker) == 1
    assert text.count(source.end_marker) == 1
    begin = text.index(source.begin_marker)
    end = text.index(source.end_marker)
    assert begin < end
    assert "CONTIGUOUS_CALIBRATION" in text[begin:end]


def test_registered():
    assert "kvcache_contiguous" in ops.names()
    assert ops.get("kvcache_contiguous") is contiguous_op.OP
