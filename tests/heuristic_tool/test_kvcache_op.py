"""The packed KV-cache decode adapter: contract, SMEM lattice, cost parity."""

from __future__ import annotations

import math
import pathlib

import pytest

from flywheel_tpu.heuristic_tool import contract, ops
from flywheel_tpu.heuristic_tool.ops import kvcache as kvcache_op
from flywheel_tpu.softmax_attention import (
    kvcache_decode_calibration as calibration,
)

# K1: the page-128 / capacity-131072 / batch-64 shape whose SMEM cliff the
# calibration was built for.
K1 = {
    "batch": 64,
    "page_size": 128,
    "capacity": 131072,
    "num_query_heads": 32,
    "num_kv_heads": 4,
    "head_dim": 128,
    "dtype": "bfloat16",
    "device_name": "TPU v6",
}
CONFIG = {"block_kv": 2048, "items_per_step": 5}


def fixed(mean):
    return calibration.LengthBase(
        "fixed",
        1.0,
        mean,
        (calibration.LengthComponent(1.0, mean, cv=0.0),),
    )


def constants():
    return calibration.CALIBRATION["TPU v6"]["bfloat16"]


def test_contract_surface():
    op = kvcache_op.OP
    assert contract.validate(op) is op
    assert op.name == "kvcache"
    assert op.chip_dtype_key == ("TPU v6", "bfloat16")
    assert op.feature_keys == ("const", "load", "steps")
    terms = op.features(K1, CONFIG)
    assert tuple(terms) == op.feature_keys
    assert set(terms) == set(op.feature_keys)


def test_legal_reproduces_the_production_smem_filter():
    con = constants()
    candidates = calibration.candidate_configs(
        batch=K1["batch"],
        page_size=K1["page_size"],
        capacity=K1["capacity"],
        num_query_heads=K1["num_query_heads"],
        num_kv_heads=K1["num_kv_heads"],
        head_dim=K1["head_dim"],
        kv_itemsize=2,
        constants=con,
    )
    budget = int(con.smem_budget_fraction * calibration.SMEM_LIMIT_BYTES)
    fast = [
        (block, items)
        for block, items in candidates
        if calibration.kvcache_smem_bytes(
            block,
            items,
            batch=K1["batch"],
            capacity=K1["capacity"],
            page_size=K1["page_size"],
            append=True,
        )
        <= budget
    ]
    expected = [
        {"block_kv": int(block), "items_per_step": int(items)}
        for block, items in fast
    ]
    assert kvcache_op.OP.legal(K1) == expected
    assert expected  # K1 has at least one fast candidate

    # Production's own pick is one of them.
    chosen = calibration.choose_packed_kvcache_config(
        batch=K1["batch"],
        page_size=K1["page_size"],
        capacity=K1["capacity"],
        num_query_heads=K1["num_query_heads"],
        num_kv_heads=K1["num_kv_heads"],
        head_dim=K1["head_dim"],
        dtype=K1["dtype"],
        append=True,
        device_name=K1["device_name"],
    )
    assert chosen == (2048, 2048, 2, 5)
    assert {"block_kv": chosen[0], "items_per_step": chosen[3]} in expected


def test_legal_declines_off_domain():
    assert kvcache_op.OP.legal(dict(K1, batch=1)) == []
    assert kvcache_op.OP.legal(dict(K1, device_name="TPU v7")) == []
    assert kvcache_op.OP.legal(dict(K1, dtype="float32")) == []


def test_features_reconstruct_the_production_cost():
    con = constants()
    terms = kvcache_op.OP.features(K1, CONFIG)
    rebuilt = (
        con.c_call * terms["const"]
        + con.a * terms["load"]
        + con.c_step * terms["steps"]
    )
    expected = calibration.config_cost(
        CONFIG["block_kv"],
        CONFIG["items_per_step"],
        batch=K1["batch"],
        capacity=K1["capacity"],
        num_kv_heads=K1["num_kv_heads"],
        head_dim=K1["head_dim"],
        constants=con,
    )
    assert math.isclose(rebuilt, expected, rel_tol=1e-12)
    # load is the KV-width-scaled staged-token count.
    load, steps = calibration.prior_load_and_steps(
        CONFIG["block_kv"],
        CONFIG["items_per_step"],
        batch=K1["batch"],
        capacity=K1["capacity"],
    )
    assert terms["load"] == pytest.approx(
        K1["num_kv_heads"] * K1["head_dim"] * load
    )
    assert terms["steps"] == pytest.approx(steps)


def test_features_accept_an_offline_prior():
    terms = kvcache_op.OP.features(dict(K1, bases=(fixed(1024.0),)), CONFIG)
    expected_load, expected_steps = calibration.prior_load_and_steps(
        CONFIG["block_kv"],
        CONFIG["items_per_step"],
        batch=K1["batch"],
        capacity=K1["capacity"],
        bases=(fixed(1024.0),),
    )
    assert terms["steps"] == pytest.approx(expected_steps)
    assert terms["load"] == pytest.approx(
        K1["num_kv_heads"] * K1["head_dim"] * expected_load
    )


def test_predict_features_pin_the_canonical_prior_and_ignore_bases():
    op = kvcache_op.OP
    base = op.predict_features(K1, CONFIG)
    # A per-cell prior on the shape must not reach deployment.
    other = dict(K1, bases=(fixed(1.0),))
    assert op.predict_features(other, CONFIG) == base
    # ... while features prices it.
    assert op.features(other, CONFIG) != base


def test_render_prices_round_trips():
    weights = {
        key: float(index + 1)
        for index, key in enumerate(kvcache_op.OP.feature_keys)
    }
    text = kvcache_op.OP.render_prices(weights, {})
    namespace: dict = {
        "KvcacheDecodeCostConstants": (
            calibration.KvcacheDecodeCostConstants
        )
    }
    exec(text, namespace)  # noqa: S102 - generated literal, not user input
    model = namespace["CALIBRATION"]["TPU v6"]["bfloat16"]
    assert isinstance(model, calibration.KvcacheDecodeCostConstants)
    assert model.a == weights["load"]
    assert model.c_step == weights["steps"]
    assert model.c_call == weights["const"]
    # The structural fields are preserved from the calibrated entry.
    original = constants()
    assert model.max_block_kv == original.max_block_kv
    assert model.vmem_fraction == original.vmem_fraction
    assert model.smem_budget_fraction == original.smem_budget_fraction
    assert model.calibrated_on == original.calibrated_on


def test_price_source_markers_pair():
    source = kvcache_op.OP.price_source()
    root = pathlib.Path(__file__).resolve().parents[2]
    text = (root / source.path).read_text()
    assert text.count(source.begin_marker) == 1
    assert text.count(source.end_marker) == 1
    begin = text.index(source.begin_marker)
    end = text.index(source.end_marker)
    assert begin < end
    assert "CALIBRATION:" in text[begin:end]


def test_registered():
    assert "kvcache" in ops.names()
    assert ops.get("kvcache") is kvcache_op.OP
