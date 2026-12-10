"""The dense backward adapter: contract, lattice, feature mapping, write-back."""

from __future__ import annotations

import pathlib

import pytest

from flywheel_tpu.heuristic_tool import contract, ops
from flywheel_tpu.heuristic_tool.ops import bwd as bwd_op
from flywheel_tpu.softmax_attention import bwd_block_heuristic as bwd

SHAPE = {"num_heads": 128, "seq_len": 4096, "head_dim": 64}
FOLD_SHAPE = {"num_heads": 128, "seq_len": 512, "head_dim": 64}


def _config(block_q=1024, block_kv=1024, block_kv_compute=256, fold=1):
    return {
        "block_q": block_q,
        "block_kv": block_kv,
        "block_kv_compute": block_kv_compute,
        "block_q_compute": block_q,
        "num_stages": 2,
        "head_fold": fold,
    }


def test_contract_surface():
    op = bwd_op.OP
    assert contract.validate(op) is op
    assert op.name == "bwd"
    assert op.chip_dtype_key == ("TPU v6", "bfloat16")
    assert op.feature_keys == bwd_op.FEATURE_KEYS
    assert len(op.feature_keys) == 9
    terms = op.features(SHAPE, _config())
    assert tuple(terms) == op.feature_keys


def test_legal_matches_the_reduced_lattice():
    expected = bwd.candidates(
        num_heads=128, seq_len=4096, head_dim=64, causal=True
    )
    legal = bwd_op.OP.legal(SHAPE)
    assert legal == [
        {
            "block_q": point.block_sizes.block_q,
            "block_kv": point.block_sizes.block_kv,
            "block_kv_compute": point.block_sizes.block_kv_compute,
            "block_q_compute": point.block_sizes.block_q_compute,
            "num_stages": point.block_sizes.num_stages,
            "head_fold": point.head_fold,
        }
        for point in expected
    ]
    assert legal


def test_fold_region_is_a_single_legal_point():
    legal = bwd_op.OP.legal(FOLD_SHAPE)
    assert len(legal) == 1
    assert legal[0]["block_q"] == 512
    assert legal[0]["head_fold"] in (8, 4)


def test_legal_declines_off_domain():
    assert bwd_op.OP.legal({**SHAPE, "head_dim": 96}) == []
    assert bwd_op.OP.legal({**SHAPE, "seq_len": 256}) == []
    assert bwd_op.OP.legal({**SHAPE, "kv_seq_len": 2048}) == []
    assert bwd_op.OP.legal({**SHAPE, "dtype": "float32"}) == []


def test_features_match_the_model_and_map_penalty_keys():
    config = _config()
    terms = bwd_op.OP.features(SHAPE, config)
    expected = bwd.TPU_V6_BF16.feature_terms(
        num_heads=128,
        seq_len=4096,
        head_dim=64,
        causal=True,
        fold=1,
        block_q=1024,
        block_kv=1024,
        block_kv_compute=256,
    )
    assert terms == expected
    # The feature key and the dataclass field are not the same spelling.
    assert "compute_underfill" in terms
    assert "compute_d64_overflow" in terms


def test_features_accept_the_list_form():
    as_list = [bwd_op.DEFAULT_CONFIG[key] for key in bwd_op._CONFIG_KEYS]
    assert bwd_op.OP.features(SHAPE, as_list) == bwd_op.OP.features(
        SHAPE, _config()
    )


def test_render_prices_round_trips_with_structural_constants():
    weights = {
        key: float(index + 1)
        for index, key in enumerate(bwd_op.OP.feature_keys)
    }
    text = bwd_op.OP.render_prices(weights, {})
    namespace: dict = {"BwdBlockHeuristic": bwd.BwdBlockHeuristic}
    exec(text, namespace)  # noqa: S102 - generated literal, not user input
    model = namespace["TPU_V6_BF16"]
    assert isinstance(model, bwd.BwdBlockHeuristic)
    for key in bwd_op.OP.feature_keys:
        assert getattr(model, bwd_op._FIELD[key]) == weights[key]
    # Structural constants survive unchanged.
    assert model.fold_underfill == bwd.TPU_V6_BF16.fold_underfill
    assert model.fold_overflow == bwd.TPU_V6_BF16.fold_overflow
    assert model.d64_threshold == bwd.TPU_V6_BF16.d64_threshold


def test_price_source_markers_exist_in_the_copied_module():
    source = bwd_op.OP.price_source()
    root = pathlib.Path(__file__).resolve().parents[2]
    text = (root / source.path).read_text()
    assert text.count(source.begin_marker) == 1
    assert text.count(source.end_marker) == 1


def test_registered():
    assert "bwd" in ops.names()
    assert ops.get("bwd") is bwd_op.OP
