"""The paged varlen adapter: contract, static lattice, exact vs prior terms."""

from __future__ import annotations

import pytest

from flywheel_tpu.heuristic_tool import contract, ops
from flywheel_tpu.heuristic_tool.ops import paged as paged_op
from flywheel_tpu.softmax_attention import paged_block_heuristic as paged
from flywheel_tpu.softmax_attention import paged_varlen_offline as offline

SHAPE = {
    "total_q": 4096,
    "nseqs": 4,
    "max_seqlen_q": 2048,
    "max_seqlen_k": 2048,
    "page_size": 128,
    "num_q_heads": 16,
    "num_kv_heads": 2,
    "head_dim": 128,
    "capacity": 2048,
    "q_lengths": [2048, 1024, 512, 512],
    "k_lengths": [2048, 1024, 640, 512],
}

CONFIG = {
    "block_q": 512,
    "block_kv": 512,
    "block_kv_compute": 128,
    "block_q_compute": 128,
}


def test_contract_surface():
    op = paged_op.OP
    assert contract.validate(op) is op
    assert op.name == "paged"
    assert op.chip_dtype_key == ("TPU v6", "bfloat16")
    assert op.feature_keys == paged.FEATURE_KEYS
    assert len(op.feature_keys) == 7
    terms = op.features(SHAPE, CONFIG)
    assert tuple(terms) == op.feature_keys
    assert set(terms) == set(op.feature_keys)


def test_legal_matches_static_candidates():
    expected = paged.candidates(
        **paged_op._static_kwargs(SHAPE),
        has_window=False,
        return_lse=False,
        rotary_dtype=None,
        kv_dtype="bfloat16",
        capacity=SHAPE["capacity"],
    )
    legal = paged_op.OP.legal(SHAPE)
    assert legal == [paged_op._block_config(block) for block in expected]
    assert legal
    for config in legal:
        assert set(config) == {
            "block_q",
            "block_kv",
            "block_kv_compute",
            "block_q_compute",
        }


def test_legal_is_empty_off_domain():
    assert paged_op.OP.legal(dict(SHAPE, head_dim=64)) == []
    assert paged_op.OP.legal(dict(SHAPE, num_q_heads=12, num_kv_heads=2)) == []


def test_features_use_offline_exact_split():
    terms = paged_op.OP.features(SHAPE, CONFIG)
    expected = offline.feature_terms_for_lengths(
        q_lengths=tuple(SHAPE["q_lengths"]),
        k_lengths=tuple(SHAPE["k_lengths"]),
        causal=True,
        block=paged_op._config_block(CONFIG),
        num_kv_heads=SHAPE["num_kv_heads"],
        nseqs=SHAPE["nseqs"],
    )
    assert terms == expected


def test_predict_features_ignore_realized_lengths():
    op = paged_op.OP
    base = op.predict_features(SHAPE, CONFIG)
    other = dict(
        SHAPE,
        q_lengths=[1, 1, 1, 4093],
        k_lengths=[4093, 1, 1, 1],
    )
    assert op.predict_features(other, CONFIG) == base


def test_predict_features_are_the_prior_expected_terms():
    op = paged_op.OP
    expected = paged.expected_feature_terms(
        **paged_op._static_kwargs(SHAPE),
        block=paged_op._config_block(CONFIG),
        causal=True,
        has_window=False,
        capacity=SHAPE["capacity"],
    )
    assert op.predict_features(SHAPE, CONFIG) == expected


def test_legacy_shape_expands_to_equal_lengths():
    legacy = {
        key: value
        for key, value in SHAPE.items()
        if key not in ("q_lengths", "k_lengths")
    }
    expected = offline.feature_terms_for_lengths(
        q_lengths=(1024, 1024, 1024, 1024),
        k_lengths=(1024, 1024, 1024, 1024),
        causal=True,
        block=paged_op._config_block(CONFIG),
        num_kv_heads=SHAPE["num_kv_heads"],
        nseqs=SHAPE["nseqs"],
    )
    assert paged_op.OP.features(legacy, CONFIG) == expected


def test_render_prices_round_trips():
    weights = {
        key: float(index + 1)
        for index, key in enumerate(paged_op.OP.feature_keys)
    }
    text = paged_op.OP.render_prices(weights, {})
    namespace: dict = {"PagedBlockHeuristic": paged.PagedBlockHeuristic}
    exec(text, namespace)  # noqa: S102 - generated literal, not user input
    model = namespace["TPU_V6_BF16"]
    assert isinstance(model, paged.PagedBlockHeuristic)
    for key in paged_op.OP.feature_keys:
        assert getattr(model, key) == weights[key]


def test_price_source_markers_exist_in_the_copied_module():
    source = paged_op.OP.price_source()
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2]
    text = (root / source.path).read_text()
    assert text.count(source.begin_marker) == 1
    assert text.count(source.end_marker) == 1


def test_registered():
    assert "paged" in ops.names()
    assert ops.get("paged") is paged_op.OP
