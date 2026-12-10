"""The ragged dense-forward adapter uses the production varlen cost."""

from __future__ import annotations

import pathlib

import pytest

from flywheel_tpu.heuristic_tool import contract, ops
from flywheel_tpu.heuristic_tool.ops import fwd_varlen as varlen_op
from flywheel_tpu.length_prior import LengthBase, LengthComponent
from flywheel_tpu.softmax_attention import fwd_block_heuristic as fwd

SHAPE = {
    "num_tokens": 8192,
    "nseqs": 4,
    "num_heads": 8,
    "num_kv_heads": 8,
    "head_dim": 128,
    "head_dim_v": 128,
    "causal": True,
    "max_seqlen": 4096,
    "padded_total": 8192,
    "device_name": "TPU v6e",
    "dtype": "bfloat16",
    "lengths": [4096, 2048, 1024, 1024],
}


def fixed(mean):
    return LengthBase(
        "fixed", 1.0, mean, (LengthComponent(1.0, mean, cv=0.0),)
    )


def one_config():
    legal = varlen_op.OP.legal(SHAPE)
    assert legal
    return legal[0]


def test_contract_surface():
    op = varlen_op.OP
    assert contract.validate(op) is op
    assert op.name == "fwd_varlen"
    assert op.chip_dtype_key == ("TPU v6e", "bfloat16")
    assert op.feature_keys == (
        "const",
        "program",
        "tiles",
        "q_dma",
        "kv_dma",
        "mma",
        "pad",
        "processed",
    )
    terms = op.features(SHAPE, one_config())
    assert tuple(terms) == op.feature_keys


def test_legal_matches_production_candidates():
    expected = [
        varlen_op._config_dict(point)
        for point in fwd.varlen_candidates(
            num_heads=SHAPE["num_heads"],
            num_kv_heads=SHAPE["num_kv_heads"],
            head_dim=SHAPE["head_dim"],
            head_dim_v=SHAPE["head_dim_v"],
            causal=True,
            max_seqlen=SHAPE["max_seqlen"],
            padded_total=SHAPE["padded_total"],
        )
    ]
    assert varlen_op.OP.legal(SHAPE) == expected
    chosen = fwd.choose_fwd_varlen_block_config(
        num_tokens=SHAPE["num_tokens"],
        nseqs=SHAPE["nseqs"],
        num_heads=SHAPE["num_heads"],
        num_kv_heads=SHAPE["num_kv_heads"],
        head_dim=SHAPE["head_dim"],
        head_dim_v=SHAPE["head_dim_v"],
        causal=True,
        max_seqlen=SHAPE["max_seqlen"],
        padded_total=SHAPE["padded_total"],
        chip="TPU v6e",
    )
    assert varlen_op._config_dict(chosen) in expected


def test_legal_declines_off_domain():
    assert varlen_op.OP.legal(dict(SHAPE, causal=False)) == []
    assert varlen_op.OP.legal(dict(SHAPE, head_dim=32, head_dim_v=32)) == []
    assert varlen_op.OP.legal(dict(SHAPE, device_name="TPU v7")) == []
    assert varlen_op.OP.legal(dict(SHAPE, lengths=[1, 1, 1, 1])) == []


def test_features_price_the_realized_split():
    config = one_config()
    terms = varlen_op.OP.features(SHAPE, config)
    weights = fwd.VARLEN_CALIBRATION["TPU v6e"]["bfloat16"]
    rebuilt = sum(getattr(weights, key) * terms[key] for key in terms)
    expected = weights.cost(
        num_tokens=SHAPE["num_tokens"],
        nseqs=SHAPE["nseqs"],
        num_heads=SHAPE["num_heads"],
        num_kv_heads=SHAPE["num_kv_heads"],
        head_dim=SHAPE["head_dim"],
        config=varlen_op._config(config),
        causal=True,
        lengths=tuple(SHAPE["lengths"]),
    )
    assert rebuilt == pytest.approx(expected, rel=1e-12)


def test_predict_features_ignore_lengths_and_bases():
    config = one_config()
    deployed = varlen_op.OP.predict_features(SHAPE, config)
    without = dict(SHAPE)
    without.pop("lengths")
    assert varlen_op.OP.predict_features(without, config) == deployed
    assert varlen_op.OP.predict_features(
        dict(SHAPE, bases=(fixed(64.0),)), config
    ) == deployed
    # The realized split is priced only by features.
    assert varlen_op.OP.features(SHAPE, config) != deployed
    # A static shape with no split uses the same deployment prior.
    assert varlen_op.OP.features(without, config) == deployed


def test_render_prices_round_trips():
    weights = {
        key: float(index + 1)
        for index, key in enumerate(varlen_op.OP.feature_keys)
    }
    text = varlen_op.OP.render_prices(weights, {})
    namespace = {"VarlenFwdCostWeights": fwd.VarlenFwdCostWeights}
    exec(text, namespace)  # noqa: S102 - generated literal, not user input
    model = namespace["VARLEN_CALIBRATION"]["TPU v6e"]["bfloat16"]
    assert isinstance(model, fwd.VarlenFwdCostWeights)
    for key, value in weights.items():
        assert getattr(model, key) == value


def test_price_source_markers_pair():
    source = varlen_op.OP.price_source()
    root = pathlib.Path(__file__).resolve().parents[2]
    text = (root / source.path).read_text()
    assert text.count(source.begin_marker) == 1
    assert text.count(source.end_marker) == 1
    begin = text.index(source.begin_marker)
    end = text.index(source.end_marker)
    assert begin < end
    assert "VARLEN_CALIBRATION" in text[begin:end]


def test_registered():
    assert "fwd_varlen" in ops.names()
    assert ops.get("fwd_varlen") is varlen_op.OP
