"""The GDN operator adapter: contract surface, ragged terms, price write-back."""

from __future__ import annotations

import math
import pathlib

import pytest

from flywheel_tpu.heuristic_tool import contract, ops
from flywheel_tpu.heuristic_tool.ops import gdn as gdn_op
from flywheel_tpu.linear_attention import gdn_block_heuristic as gdn
from flywheel_tpu.linear_attention import gdn_varlen_offline

SHAPE = {
    "nseqs": 8,
    "lengths": [4096] * 8,
    "n_kq": 8,
    "n_v": 8,
    "d_k": 128,
    "d_v": 128,
    "kernel_size": 4,
}
SPIKY = {
    "nseqs": 8,
    "lengths": [2047] * 8,
    "n_kq": 8,
    "n_v": 8,
    "d_k": 128,
    "d_v": 128,
    "kernel_size": 4,
}


def test_contract():
    op = gdn_op.OP
    assert contract.validate(op) is op
    assert op.name == "gdn"
    assert op.chip_dtype_key == ("TPU v6", "bfloat16")
    assert op.default_config == [128, 64]
    assert len(op.feature_keys) == 10
    terms = op.features(SHAPE, [128, 128])
    assert tuple(terms) == op.feature_keys
    assert set(terms) == set(op.feature_keys)


def test_legal_lattice():
    points = gdn_op.OP.legal(SHAPE)
    assert points
    for config in points:
        assert set(config) == {"tile", "chunk"}
        tile, chunk = config["tile"], config["chunk"]
        assert 128 <= tile <= 16383
        assert tile % chunk == 0
        assert chunk > 0


def test_legal_uses_static_production_candidates():
    """legal() is the deployment lattice: static inputs, no split or prior."""
    kwargs = gdn_op._static_kwargs(SHAPE)
    expected = gdn.candidates(**kwargs)
    assert gdn_op.OP.legal(SHAPE) == [
        {"tile": tile, "chunk": chunk} for tile, chunk in expected
    ]


def test_features_prices_exact_measured_lengths():
    terms = gdn_op.OP.features(SPIKY, [128, 128])
    expected = gdn_varlen_offline.feature_terms_for_lengths(
        lengths=SPIKY["lengths"],
        nseqs=SPIKY["nseqs"],
        n_kq=SPIKY["n_kq"],
        n_v=SPIKY["n_v"],
        d_k=SPIKY["d_k"],
        d_v=SPIKY["d_v"],
        kernel_size=SPIKY["kernel_size"],
        tile=128,
        chunk=128,
    )
    assert terms == expected


def test_adapter_never_passes_split_or_bases_to_production(monkeypatch):
    """The adapter may not feed lengths/bases/max_len to production."""
    calls: list[tuple[str, dict]] = []
    production_candidates = gdn.candidates
    production_fits = gdn.fits_domain
    production_expected = gdn.expected_feature_terms

    def spy_candidates(**kwargs):
        calls.append(("candidates", kwargs))
        return production_candidates(**kwargs)

    def spy_fits(**kwargs):
        calls.append(("fits_domain", kwargs))
        return production_fits(**kwargs)

    def spy_expected(**kwargs):
        calls.append(("expected_feature_terms", kwargs))
        return production_expected(**kwargs)

    monkeypatch.setattr(gdn, "candidates", spy_candidates)
    monkeypatch.setattr(gdn, "fits_domain", spy_fits)
    monkeypatch.setattr(gdn, "expected_feature_terms", spy_expected)

    gdn_op.OP.legal(SPIKY)
    gdn_op.OP.predict_features(SPIKY, [128, 128])

    assert calls  # legal() and predict_features() both hit production
    for name, kwargs in calls:
        assert "bases" not in kwargs, name
        assert "lengths" not in kwargs, name
        assert "max_len" not in kwargs, name


def test_predict_features_prices_the_fixed_internal_prior():
    """predict_features is exactly expected_feature_terms (no bases passed)."""
    kwargs = gdn_op._static_kwargs(SPIKY)
    expected = gdn.expected_feature_terms(
        num_tokens=kwargs["num_tokens"],
        nseqs=kwargs["nseqs"],
        n_kq=kwargs["n_kq"],
        n_v=kwargs["n_v"],
        d_k=kwargs["d_k"],
        d_v=kwargs["d_v"],
        kernel_size=kwargs["kernel_size"],
        tile=128,
        chunk=128,
    )
    assert gdn_op.OP.predict_features(SPIKY, [128, 128]) == expected


def test_production_entry_points_reject_offline_split_inputs():
    """The compile-time-only refactor: split inputs are TypeErrors."""
    kwargs = gdn_op._static_kwargs(SHAPE)
    with pytest.raises(TypeError):
        gdn.candidates(**kwargs, bases=())
    with pytest.raises(TypeError):
        gdn.candidates(**kwargs, lengths=SHAPE["lengths"])
    with pytest.raises(TypeError):
        gdn.candidates(**kwargs, max_len=4096)
    with pytest.raises(TypeError):
        gdn.fits_domain(
            **kwargs, device_name="TPU v6", dtype="bfloat16", bases=()
        )
    with pytest.raises(TypeError):
        gdn.expected_feature_terms(**kwargs, tile=128, chunk=128, bases=())
    with pytest.raises(TypeError):
        gdn.GdnBlockHeuristic(
            device="TPU v6",
            dtype="bfloat16",
            const=0.0,
            program=0.0,
            step=0.0,
            tile=0.0,
            dma=0.0,
            halo=0.0,
            chunk_math=0.0,
            state_math=0.0,
            conv_math=0.0,
        ).feature_terms(**kwargs, tile=128, chunk=128, lengths=SHAPE["lengths"])


def test_equal_lengths_tiles_and_steps():
    length = 4096
    nseqs = 8
    shape = dict(SHAPE, nseqs=nseqs, lengths=[length] * nseqs)
    tile, chunk = 128, 128
    assert length % tile == 0 and length % chunk == 0
    terms = gdn_op.OP.features(shape, [tile, chunk])
    assert terms["tile"] == nseqs * math.ceil(length / tile)
    assert terms["step"] == nseqs * math.ceil(length / chunk)


def test_spiky_tiles_exceed_mean_formula():
    tile, chunk = 128, 128
    terms = gdn_op.OP.features(SPIKY, [tile, chunk])
    num_tokens = sum(SPIKY["lengths"])
    mean = num_tokens / SPIKY["nseqs"]
    mean_tiles = SPIKY["nseqs"] * math.ceil(mean / tile)
    assert terms["tile"] > mean_tiles


def test_predict_features_differs_on_spiky():
    op = gdn_op.OP
    exact = op.features(SPIKY, [128, 128])
    predicted = op.predict_features(SPIKY, [128, 128])
    assert tuple(predicted) == op.feature_keys
    assert predicted["tile"] != pytest.approx(exact["tile"])


def test_default_prior_is_accepted():
    op = gdn_op.OP
    shape = dict(SPIKY, prior="WORKLOAD_PRIOR@mean")
    assert op.predict_features(shape, [128, 128]) == op.predict_features(
        SPIKY, [128, 128]
    )


def test_render_prices_round_trips():
    weights = {
        key: float(index + 1)
        for index, key in enumerate(gdn_op.OP.feature_keys)
    }
    text = gdn_op.OP.render_prices(weights, {})
    for key in gdn_op.OP.feature_keys:
        assert f"{key}=" in text
    namespace: dict = {"GdnBlockHeuristic": gdn.GdnBlockHeuristic}
    exec(text, namespace)  # noqa: S102 - generated literal, not user input
    model = namespace["TPU_V6_BF16"]
    assert isinstance(model, gdn.GdnBlockHeuristic)
    assert model.device == gdn.TPU_V6_BF16.device
    assert model.dtype == gdn.TPU_V6_BF16.dtype
    for key in gdn_op.OP.feature_keys:
        assert getattr(model, key) == weights[key]


def test_price_source_markers_pair():
    source = gdn_op.OP.price_source()
    root = pathlib.Path(__file__).resolve().parents[2]
    path = root / source.path
    assert path.exists()
    text = path.read_text()
    assert text.count(source.begin_marker) == 1
    assert text.count(source.end_marker) == 1
    begin = text.index(source.begin_marker)
    end = text.index(source.end_marker)
    assert begin < end
    assert "TPU_V6_BF16 = GdnBlockHeuristic(" in text[begin:end]


def test_registered():
    assert "gdn" in ops.names()
    assert ops.get("gdn") is gdn_op.OP
