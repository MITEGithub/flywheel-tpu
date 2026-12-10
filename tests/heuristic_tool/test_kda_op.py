"""The KDA operator adapter: contract surface, ragged terms, price write-back."""

from __future__ import annotations

import math
import pathlib

import pytest

from flywheel_tpu.heuristic_tool import contract, ops
from flywheel_tpu.heuristic_tool.ops import kda as kda_op
from flywheel_tpu.linear_attention import kda_block_heuristic as kda
from flywheel_tpu.linear_attention import kda_varlen_offline

SHAPE = {
    "nseqs": 8,
    "lengths": [4096] * 8,
    "n_kq": 16,
    "n_v": 16,
    "d_k": 128,
    "d_v": 128,
    "kernel_size": 4,
}
SPIKY = {
    "nseqs": 8,
    "lengths": [4095] * 7 + [7],
    "n_kq": 16,
    "n_v": 16,
    "d_k": 128,
    "d_v": 128,
    "kernel_size": 4,
}
LEGACY = {
    "nseqs": 1,
    "seq": 4096,
    "n_kq": 16,
    "n_v": 16,
    "d_k": 128,
    "d_v": 128,
    "kernel_size": 4,
}


def test_contract():
    op = kda_op.OP
    assert contract.validate(op) is op
    assert op.name == "kda"
    assert op.chip_dtype_key == ("TPU v6", "bfloat16")
    assert op.default_config == (128, 64)
    assert len(op.feature_keys) == 8
    terms = op.features(SHAPE, {"tile": 128, "chunk": 64})
    assert tuple(terms) == op.feature_keys
    assert set(terms) == set(op.feature_keys)


def test_legal_uses_static_production_candidates():
    """legal() is the deployment lattice: static inputs, no split or bases."""
    kwargs = kda_op._static_kwargs(SHAPE)
    expected = kda.candidates(**kwargs)
    assert kda_op.OP.legal(SHAPE) == [
        {"tile": int(tile), "chunk": int(chunk)} for tile, chunk in expected
    ]


def test_legal_lattice_returns_dicts():
    points = kda_op.OP.legal(SHAPE)
    assert points
    for config in points:
        assert set(config) == {"tile", "chunk"}
        assert isinstance(config["tile"], int)
        assert config["tile"] % config["chunk"] == 0
        assert config["chunk"] > 0


def test_features_prices_exact_measured_lengths():
    """features() is the offline exact pricing of the measured split."""
    terms = kda_op.OP.features(SPIKY, [128, 64])
    expected = kda_varlen_offline.feature_terms_for_lengths(
        lengths=SPIKY["lengths"],
        nseqs=SPIKY["nseqs"],
        n_kq=SPIKY["n_kq"],
        n_v=SPIKY["n_v"],
        d_k=SPIKY["d_k"],
        d_v=SPIKY["d_v"],
        kernel_size=SPIKY["kernel_size"],
        tile=128,
        chunk=64,
    )
    assert terms == expected


def test_features_tiles_match_offline_exact_tile_count():
    tile, chunk = 128, 64
    terms = kda_op.OP.features(SPIKY, [tile, chunk])
    tiles, _steps, _pad = kda_varlen_offline.exact_tile_step_pad(
        SPIKY["lengths"], tile, chunk
    )
    assert terms["tiles"] == pytest.approx(tiles / 1e3)


def test_adapter_never_passes_split_or_bases_to_production(monkeypatch):
    """The adapter may not feed lengths/bases/max_len to production."""
    calls: list[tuple[str, dict]] = []
    production_candidates = kda.candidates
    production_expected = kda.expected_feature_terms

    def spy_candidates(**kwargs):
        calls.append(("candidates", kwargs))
        return production_candidates(**kwargs)

    def spy_expected(**kwargs):
        calls.append(("expected_feature_terms", kwargs))
        return production_expected(**kwargs)

    monkeypatch.setattr(kda, "candidates", spy_candidates)
    monkeypatch.setattr(kda, "expected_feature_terms", spy_expected)

    kda_op.OP.legal(SPIKY)
    kda_op.OP.predict_features(SPIKY, [128, 64])

    assert calls  # legal() and predict_features() both hit production
    for name, kwargs in calls:
        assert "bases" not in kwargs, name
        assert "lengths" not in kwargs, name
        assert "max_len" not in kwargs, name


def test_predict_features_prices_the_fixed_internal_prior():
    """predict_features is exactly expected_feature_terms (no bases passed)."""
    kwargs = kda_op._static_kwargs(SPIKY)
    expected = kda.expected_feature_terms(
        num_tokens=kwargs["num_tokens"],
        nseqs=kwargs["nseqs"],
        n_kq=kwargs["n_kq"],
        n_v=kwargs["n_v"],
        d_k=kwargs["d_k"],
        d_v=kwargs["d_v"],
        kernel_size=kwargs["kernel_size"],
        tile=128,
        chunk=64,
    )
    assert kda_op.OP.predict_features(SPIKY, [128, 64]) == expected


def test_production_entry_points_reject_offline_split_inputs():
    """The compile-time-only refactor: split inputs are TypeErrors."""
    kwargs = kda_op._static_kwargs(SHAPE)
    with pytest.raises(TypeError):
        kda.candidates(**kwargs, bases=())
    with pytest.raises(TypeError):
        kda.candidates(**kwargs, lengths=SHAPE["lengths"])
    with pytest.raises(TypeError):
        kda.candidates(**kwargs, max_len=4096)
    with pytest.raises(TypeError):
        kda.fits_domain(
            **kwargs, device_name="TPU v6", dtype="bfloat16", bases=()
        )
    with pytest.raises(TypeError):
        kda.expected_feature_terms(**kwargs, tile=128, chunk=64, bases=())
    with pytest.raises(TypeError):
        kda.choose_kda_block_config(**kwargs, lengths=SHAPE["lengths"])
    with pytest.raises(TypeError):
        kda.resolve_kda_block_sizes(
            **kwargs,
            mixed_tile_size=None,
            compute_chunk_size=None,
            lengths=SHAPE["lengths"],
        )
    with pytest.raises(TypeError):
        kda.TPU_V6_BF16.feature_terms(
            **kwargs, tile=128, chunk=64, lengths=SHAPE["lengths"]
        )


def test_legacy_shape_expands_to_equal_lengths():
    """A legacy nseqs+seq shape is priced as `nseqs` equal lengths."""
    terms = kda_op.OP.features(LEGACY, [128, 64])
    expected = kda_varlen_offline.feature_terms_for_lengths(
        lengths=[4096],
        nseqs=1,
        n_kq=16,
        n_v=16,
        d_k=128,
        d_v=128,
        kernel_size=4,
        tile=128,
        chunk=64,
    )
    assert terms == expected
    assert kda_op.OP.legal(LEGACY)


def test_equal_lengths_tiles():
    length = 4096
    tiles = kda_op.OP.features(SHAPE, [128, 128])["tiles"]
    assert tiles == pytest.approx(8 * math.ceil(length / 128) / 1e3)


def test_spiky_tiles_exceed_mean_formula():
    tile = 128
    terms = kda_op.OP.features(SPIKY, [tile, 64])
    num_tokens = sum(SPIKY["lengths"])
    mean = num_tokens / SPIKY["nseqs"]
    mean_tiles = SPIKY["nseqs"] * math.ceil(mean / tile)
    assert terms["tiles"] != pytest.approx(mean_tiles / 1e3)


def test_predict_features_differs_on_spiky():
    op = kda_op.OP
    exact = op.features(SPIKY, [128, 64])
    predicted = op.predict_features(SPIKY, [128, 64])
    assert tuple(predicted) == op.feature_keys
    assert predicted["tiles"] != pytest.approx(exact["tiles"])


def test_default_prior_is_accepted():
    op = kda_op.OP
    shape = dict(SPIKY, prior="WORKLOAD_PRIOR@mean")
    assert op.predict_features(shape, [128, 64]) == op.predict_features(
        SPIKY, [128, 64]
    )


def test_render_prices_round_trips():
    weights = {
        key: float(index + 1)
        for index, key in enumerate(kda_op.OP.feature_keys)
    }
    text = kda_op.OP.render_prices(weights, {})
    for key in kda_op.OP.feature_keys:
        assert f"{key}=" in text
    namespace: dict = {"KdaBlockHeuristic": kda.KdaBlockHeuristic}
    exec(text, namespace)  # noqa: S102 - generated literal, not user input
    model = namespace["TPU_V6_BF16"]
    assert isinstance(model, kda.KdaBlockHeuristic)
    assert model.device == kda.TPU_V6_BF16.device
    assert model.dtype == kda.TPU_V6_BF16.dtype
    for key in kda_op.OP.feature_keys:
        assert getattr(model, key) == weights[key]


def test_price_source_markers_pair():
    source = kda_op.OP.price_source()
    root = pathlib.Path(__file__).resolve().parents[2]
    path = root / source.path
    assert path.exists()
    text = path.read_text()
    assert text.count(source.begin_marker) == 1
    assert text.count(source.end_marker) == 1
    begin = text.index(source.begin_marker)
    end = text.index(source.end_marker)
    assert begin < end
    assert "TPU_V6_BF16 = KdaBlockHeuristic(" in text[begin:end]


def test_registered():
    assert "kda" in ops.names()
    assert ops.get("kda") is kda_op.OP
