"""The dense backward block heuristic: rules, lattice, cost model, chooser.

All host-side: no TPU build or measurement.
"""

import dataclasses

import pytest

from flywheel_tpu.softmax_attention import bwd_block_heuristic as bwd

DEVICE = "TPU v6"
DTYPE = "bfloat16"


def choose(seq, heads, dim, causal=True, **extra):
    return bwd.choose_bwd_config(
        num_heads=heads,
        q_seq_len=seq,
        kv_seq_len=seq,
        head_dim=dim,
        head_dim_v=dim,
        causal=causal,
        causal_offset=extra.get("causal_offset", 0),
        token_major=extra.get("token_major", False),
        device_name=extra.get("device", DEVICE),
        dtype=extra.get("dtype", DTYPE),
    )


def lattice(result):
    sizes, fold = result
    return (
        fold,
        sizes.block_q,
        sizes.block_kv,
        sizes.block_kv_compute,
        sizes.block_q_compute,
        sizes.num_stages,
    )


def test_fold_region_is_a_single_block_rule():
    assert lattice(choose(512, 128, 64)) == (8, 512, 512, 256, 512, 2)
    assert lattice(choose(1024, 128, 128)) == (8, 1024, 1024, 256, 1024, 2)
    # Fold 4 is the fallback when 8 does not divide the head count.
    assert lattice(choose(512, 12, 64))[0] == 4
    # Neither 8 nor 4 divides 3 heads: the reduced lattice declines.
    assert choose(512, 3, 64) is None


def test_general_region_picks_the_measured_block_per_causality():
    # The fit prices causal builds at block 1024 and noncausal at 2048.
    assert lattice(choose(4096, 128, 64))[:4] == (1, 1024, 1024, 256)
    assert lattice(choose(4096, 128, 64, causal=False))[:4] == (
        1,
        2048,
        2048,
        256,
    )
    assert lattice(choose(2048, 64, 256))[:4] == (1, 1024, 1024, 1024)
    assert lattice(choose(2048, 64, 256, causal=False))[:4] == (
        1,
        2048,
        2048,
        512,
    )
    # Causal flips to block 2048 at the long seq the held-out measured.
    assert lattice(choose(16384, 32, 64))[:4] == (1, 2048, 2048, 256)


def test_kv_compute_rule():
    rule = bwd._kv_compute_for
    assert rule(64, 1024, 4096, True) == 256
    assert rule(128, 2048, 4096, True) == 256
    assert rule(256, 1024, 4096, True) == 1024
    assert rule(256, 2048, 4096, True) == 512
    assert rule(256, 2048, 4096, False) == 512
    # From the fit bracket's midpoint a noncausal d256 build moves to 1024.
    assert rule(256, 2048, 8192, False) == 1024
    assert rule(256, 2048, 12288, False) == 1024
    # Causal builds keep 512 at block 2048.
    assert rule(256, 2048, 16384, True) == 512


def test_candidates_follow_the_lattice():
    points = bwd.candidates(
        num_heads=128, seq_len=4096, head_dim=64, causal=True
    )
    assert [
        (point.block_sizes.block_q, point.block_sizes.block_kv_compute)
        for point in points
    ] == [(1024, 256), (2048, 256)]
    assert all(point.head_fold == 1 for point in points)
    # A seq that only one general block divides yields a single candidate, so
    # the chooser returns it without ranking.
    only = bwd.candidates(
        num_heads=32, seq_len=3072, head_dim=128, causal=True
    )
    assert len(only) == 1
    assert only[0].block_sizes.block_q == 1024
    assert lattice(choose(3072, 32, 128))[:4] == (1, 1024, 1024, 256)


def test_cost_is_linear_in_feature_terms():
    model = bwd.TPU_V6_BF16
    kwargs = dict(
        num_heads=64,
        seq_len=4096,
        head_dim=128,
        causal=True,
        fold=1,
        block_q=1024,
        block_kv=1024,
        block_kv_compute=256,
    )
    terms = model.feature_terms(**kwargs)
    expected = (
        model.compute * terms["compute"]
        + model.underfill * terms["compute_underfill"]
        + model.overflow * terms["compute_overflow"]
        + model.d64_overflow * terms["compute_d64_overflow"]
        + model.vector * terms["vector"]
        + model.mask * terms["mask"]
        + model.dma * terms["dma"]
        + model.step * terms["steps"]
        + model.tile * terms["tiles"]
    )
    assert model.cost(**kwargs) == pytest.approx(expected)


def test_feature_terms_are_unweighted_penalties():
    # The penalty features do not carry the weights, so the fit can price
    # them: the underfill term is compute / size with size = bq * kvc / 2^20.
    model = dataclasses.replace(
        bwd.TPU_V6_BF16,
        compute=1.0,
        underfill=7.0,
        overflow=11.0,
    )
    terms = model.feature_terms(
        num_heads=1,
        seq_len=2048,
        head_dim=128,
        causal=True,
        fold=1,
        block_q=1024,
        block_kv=1024,
        block_kv_compute=256,
    )
    assert terms["compute_underfill"] == pytest.approx(
        terms["compute"] / 0.25
    )
    assert terms["compute_overflow"] == 0.0
    # A kv tile of 1024 makes a full unit and no overflow.
    full = model.feature_terms(
        num_heads=1,
        seq_len=2048,
        head_dim=128,
        causal=True,
        fold=1,
        block_q=1024,
        block_kv=1024,
        block_kv_compute=1024,
    )
    assert full["compute_overflow"] == 0.0


def test_fold_region_size_uses_the_staged_slice():
    model = bwd.TPU_V6_BF16
    terms = model.feature_terms(
        num_heads=8,
        seq_len=512,
        head_dim=64,
        causal=True,
        fold=8,
        block_q=512,
        block_kv=512,
        block_kv_compute=256,
    )
    size = 8 * 512 * 64 / bwd.SCORE_TILE_ELEMENTS
    assert terms["compute_underfill"] == pytest.approx(
        terms["compute"] / size
    )
    assert terms["steps"] == terms["tiles"] == 1  # one group


def test_chooser_declines_outside_the_domain():
    assert choose(4096, 8, 64, token_major=True) is None
    assert choose(4096, 8, 64, causal_offset=8) is None
    assert choose(4096, 8, 64, device="TPU v5", dtype=DTYPE) is None
    assert choose(4096, 8, 64, device=DEVICE, dtype="float32") is None
    assert choose(256, 8, 64) is None  # below the screened seq floor
    assert choose(32768, 8, 64) is None  # above the screened seq ceiling
    assert choose(4096, 8, 96) is None
    sizes = bwd.choose_bwd_config(
        num_heads=8,
        q_seq_len=4096,
        kv_seq_len=2048,
        head_dim=64,
        head_dim_v=64,
        causal=True,
        causal_offset=0,
        token_major=False,
        device_name=DEVICE,
        dtype=DTYPE,
    )
    assert sizes is None
