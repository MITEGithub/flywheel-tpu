"""The ragged (varlen) dense-forward heuristic: counts, lattice, chooser.

All host-side: no TPU build or measurement.
"""

import math

import pytest

from flywheel_tpu.length_prior import LengthBase, LengthComponent
from flywheel_tpu.softmax_attention import fwd_block_heuristic as fwd

CHIP = "TPU v6e"
DTYPE = "bfloat16"


def naive_counts(length, delta, bq, bkv, bkvc, causal):
    """Brute-force per-q-block (tiles, live, q_pad) for one sequence."""
    if length <= 0:
        return 0, 0, 0
    padded = length + delta
    blocks = math.ceil(padded / bq)
    tiles = live = 0
    for j in range(blocks):
        if causal:
            x = delta + min(length, (j + 1) * bq - delta)
        else:
            x = padded
        tiles += max(1, math.ceil(x / bkv))
        live += max(1, math.ceil(x / bkvc))
    return blocks, tiles, live, blocks * bq - padded


@pytest.mark.parametrize(
    "length,delta,bq,bkv,bkvc,causal",
    [
        (1, 0, 512, 512, 512, True),
        (100, 3, 512, 512, 256, True),
        (513, 5, 512, 256, 128, True),
        (2048, 7, 1024, 512, 256, True),
        (5000, 1, 2048, 256, 128, True),
        (777, 4, 512, 512, 512, True),
        (5000, 2, 1024, 512, 256, False),
        (601, 6, 512, 256, 128, False),
    ],
)
def test_seq_counts_match_the_per_block_schedule(
    length, delta, bq, bkv, bkvc, causal
):
    got = fwd._varlen_seq_counts(
        length=length,
        delta=delta,
        block_q=bq,
        block_kv=bkv,
        block_kv_compute=bkvc,
        causal=causal,
    )
    assert got == pytest.approx(
        naive_counts(length, delta, bq, bkv, bkvc, causal)
    )


def test_exact_feature_terms_sum_the_naive_counts():
    lengths = [1, 513, 2048, 777, 4096, 33]
    config = fwd.FwdBlockConfig(
        block_q=1024,
        block_kv=1024,
        block_q_compute=256,
        block_kv_compute=256,
        num_stages=2,
        head_fold=2,
        qkv_layout="head_dim_minor",
        transposed_pv=False,
    )
    terms = fwd.varlen_feature_terms_for_lengths(
        lengths=lengths,
        num_heads=16,
        num_kv_heads=16,
        head_dim=128,
        config=config,
        causal=True,
    )
    q_blocks = tiles = live = pad = 0
    start = 0
    for length in lengths:
        delta = start % fwd.VARLEN_SUBLANE_ALIGN
        b, t, l, p = naive_counts(
            length, delta, config.block_q, config.block_kv,
            config.block_kv_compute, True,
        )
        q_blocks += b
        tiles += t
        live += l
        pad += p
        start += length
    groups = 16 / config.head_fold
    width = fwd._varlen_width(
        128, config.block_q, config.block_q_compute,
        config.block_kv, config.block_kv_compute,
    )
    assert terms["program"] == pytest.approx(groups * q_blocks / 1e3)
    # tiles is per query head, not per head group: the fold is priced by
    # the span lattice, not by shrinking the tile count.
    assert terms["tiles"] == pytest.approx(16 * tiles / 1e3)
    assert terms["q_dma"] == pytest.approx(
        sum(lengths) * 16 * 128 / fwd.VARLEN_WEIGHT_SCALE
    )
    assert terms["kv_dma"] == pytest.approx(
        tiles * config.block_kv * 16 * 128 / fwd.VARLEN_WEIGHT_SCALE
    )
    assert terms["mma"] == pytest.approx(
        2 * 16 * 128 * config.block_q * config.block_kv_compute * live
        * width / fwd.VARLEN_MATH_SCALE
    )
    assert terms["pad"] == pytest.approx(
        pad * 16 * 128 / fwd.VARLEN_WEIGHT_SCALE
    )
    assert terms["processed"] == pytest.approx(
        q_blocks * config.block_q * 16 / fwd.VARLEN_WEIGHT_SCALE
    )


def test_expected_terms_use_the_prior_offset_for_a_fixed_length():
    length = 1500
    nseqs = 8
    config = fwd.FwdBlockConfig(
        block_q=512,
        block_kv=512,
        block_q_compute=256,
        block_kv_compute=512,
        num_stages=2,
        head_fold=1,
        qkv_layout="head_dim_minor",
        transposed_pv=False,
    )
    bases = (
        LengthBase(
            "fixed", 1.0, length, (LengthComponent(1.0, length, cv=0.0),)
        ),
    )
    terms = fwd.varlen_expected_feature_terms(
        num_tokens=nseqs * length,
        nseqs=nseqs,
        num_heads=8,
        num_kv_heads=8,
        head_dim=128,
        config=config,
        causal=True,
        bases=bases,
    )
    b, t, l, p = naive_counts(
        length,
        fwd.VARLEN_EXPECTED_ALIGN_OFFSET,
        config.block_q,
        config.block_kv,
        config.block_kv_compute,
        True,
    )
    assert terms["program"] == pytest.approx(8 * nseqs * b / 1e3)
    assert terms["tiles"] == pytest.approx(8 * nseqs * t / 1e3)
    assert terms["pad"] == pytest.approx(
        nseqs * p * 8 * 128 / fwd.VARLEN_WEIGHT_SCALE
    )


def test_width_factor_prices_compute_tiles_and_span_separately():
    # Measured on v6e: d128 pays for the smaller compute tiles; d128/d256
    # prefer the wider span beyond what the additive work terms say; d64 is
    # flat on both. The two effects must be separable.
    wide = fwd._varlen_width(128, 1024, 512, 1024, 512)
    small = fwd._varlen_width(128, 1024, 256, 1024, 256)
    assert small > wide
    # Same tiles, wider span: d128 gets cheaper, d256 cheaper still.
    span1 = fwd._varlen_width(128, 1024, 256, 1024, 256)
    span2 = fwd._varlen_width(128, 2048, 256, 2048, 256)
    assert span2 < span1
    span1 = fwd._varlen_width(256, 1024, 512, 1024, 512)
    span2 = fwd._varlen_width(256, 2048, 512, 2048, 512)
    assert span2 < span1
    assert fwd._varlen_width(64, 1024, 512, 1024, 512) == pytest.approx(
        fwd._varlen_width(64, 1024, 256, 1024, 256)
    )
    assert fwd._varlen_width(64, 1024, 512, 1024, 512) == pytest.approx(
        fwd._varlen_width(64, 2048, 512, 2048, 512)
    )


def test_expected_terms_decline_empty_batches():
    config = fwd.FwdBlockConfig(512, 512, 256, 512, 2, 1, "head_dim_minor", False)
    with pytest.raises(ValueError):
        fwd.varlen_expected_feature_terms(
            num_tokens=0, nseqs=0, num_heads=8, num_kv_heads=8, head_dim=128,
            config=config, causal=True,
        )


@pytest.mark.parametrize(
    "heads,kv_heads,dim,expected",
    [
        (16, 16, 128, 10),
        (16, 16, 64, 5),
        (16, 16, 256, 10),
        (32, 8, 128, 10),
    ],
)
def test_candidate_lattice_size(heads, kv_heads, dim, expected):
    points = fwd.varlen_candidates(
        num_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=dim,
        head_dim_v=dim,
        causal=True,
        max_seqlen=8192,
        padded_total=16384,
    )
    assert len(points) == expected
    for config in points:
        assert config.block_q == config.block_kv
        assert config.qkv_layout == "head_dim_minor"
        assert config.transposed_pv is False
        assert config.num_stages == 2
        assert 2 * config.block_q_compute <= config.block_q
        assert config.block_q % config.block_kv_compute == 0


def test_candidate_fold_follows_the_measured_table():
    points = fwd.varlen_candidates(
        num_heads=16,
        num_kv_heads=16,
        head_dim=128,
        head_dim_v=128,
        causal=True,
        max_seqlen=8192,
        padded_total=16384,
    )
    folds = {config.block_q: config.head_fold for config in points}
    assert folds == {2048: 1, 1024: 2, 512: 8}
    noncausal = fwd.varlen_candidates(
        num_heads=16,
        num_kv_heads=16,
        head_dim=128,
        head_dim_v=128,
        causal=False,
        max_seqlen=8192,
        padded_total=16384,
    )
    assert {config.block_q: config.head_fold for config in noncausal}[1024] == 4
    # The 2026-12-09 varlen sweep measured fold 8/2 for d64/d256 too, which
    # the shared dispatch table does not list. Those entries are causal-only.
    for dim in (64, 256):
        causal = fwd.varlen_candidates(
            num_heads=16,
            num_kv_heads=16,
            head_dim=dim,
            head_dim_v=dim,
            causal=True,
            max_seqlen=8192,
            padded_total=16384,
        )
        assert {config.block_q: config.head_fold for config in causal} == {
            2048: 1,
            1024: 2,
            512: 8,
        }
        noncausal = fwd.varlen_candidates(
            num_heads=16,
            num_kv_heads=16,
            head_dim=dim,
            head_dim_v=dim,
            causal=False,
            max_seqlen=8192,
            padded_total=16384,
        )
        assert {config.block_q: config.head_fold for config in noncausal} == {
            2048: 1,
            1024: 1,
            512: 1,
        }


def test_candidate_span_is_capped_by_max_seqlen_and_total():
    points = fwd.varlen_candidates(
        num_heads=16,
        num_kv_heads=16,
        head_dim=128,
        head_dim_v=128,
        causal=True,
        max_seqlen=700,
        padded_total=4096,
    )
    # next_pow2(700) = 1024, so 2048 is out.
    assert {config.block_q for config in points} == {512, 1024}
    assert (
        fwd.varlen_candidates(
            num_heads=16, num_kv_heads=16, head_dim=128, head_dim_v=128,
            causal=True, max_seqlen=8192, padded_total=256,
        )
        == ()
    )


@pytest.mark.parametrize(
    "overrides,ok",
    [
        ({}, True),
        ({"head_dim": 96, "head_dim_v": 96}, False),
        ({"num_tokens": 0}, False),
        ({"nseqs": 0}, False),
        ({"max_seqlen": 0}, False),
        ({"max_seqlen": 200000}, False),
        ({"padded_total": 256}, False),
        ({"num_heads": 0}, False),
        ({"head_dim_v": 64}, False),
        ({"causal": False}, False),
        ({"num_tokens": 16 * 256}, False),
        ({"num_tokens": 16 * 16384, "padded_total": 131072}, False),
        ({"nseqs": 2, "num_tokens": 2 * 2048}, False),
        ({"nseqs": 128, "num_tokens": 128 * 2048}, False),
        ({"padded_total": 262144}, False),
    ],
)
def test_domain(overrides, ok):
    kwargs = dict(
        num_tokens=16 * 2048,
        nseqs=16,
        num_heads=16,
        num_kv_heads=16,
        head_dim=128,
        head_dim_v=128,
        causal=True,
        max_seqlen=8192,
        padded_total=32768,
        lengths=None,
    )
    kwargs.update(overrides)
    assert fwd.varlen_fits_domain(**kwargs) is ok


def _weights(**overrides):
    values = dict(
        device=CHIP,
        dtype=DTYPE,
        const=0.0,
        program=1.0,
        tiles=1.0,
        q_dma=1.0,
        kv_dma=1.0,
        mma=1.0,
        pad=1.0,
    )
    values.update(overrides)
    return fwd.VarlenFwdCostWeights(**values)


def _choose(weights, **overrides):
    kwargs = dict(
        num_tokens=16 * 2048,
        nseqs=16,
        num_heads=16,
        num_kv_heads=16,
        head_dim=128,
        head_dim_v=128,
        causal=True,
        max_seqlen=8192,
        padded_total=32768,
        chip=CHIP,
        dtype=DTYPE,
    )
    kwargs.update(overrides)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(
            fwd.VARLEN_CALIBRATION, CHIP, {DTYPE: weights}
        )
        return fwd.choose_fwd_varlen_block_config(**kwargs)


def test_choose_requires_calibration():
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(fwd.VARLEN_CALIBRATION, CHIP, {})
        assert (
            fwd.choose_fwd_varlen_block_config(
                num_tokens=16 * 2048,
                nseqs=16,
                num_heads=16,
                num_kv_heads=16,
                head_dim=128,
                head_dim_v=128,
                causal=True,
                max_seqlen=8192,
                padded_total=32768,
                chip=CHIP,
            )
            is None
        )


def test_deployed_calibration_selects_inside_the_measured_domain():
    weights = fwd.VARLEN_CALIBRATION[CHIP][DTYPE]
    assert weights.mma > 0 and weights.processed > 0
    kwargs = dict(
        num_tokens=16 * 2048,
        nseqs=16,
        num_heads=16,
        num_kv_heads=16,
        head_dim=128,
        head_dim_v=128,
        causal=True,
        max_seqlen=8192,
        padded_total=32768,
        chip=CHIP,
        dtype=DTYPE,
    )
    chosen = fwd.choose_fwd_varlen_block_config(**kwargs)
    assert chosen is not None
    points = fwd.varlen_candidates(
        num_heads=16, num_kv_heads=16, head_dim=128, head_dim_v=128,
        causal=True, max_seqlen=8192, padded_total=32768,
    )
    assert chosen in points
    # Outside the measured domain the chooser declines rather than extrapolate.
    assert fwd.choose_fwd_varlen_block_config(
        **{**kwargs, "causal": False}
    ) is None
    assert fwd.choose_fwd_varlen_block_config(
        **{**kwargs, "nseqs": 2, "num_tokens": 2 * 2048}
    ) is None


def test_choose_is_the_lattice_argmin():
    weights = _weights()
    chosen = _choose(weights)
    points = fwd.varlen_candidates(
        num_heads=16, num_kv_heads=16, head_dim=128, head_dim_v=128,
        causal=True, max_seqlen=8192, padded_total=32768,
    )
    assert chosen in points
    costs = {
        config: weights.cost(
            num_tokens=16 * 2048,
            nseqs=16,
            num_heads=16,
            num_kv_heads=16,
            head_dim=128,
            config=config,
            causal=True,
            bases=fwd.bases_at_mean(2048),
        )
        for config in points
    }
    assert costs[chosen] == min(costs.values())


def test_choose_pad_price_shrinks_the_span():
    # A very expensive pad term should reject the large blocks, whose short
    # sequences waste a whole block each.
    chosen = _choose(_weights(pad=1e6, program=0.0, tiles=0.0, kv_dma=0.0))
    assert chosen.block_q == 512


def test_choose_exact_lengths_path_is_used():
    lengths = [1, 4096, 512, 33, 2048, 777, 64, 900]
    weights = _weights()
    chosen = _choose(
        weights, nseqs=len(lengths), num_tokens=sum(lengths), lengths=lengths
    )
    points = fwd.varlen_candidates(
        num_heads=16, num_kv_heads=16, head_dim=128, head_dim_v=128,
        causal=True, max_seqlen=max(lengths), padded_total=sum(lengths),
    )
    costs = {
        config: weights.cost(
            num_tokens=sum(lengths),
            nseqs=len(lengths),
            num_heads=16,
            num_kv_heads=16,
            head_dim=128,
            config=config,
            causal=True,
            lengths=lengths,
        )
        for config in points
    }
    assert chosen in points
    assert costs[chosen] == min(costs.values())


def test_max_conditioned_prior_favours_heavy_tails_and_sums_to_one():
    from flywheel_tpu.length_prior import bases_at_mean, bases_at_mean_given_max

    flat = bases_at_mean_given_max(2048, 2048, 16, capacity=32768)
    assert sum(base.weight for base in flat) == pytest.approx(1.0)
    flat_weights = {base.name.split("@")[0]: base.weight for base in flat}

    spiky = bases_at_mean_given_max(2048, 32663, 16, capacity=32768)
    assert sum(base.weight for base in spiky) == pytest.approx(1.0)
    spiky_weights = {base.name.split("@")[0]: base.weight for base in spiky}

    # The observed maximum moves mass between families, away from the
    # unconditional shape split.
    baseline = {base.name.split("@")[0]: base.weight
                for base in bases_at_mean(2048)}
    assert sum(baseline.values()) == pytest.approx(1.0)
    assert flat_weights["lognormal_cv1.5"] != pytest.approx(
        baseline["lognormal_cv1.5"]
    )
    assert flat_weights["lognormal_cv1.5"] < spiky_weights["lognormal_cv1.5"]
    assert flat_weights["pareto_mix"] > spiky_weights["pareto_mix"]
