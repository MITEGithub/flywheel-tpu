"""The derived KDA prefill block heuristic: lattice, VMEM, chooser.

All host-side: no TPU build or measurement.
"""

import ast
import pathlib

import pytest

from flywheel_tpu.linear_attention import kda_block_heuristic as kda
from flywheel_tpu.linear_attention import kda_varlen_offline as offline

DEVICE = "TPU v6"
DTYPE = "bfloat16"
MIB = 2**20


def choose(nseqs, seq, n_kq=16, n_v=16, kernel_size=4, **extra):
    return kda.choose_kda_block_config(
        num_tokens=nseqs * seq,
        nseqs=nseqs,
        n_kq=n_kq,
        n_v=n_v,
        d_k=128,
        d_v=128,
        kernel_size=kernel_size,
        device_name=extra.get("device", DEVICE),
        dtype=extra.get("dtype", DTYPE),
    )


def tiles_for(nseqs, seq, n_kq=16, n_v=16, kernel_size=4):
    return kda.candidates(
        num_tokens=nseqs * seq,
        nseqs=nseqs,
        n_kq=n_kq,
        n_v=n_v,
        d_k=128,
        d_v=128,
        kernel_size=kernel_size,
    )


def brute_lattice(nseqs, seq, n_kq=16, n_v=16, kernel_size=4):
    """Every legal, VMEM-feasible point, enumerated independently of
    candidates() so a dropped point shows up as a difference."""
    num_tokens = nseqs * seq
    dim = 2 * n_kq * 128 + n_v * 128
    out = []
    for chunk in kda.PREFILL_CHUNKS:
        if not kda.chunk_legal(chunk, kernel_size):
            continue
        cap = kda.vmem_tile_cap(dim=dim, n_v=n_v, chunk=chunk)
        for tile in kda.PREFILL_TILES:
            if tile % chunk or tile > cap:
                continue
            actual = min(
                tile,
                kda.round_up(num_tokens, chunk),
                kda.round_up(seq, chunk),
            )
            if actual < chunk:
                continue
            if (actual, chunk) not in out:
                out.append((actual, chunk))
    return out


def test_chunk_legal_matches_the_launch_checks():
    for chunk in (16, 32, 48, 64, 128, 192, 256, 512):
        assert kda.chunk_legal(chunk, 4), chunk
    # Every level below the chunk must divide it.
    assert not kda.chunk_legal(80, 4)
    assert not kda.chunk_legal(320, 4)
    # chunk must exceed the conv history, kernel_size - 1. The kernel allows
    # chunk 16 at kernel 16 (16 > 15); the 17-tap conv is the rejecting case.
    assert kda.chunk_legal(16, 16)
    assert not kda.chunk_legal(16, 17)
    assert kda.chunk_legal(32, 17)


def test_inverse_dots_per_chunk():
    assert kda.inverse_dots(64) == 8
    assert kda.inverse_dots(128) == 10
    assert kda.inverse_dots(256) == 11
    assert kda.inverse_dots(512) == 13


def test_explicit_bytes_is_the_scratch_layout():
    # KDAConfig.get_scratch_shape_dict, PER_SEQ, two slots: qkv / g / b / out
    # double buffers and five f32 conv + recurrent checkpoint buffers.
    n_kq, n_v, d_k, d_v, kernel_size, tile = 16, 16, 128, 128, 4, 512
    dim, gdim = 2 * n_kq * d_k + n_v * d_v, n_v * d_k
    vdim = n_v * d_v
    expected = (
        2 * tile * dim * 2
        + 2 * tile * gdim * 2
        + 2 * tile * 128 * 4
        + 2 * (tile + 16) * vdim * 2
        + 5 * (kernel_size - 1) * dim * 4
        + 5 * n_v * d_k * d_v * 4
    )
    assert kda.explicit_bytes(
        n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v,
        kernel_size=kernel_size, tile=tile,
    ) == expected


def test_vmem_tile_cap_matches_the_measured_ceilings():
    # 64 value heads: the dim-16384 build compiles only at tile 64, and the
    # dim-24576 build at no tile at all.
    assert kda.vmem_tile_cap(dim=16384, n_v=64, chunk=64) == 64
    assert kda.vmem_tile_cap(dim=16384, n_v=64, chunk=32) == 64
    assert kda.vmem_tile_cap(dim=24576, n_v=64, chunk=32) == 0
    # 32 value heads: the 256 tile needs a 64 chunk, and dim 12288 needs it at
    # every chunk (the 256:128 build ran out of memory).
    assert kda.vmem_tile_cap(dim=12288, n_v=32, chunk=64) == 256
    assert kda.vmem_tile_cap(dim=12288, n_v=32, chunk=128) == 128
    assert kda.vmem_tile_cap(dim=8192, n_v=32, chunk=256) == 256
    # 16 value heads keep the 512 tile up to a 128 chunk; the 1024 tile never
    # compiled.
    assert kda.vmem_tile_cap(dim=6144, n_v=16, chunk=64) == 512
    assert kda.vmem_tile_cap(dim=6144, n_v=16, chunk=256) == 256
    # The narrow 8-query build squeezed a 256 chunk into the 512 tile.
    assert kda.vmem_tile_cap(dim=4096, n_v=8, chunk=256) == 512
    assert kda.vmem_tile_cap(dim=4096, n_v=8, chunk=64) == 512


def test_candidates_are_exactly_the_legal_feasible_points():
    for nseqs, seq, n_kq, n_v in (
        (1, 8192, 16, 16), (8, 1024, 16, 16), (1, 4096, 8, 16),
        (4, 16384, 16, 32), (1, 4096, 32, 64), (64, 1024, 32, 32),
    ):
        points = tiles_for(nseqs, seq, n_kq, n_v)
        expected = brute_lattice(nseqs, seq, n_kq, n_v)
        assert points == expected
        for tile, chunk in points:
            assert tile % chunk == 0
            assert kda.chunk_legal(chunk, 4)


def test_wide_value_pairs():
    # dim 16384 compiles at tile 64 and nowhere else.
    points = tiles_for(1, 4096, 32, 64)
    assert points
    assert {tile for tile, _ in points} == {64}
    assert choose(1, 4096, 32, 64) in points
    # dim 24576 is not runnable at any tile, and it is outside the domain.
    assert tiles_for(1, 4096, 64, 64) == []
    assert choose(1, 4096, 64, 64) is None


def test_no_1024_tile_anywhere():
    # A 1024 tile ran out of VMEM at every measured head count, so it is not
    # in the lattice at all.
    assert 1024 not in kda.PREFILL_TILES
    for n_kq, n_v in ((8, 16), (16, 16), (16, 32), (32, 32)):
        assert 1024 not in {t for t, _ in tiles_for(4, 16384, n_kq, n_v)}


def test_short_batches_cap_the_actual_tile():
    # num_tokens 288 rounds up to 320 at chunk 64, so no tile past 320 exists.
    points = tiles_for(1, 288, 8, 16)
    assert [p for p in points if p[1] == 64] == [
        (64, 64), (128, 64), (256, 64), (320, 64)
    ]


def test_tile_stream_limit_splits_the_measured_regimes():
    # The slowest fast build and the fastest cliff build, measured.
    assert kda.explicit_bytes(
        n_kq=32, n_v=32, d_k=128, d_v=128, kernel_size=4, tile=128
    ) <= kda.TILE_STREAM_LIMIT
    assert kda.explicit_bytes(
        n_kq=16, n_v=16, d_k=128, d_v=128, kernel_size=4, tile=512
    ) > kda.TILE_STREAM_LIMIT


def test_cost_applies_the_cliff_as_a_multiplier():
    model = kda.TPU_V6_BF16
    base = dict(
        num_tokens=16384, nseqs=1, n_kq=16, n_v=16,
        d_k=128, d_v=128, kernel_size=4, chunk=64,
    )
    fast = model.cost(**base, tile=256)
    slow = model.cost(**base, tile=512)
    terms = model.feature_terms(**base, tile=512)
    linear = sum(getattr(model, key) * terms[key] for key in terms)
    assert kda.explicit_bytes(
        n_kq=16, n_v=16, d_k=128, d_v=128, kernel_size=4, tile=512
    ) > kda.TILE_STREAM_LIMIT
    assert slow == pytest.approx(kda.SERIALIZED_FACTOR * linear)
    assert fast < slow * 0.95


def test_fitted_weights_are_positive():
    for key in ("const", "program", "tiles", "dma", "state", "conv", "math"):
        assert getattr(kda.TPU_V6_BF16, key) > 0.0, key


def test_policy_repeats_the_measured_winners():
    # Measured winners of the 2026-11-18 sweep and the chunk-32 follow-up.
    assert choose(1, 16384, 16, 16) == (256, 32)
    assert choose(8, 4096, 8, 16) == (256, 32)
    assert choose(1, 16384, 16, 32) == (128, 32)
    assert choose(1, 8192, 32, 32) == (128, 32)
    assert choose(1, 8192, 32, 64) == (64, 32)


def test_fits_domain_bounds():
    def domain(**overrides):
        shape = dict(
            num_tokens=8192, nseqs=1, n_kq=16, n_v=16,
            d_k=128, d_v=128, kernel_size=4,
            device_name=DEVICE, dtype=DTYPE,
        )
        shape.update(overrides)
        return kda.fits_domain(**shape)

    assert domain()
    assert domain(kernel_size=2)
    assert domain(kernel_size=kda.HALO_ROWS + 1)  # 17 taps is the last legal
    assert not domain(kernel_size=1)
    assert not domain(kernel_size=kda.HALO_ROWS + 2)
    assert not domain(d_k=64)
    assert not domain(d_v=64)
    assert not domain(n_kq=8, n_v=8)   # not a measured head pair
    assert not domain(n_kq=64, n_v=16)
    assert not domain(n_kq=64, n_v=64)  # no tile compiles for dim 24576
    assert not domain(num_tokens=128)  # one sequence of 128 tokens
    assert not domain(device_name="TPU v5")
    assert not domain(dtype="float32")


def test_resolve_gives_explicit_knobs_precedence():
    base = dict(
        num_tokens=8192, nseqs=1, n_kq=16, n_v=16,
        d_k=128, d_v=128, kernel_size=4, device_name=DEVICE,
    )
    assert kda.resolve_kda_block_sizes(
        **base, mixed_tile_size=256, compute_chunk_size=128
    ) == (256, 128)
    # One explicit knob keeps the other at that knob's default.
    assert kda.resolve_kda_block_sizes(
        **base, mixed_tile_size=None, compute_chunk_size=128
    ) == (kda.DEFAULT_TILE, 128)
    assert kda.resolve_kda_block_sizes(
        **base, mixed_tile_size=512, compute_chunk_size=None
    ) == (512, kda.DEFAULT_CHUNK)


def test_resolve_falls_back_outside_the_domain():
    assert kda.resolve_kda_block_sizes(
        num_tokens=128, nseqs=1, n_kq=16, n_v=16, d_k=128, d_v=128,
        kernel_size=4, mixed_tile_size=None, compute_chunk_size=None,
        device_name=DEVICE, dtype=DTYPE,
    ) == (kda.DEFAULT_TILE, kda.DEFAULT_CHUNK)


# ---------------------------------------------------------------------------
# Ragged (unequal-length) batches
# ---------------------------------------------------------------------------


def test_sublane_alignment_is_eight():
    # metadata.py computes `seq_start & (SUBLANE_ALIGN - 1)`, and KDA's
    # config sets SUBLANE_ALIGN = NUM_SUBLANES = 8.
    assert kda.SUBLANE_ALIGN == 8
    assert kda.EXPECTED_ALIGN_OFFSET == 3.5


def test_exact_tile_step_pad_matches_the_metadata_rule():
    # starts 0, 512, 1537; deltas 0, 0, 1.
    lengths = [512, 1025, 7]
    assert offline.exact_tile_step_pad(lengths, 128, 64) == (14, 26, 247)


def test_exact_tile_step_pad_telescopes_used_rows():
    # Used rows inside a sequence's tiles sum to length + delta.
    lengths = [1000, 1, 999, 8, 8]
    tile, chunk = 256, 64
    tiles, steps, pad = offline.exact_tile_step_pad(lengths, tile, chunk)
    start = 0
    used = 0
    for length in lengths:
        delta = start % kda.SUBLANE_ALIGN
        used += length + delta
        start += length
    assert tiles * tile - pad == used
    assert steps >= tiles  # every tile runs at least one chunk


def test_feature_terms_for_lengths_prices_exact_tiles():
    lengths = [512, 1025, 7]
    terms = offline.feature_terms_for_lengths(
        lengths=lengths, nseqs=3, n_kq=16, n_v=16, d_k=128, d_v=128,
        kernel_size=4, tile=128, chunk=64,
    )
    assert terms["tiles"] == pytest.approx(14 / 1e3)
    # The other six terms stay token- or sequence-proportional, so they match
    # the production expected path.
    assert terms["program"] == pytest.approx(3 / 1e3)
    expected = kda.expected_feature_terms(
        num_tokens=sum(lengths), nseqs=3, n_kq=16, n_v=16, d_k=128, d_v=128,
        kernel_size=4, tile=128, chunk=64,
    )
    for key in ("const", "program", "dma", "state", "conv", "math"):
        assert terms[key] == expected[key]


def test_feature_terms_for_lengths_rejects_bad_lengths():
    with pytest.raises(ValueError):
        # len(lengths) must equal nseqs.
        offline.feature_terms_for_lengths(
            lengths=[100], nseqs=2, n_kq=16, n_v=16, d_k=128, d_v=128,
            kernel_size=4, tile=128, chunk=64,
        )
    with pytest.raises(ValueError):
        # A negative length is invalid.
        offline.feature_terms_for_lengths(
            lengths=[100, -1], nseqs=2, n_kq=16, n_v=16, d_k=128,
            d_v=128, kernel_size=4, tile=128, chunk=64,
        )
    with pytest.raises(ValueError):
        # nseqs must be positive.
        offline.feature_terms_for_lengths(
            lengths=[], nseqs=0, n_kq=16, n_v=16, d_k=128,
            d_v=128, kernel_size=4, tile=128, chunk=64,
        )


def test_equal_lengths_on_the_sublane_grid_reduce_to_the_mean_collapsed_path():
    lengths = [4096] * 8
    kwargs = dict(
        nseqs=8, n_kq=16, n_v=16, d_k=128, d_v=128, kernel_size=4,
        tile=128, chunk=64,
    )
    exact = offline.feature_terms_for_lengths(lengths=lengths, **kwargs)
    collapsed = offline.mean_collapsed_feature_terms(
        num_tokens=sum(lengths), **kwargs
    )
    assert exact == collapsed


def test_dispatch_exact_expected_and_mean_collapsed():
    spiky = [4096] * 7 + [7]
    kwargs = dict(
        num_tokens=sum(spiky), nseqs=8, n_kq=16, n_v=16, d_k=128, d_v=128,
        kernel_size=4, tile=128, chunk=64,
    )
    exact = offline.feature_terms_for_lengths(
        lengths=spiky,
        nseqs=8, n_kq=16, n_v=16, d_k=128, d_v=128, kernel_size=4,
        tile=128, chunk=64,
    )
    expected = kda.expected_feature_terms(**kwargs)
    collapsed = offline.mean_collapsed_feature_terms(**kwargs)
    # A spiky batch is cut per sequence, so its exact tile count differs from
    # collapsing the batch to its mean length.
    assert exact["tiles"] != pytest.approx(collapsed["tiles"])
    # The expected path averages the same per-sequence count over the prior.
    assert expected["tiles"] != pytest.approx(collapsed["tiles"])
    assert expected["tiles"] != pytest.approx(exact["tiles"])


def test_static_lattice_uses_the_prior_cap_offline_uses_the_realized_max():
    # Eight equal 256-token sequences: the static prior-q99 cap admits the 512
    # tile, while the realized split caps every sequence at 256.
    lengths = [256] * 8
    kwargs = dict(
        nseqs=8, n_kq=16, n_v=16, d_k=128, d_v=128, kernel_size=4,
    )
    static = kda.candidates(num_tokens=sum(lengths), **kwargs)
    by_bases = offline.candidates_for_bases(
        num_tokens=sum(lengths), bases=kda.bases_at_mean(sum(lengths) / 8),
        **kwargs,
    )
    capped = offline.candidates_for_lengths(lengths=lengths, **kwargs)
    assert static == by_bases
    assert max(tile for tile, _ in static) == 512
    assert max(tile for tile, _ in capped) == 256


def test_fits_domain_uses_the_static_batch_mean():
    base = dict(
        nseqs=2, n_kq=16, n_v=16, d_k=128, d_v=128, kernel_size=4,
        device_name=DEVICE, dtype=DTYPE,
    )
    # Mean 65586 is in domain; the realized split is not consulted.
    assert kda.fits_domain(num_tokens=131172, **base)
    # The mean itself is the only length gate, and it is bounded at 131072.
    assert not kda.fits_domain(num_tokens=2 * 131073, **base)


# --- the compile-time-constants-only rule --------------------------------


_STATIC = dict(
    num_tokens=8192, nseqs=1, n_kq=16, n_v=16,
    d_k=128, d_v=128, kernel_size=4,
)


def test_production_feature_terms_is_the_expected_path():
    kwargs = dict(
        num_tokens=4096, nseqs=4, n_kq=16, n_v=16,
        d_k=128, d_v=128, kernel_size=4, tile=256, chunk=64,
    )
    assert kda.TPU_V6_BF16.feature_terms(**kwargs) == (
        kda.expected_feature_terms(**kwargs)
    )
    with pytest.raises(TypeError):
        kda.TPU_V6_BF16.feature_terms(**kwargs, lengths=[1024] * 4)
    with pytest.raises(TypeError):
        kda.TPU_V6_BF16.feature_terms(**kwargs, bases=())


def test_production_entry_points_reject_lengths():
    with pytest.raises(TypeError):
        kda.choose_kda_block_config(
            **_STATIC, device_name=DEVICE, lengths=[8192]
        )
    with pytest.raises(TypeError):
        kda.resolve_kda_block_sizes(
            **_STATIC, mixed_tile_size=None, compute_chunk_size=None,
            lengths=[8192],
        )
    with pytest.raises(TypeError):
        kda.fits_domain(
            **_STATIC, device_name=DEVICE, dtype=DTYPE, lengths=[8192]
        )
    with pytest.raises(TypeError):
        kda.candidates(**_STATIC, lengths=[8192])


def test_production_entry_points_reject_max_len():
    with pytest.raises(TypeError):
        kda.choose_kda_block_config(
            **_STATIC, device_name=DEVICE, max_len=8192
        )
    with pytest.raises(TypeError):
        kda.resolve_kda_block_sizes(
            **_STATIC, mixed_tile_size=None, compute_chunk_size=None,
            max_len=8192,
        )
    with pytest.raises(TypeError):
        kda.fits_domain(
            **_STATIC, device_name=DEVICE, dtype=DTYPE, max_len=8192
        )
    with pytest.raises(TypeError):
        kda.candidates(**_STATIC, max_len=8192)


def test_production_entry_points_reject_bases():
    with pytest.raises(TypeError):
        kda.choose_kda_block_config(
            **_STATIC, device_name=DEVICE,
            bases=kda.bases_at_mean(8192),
        )
    with pytest.raises(TypeError):
        kda.resolve_kda_block_sizes(
            **_STATIC, mixed_tile_size=None, compute_chunk_size=None,
            bases=kda.bases_at_mean(8192),
        )
    with pytest.raises(TypeError):
        kda.fits_domain(
            **_STATIC, device_name=DEVICE, dtype=DTYPE,
            bases=kda.bases_at_mean(8192),
        )
    with pytest.raises(TypeError):
        kda.candidates(**_STATIC, bases=kda.bases_at_mean(8192))


def test_expected_feature_terms_accepts_no_bases():
    with pytest.raises(TypeError):
        kda.expected_feature_terms(
            num_tokens=8192, nseqs=1, n_kq=16, n_v=16,
            d_k=128, d_v=128, kernel_size=4, tile=512, chunk=64,
            bases=kda.bases_at_mean(8192),
        )


def test_production_module_does_not_import_the_offline_module():
    tree = ast.parse(pathlib.Path(kda.__file__).read_text())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
            imported.update(alias.name for alias in node.names)
    assert not any("kda_varlen_offline" in name for name in imported)
