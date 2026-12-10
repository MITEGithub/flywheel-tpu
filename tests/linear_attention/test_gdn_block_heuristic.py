"""The distilled GDN prefill tile heuristic: rules, lattice, chooser.

All host-side: no TPU build or measurement.
"""

import ast
import math
import pathlib

import pytest

from flywheel_tpu.length_prior import LengthBase, LengthComponent
from flywheel_tpu.linear_attention import gdn_block_heuristic as gdn
from flywheel_tpu.linear_attention import gdn_varlen_offline as offline

DEVICE = "TPU v6"
DTYPE = "bfloat16"


def point_mass(length):
    """A length prior whose every request has exactly `length` tokens."""
    return LengthBase(
        "fixed", 1.0, float(length), (LengthComponent(1.0, float(length)),)
    )


def exact_terms(lengths, tile, chunk, n_kq=16, n_v=16, kernel_size=4):
    return offline.feature_terms_for_lengths(
        lengths=lengths,
        nseqs=len(lengths),
        n_kq=n_kq,
        n_v=n_v,
        d_k=128,
        d_v=128,
        kernel_size=kernel_size,
        tile=tile,
        chunk=chunk,
    )


def expected_terms(num_tokens, nseqs, tile, chunk, n_kq=16, n_v=16):
    return gdn.expected_feature_terms(
        num_tokens=num_tokens,
        nseqs=nseqs,
        n_kq=n_kq,
        n_v=n_v,
        d_k=128,
        d_v=128,
        kernel_size=4,
        tile=tile,
        chunk=chunk,
    )


def choose(nseqs, seq, n_kq=16, n_v=16, kernel_size=4, **extra):
    return gdn.choose_gdn_block_config(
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
    return gdn.candidates(
        num_tokens=nseqs * seq,
        nseqs=nseqs,
        n_kq=n_kq,
        n_v=n_v,
        d_k=128,
        d_v=128,
        kernel_size=kernel_size,
    )


def test_chunk_rule():
    # A narrow value tile always takes the 128 chunk.
    assert {(chunk) for _, chunk in tiles_for(1, 32768, 8, 8)} == {128}
    assert {(chunk) for _, chunk in tiles_for(6, 1024, 8, 8)} == {128}
    assert {(chunk) for _, chunk in tiles_for(4, 1536, 8, 8)} == {128}
    assert {(chunk) for _, chunk in tiles_for(5, 2048, 8, 8)} == {128}
    assert {(chunk) for _, chunk in tiles_for(1, 32768, 8, 16)} == {64}


def test_vmem_tile_ceilings():
    # n_v 64: 128 everywhere.
    assert max(t for t, _ in tiles_for(1, 4096, 32, 64)) == 128
    # dim 12288 (32kq / 32v): 256.
    assert max(t for t, _ in tiles_for(1, 4096, 32, 32)) == 256
    # dim 8192, chunk 128 caps one step lower (not reached by the chunk rule,
    # exercised through the ceiling directly).
    assert gdn._vmem_tile_cap(dim=8192, n_v=32, chunk=128, kernel_size=4) == 256
    assert gdn._vmem_tile_cap(dim=6144, n_v=16, chunk=64, kernel_size=4) == 1024
    # Measured OOMs: 32 value heads at dim 6144 cannot take a 1024 tile, and
    # neither can 16 value heads with an 8-tap conv.
    assert gdn._vmem_tile_cap(dim=6144, n_v=32, chunk=64, kernel_size=4) == 512
    assert gdn._vmem_tile_cap(dim=6144, n_v=16, chunk=64, kernel_size=8) == 512
    # 8 value heads take the 1024 tile with any measured conv width.
    assert gdn._vmem_tile_cap(dim=3072, n_v=8, chunk=64, kernel_size=8) == 1024


def test_wide_value_tile_gate():
    # dim 8192 keeps the 512 tile only from 8192 tokens on.
    assert 512 in {t for t, _ in tiles_for(1, 8192, 16, 32)}
    assert 512 not in {t for t, _ in tiles_for(4, 1024, 16, 32)}
    # An 8-tap conv measured the 512 tile slower at every length.
    assert 512 not in {t for t, _ in tiles_for(1, 32768, 16, 32, 8)}
    assert 512 in {t for t, _ in tiles_for(1, 32768, 16, 32, 4)}


def test_sequence_and_token_caps():
    # A tile past one sequence's rows only pads.
    assert max(t for t, _ in tiles_for(64, 256)) == 256
    # The 1024 tile needs a long sequence and a packed batch behind it.
    assert max(t for t, _ in tiles_for(8, 1024, 16, 16)) == 512
    assert max(t for t, _ in tiles_for(3, 8192, 16, 16)) == 1024
    assert max(t for t, _ in tiles_for(1, 9216, 16, 16)) == 512
    assert max(t for t, _ in tiles_for(2, 12288, 16, 16)) == 1024
    # The 8-query / 32-value build keeps 512 only from 8192 packed tokens.
    assert max(t for t, _ in tiles_for(1, 4096, 8, 32)) == 256
    assert max(t for t, _ in tiles_for(2, 8192, 8, 32)) == 512
    # The wrapper caps the tile at round_up(num_tokens, chunk).
    points = gdn.candidates(
        num_tokens=288, nseqs=1, n_kq=8, n_v=16,
        d_k=128, d_v=128, kernel_size=4,
    )
    # num_tokens rounds up to 320 (a multiple of the chunk).
    assert points == [(128, 64), (256, 64), (320, 64)]


def test_candidates_respect_the_wrapper_constraints():
    for nseqs, seq, n_kq, n_v in (
        (1, 8192, 8, 8), (1, 65536, 16, 16), (16, 32768, 16, 32),
        (256, 4096, 32, 32), (1, 4096, 32, 64),
    ):
        for tile, chunk in tiles_for(nseqs, seq, n_kq, n_v):
            assert chunk % 16 == 0 and chunk > 4 - 1
            assert tile % chunk == 0
            assert tile <= 16383
            assert tile >= 128


def test_cost_is_linear_in_feature_terms():
    model = gdn.TPU_V6_BF16
    kwargs = dict(
        num_tokens=65536, nseqs=1, n_kq=16, n_v=16,
        d_k=128, d_v=128, kernel_size=4, tile=1024, chunk=64,
    )
    terms = model.feature_terms(**kwargs)
    assert set(terms) == {
        "const", "program", "step", "tile", "dma", "halo",
        "chunk_math", "state_math", "conv_math", "pad",
    }
    assert len(terms) == 10
    expected = (
        model.const * terms["const"]
        + model.program * terms["program"]
        + model.step * terms["step"]
        + model.tile * terms["tile"]
        + model.dma * terms["dma"]
        + model.halo * terms["halo"]
        + model.chunk_math * terms["chunk_math"]
        + model.state_math * terms["state_math"]
        + model.conv_math * terms["conv_math"]
        + model.pad * terms["pad"]
    )
    assert model.cost(**kwargs) == pytest.approx(expected)


def test_chooser_picks_the_measured_tile():
    # dim 8192: 512 from 8192 tokens on, 256 below.
    assert choose(1, 8192, 16, 32) == (512, 64)
    assert choose(1, 4096, 16, 32) == (256, 64)
    assert choose(8, 1024, 16, 32) == (512, 64)
    # Long narrow-value sequences take the 128 chunk at the 512 tile.
    assert choose(1, 32768, 8, 8) == (512, 128)
    assert choose(3, 4096, 8, 8) == (512, 128)
    assert choose(3, 2048, 8, 8) == (512, 128)
    assert choose(4, 1024, 8, 8) == (512, 128)
    # Long 16-wide values take the 1024 tile; short ones stay at 512.
    assert choose(1, 65536, 16, 16) == (1024, 64)
    assert choose(2, 1024, 16, 16) == (512, 64)
    assert choose(3, 12288, 8, 8) == (512, 128)
    # Wide value tiles never pass 128.
    assert choose(8, 4096, 32, 64) == (128, 64)
    assert choose(1, 4096, 32, 32) == (256, 64)


def test_chooser_declines_outside_the_domain():
    assert choose(8, 4096, device="TPU v5") is None
    assert choose(8, 4096, dtype="float32") is None
    assert choose(8, 4096, kernel_size=3) is None
    assert choose(8, 4096, n_kq=4, n_v=8) is None
    # Only the measured head pairs are covered.
    assert choose(8, 4096, 16, 8) is None
    assert choose(8, 4096, 32, 16) is None
    assert choose(8, 4096, 8, 64) is None
    assert choose(8, 128) is None  # short seq, small packed batch
    assert choose(1, 65536, n_v=128) is None
    # A packed batch of 4096+ tokens brings short sequences back in.
    assert choose(64, 256, 8, 16) is not None


def test_resolve_precedence():
    base = dict(
        num_tokens=8192, nseqs=1, n_kq=16, n_v=32,
        d_k=128, d_v=128, kernel_size=4, device_name="TPU v6",
    )
    assert gdn.resolve_gdn_block_sizes(
        **base, mixed_tile_size=None, compute_chunk_size=None
    ) == (512, 64)
    assert gdn.resolve_gdn_block_sizes(
        **base, mixed_tile_size=256, compute_chunk_size=64
    ) == (256, 64)
    # One explicit knob keeps the caller in control.
    assert gdn.resolve_gdn_block_sizes(
        **base, mixed_tile_size=None, compute_chunk_size=128
    ) == (128, 128)
    # Speculative and replay builds keep the defaults.
    assert gdn.resolve_gdn_block_sizes(
        **base, mixed_tile_size=None, compute_chunk_size=None,
        num_spec_tokens=2,
    ) == (128, 64)
    assert gdn.resolve_gdn_block_sizes(
        **base, mixed_tile_size=None, compute_chunk_size=None,
        replay_window=16,
    ) == (128, 64)
    # Out-of-domain shapes fall back to the defaults.
    assert gdn.resolve_gdn_block_sizes(
        num_tokens=256, nseqs=1, n_kq=16, n_v=16, d_k=128, d_v=128,
        kernel_size=4, mixed_tile_size=None, compute_chunk_size=None,
        device_name="TPU v6", dtype="bfloat16",
    ) == (128, 64)


# --- exact ragged-length features (offline module) -------------------------


def test_exact_equal_aligned_collapses_to_the_closed_form():
    # Equal sequences that are multiples of SUBLANE_ALIGN start aligned, so
    # the per-sequence formula collapses to nseqs * ceil(seq / block).
    for nseqs, seq, tile, chunk in (
        (4, 1024, 128, 64),
        (64, 1024, 256, 64),
        (8, 8192, 512, 64),
        (3, 12288, 1024, 64),
    ):
        assert seq % gdn.SUBLANE_ALIGN == 0 and seq % chunk == 0
        terms = exact_terms([seq] * nseqs, tile, chunk)
        assert terms["tile"] == nseqs * math.ceil(seq / tile)
        assert terms["step"] == nseqs * math.ceil(seq / chunk)
        assert terms["pad"] >= 0.0


def test_exact_unequal_lengths_hand_calculation():
    # lengths 200 and 300, tile 128, chunk 64, both starts aligned (mod 8).
    #   seq0: ceil(200/128)=2 tiles, 1*2 + ceil(72/64)=4 steps
    #   seq1: ceil(300/128)=3 tiles, 2*2 + ceil(44/64)=5 steps
    terms = exact_terms([200, 300], 128, 64)
    assert terms["tile"] == 5
    assert terms["step"] == 9
    # Jensen: the sum of ceilings dominates n * ceil(mean / block).
    mean = 250.0
    assert terms["tile"] >= 2 * math.ceil(mean / 128)
    assert terms["step"] >= 2 * math.ceil(mean / 64)

    # lengths 13 and 21, tile 8, chunk 8. seq1 starts at row 13, which is 5
    # rows off the sublane grid (13 % 8), so it pads to 26 rows.
    #   seq0: ceil(13/8)=2 tiles, 1 + ceil(5/8)=2 steps
    #   seq1: ceil(26/8)=4 tiles, 3 + ceil(2/8)=4 steps
    terms = exact_terms([13, 21], 8, 8)
    assert terms["tile"] == 6
    assert terms["step"] == 6


def test_sublane_misalignment_adds_tiles():
    # Every sequence is a multiple of 8 here, so starts are aligned and the
    # 8-row tile holds one tile each.
    aligned = exact_terms([8, 8, 8], 8, 8)
    assert aligned["tile"] == 3
    # Shorten the first sequence to 5: the second now starts at row 5, off the
    # 8-row grid, and its 8 rows spill into a second tile.
    misaligned = exact_terms([5, 8, 8], 8, 8)
    assert misaligned["tile"] > aligned["tile"]


def test_production_feature_terms_is_the_expected_path():
    # The production wrapper prices only the prior-averaged split; it has no
    # per-length mode any more.
    kwargs = dict(
        num_tokens=4096, nseqs=4, n_kq=16, n_v=16,
        d_k=128, d_v=128, kernel_size=4, tile=256, chunk=64,
    )
    assert gdn.TPU_V6_BF16.feature_terms(**kwargs) == (
        gdn.expected_feature_terms(**kwargs)
    )
    with pytest.raises(TypeError):
        gdn.TPU_V6_BF16.feature_terms(**kwargs, lengths=[1024] * 4)
    with pytest.raises(TypeError):
        gdn.TPU_V6_BF16.feature_terms(**kwargs, bases=())


def test_feature_terms_rejects_bad_lengths():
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


# --- expected (length-prior) features --------------------------------------


def test_expected_point_mass_matches_exact(monkeypatch):
    # A zero-spread prior and zero misalignment is one known length, so the
    # expected path must reproduce the exact path. The prior itself is fixed
    # in production; patch the module's own base provider to isolate the
    # expectation arithmetic.
    monkeypatch.setattr(gdn, "EXPECTED_ALIGN_OFFSET", 0.0)
    monkeypatch.setattr(
        gdn, "bases_at_mean", lambda mean: (point_mass(mean),)
    )
    lengths = [1024] * 4
    exact = exact_terms(lengths, 256, 64)
    expected = expected_terms(sum(lengths), 4, 256, 64)
    for key in exact:
        assert expected[key] == pytest.approx(exact[key], rel=1e-12)


def test_expected_prior_dominates_the_mean_tile_count():
    # At mean 512 the prior's finite quantile grid tracks the true mean
    # closely, so the expectation dominates the mean-length ceilings. (At very
    # long means the grid's top-bin truncation biases the sample mean low.)
    num_tokens, nseqs, tile, chunk = 32768, 64, 128, 64
    mean = num_tokens / nseqs
    terms = expected_terms(num_tokens, nseqs, tile, chunk)
    assert terms["tile"] >= nseqs * math.ceil(mean / tile)
    assert terms["step"] >= nseqs * math.ceil(mean / chunk)


# --- candidates with ragged lengths (offline grids) ------------------------


def test_offline_candidates_use_the_realized_max_for_the_1024_gate():
    kwargs = dict(
        num_tokens=16384, nseqs=4, n_kq=16, n_v=16,
        d_k=128, d_v=128, kernel_size=4,
    )
    static = gdn.candidates(**kwargs)
    # The production lattice is capped by the batch mean (4096), so no 1024.
    assert 1024 not in {tile for tile, _ in static}
    # The offline grid knows the realized split; one long sequence clears
    # both 1024 gates.
    sparse = offline.candidates_for_lengths(
        lengths=[16372, 4, 4, 4],
        nseqs=4, n_kq=16, n_v=16, d_k=128, d_v=128, kernel_size=4,
    )
    assert 1024 in {tile for tile, _ in sparse}
    # Without a long sequence the offline grid matches the static lattice.
    equal = offline.candidates_for_lengths(
        lengths=[4096] * 4,
        nseqs=4, n_kq=16, n_v=16, d_k=128, d_v=128, kernel_size=4,
    )
    assert equal == static


def test_fits_domain_uses_the_static_batch_mean():
    base = dict(
        nseqs=2, n_kq=16, n_v=16, d_k=128, d_v=128, kernel_size=4,
        device_name=DEVICE, dtype=DTYPE,
    )
    # Mean 65586 is in domain; the realized split is not consulted.
    assert gdn.fits_domain(num_tokens=131172, **base)
    # The mean itself is the only length gate, and it is bounded at 131072.
    assert not gdn.fits_domain(num_tokens=2 * 131073, **base)


# --- the compile-time-constants-only rule --------------------------------


_STATIC = dict(
    num_tokens=8192, nseqs=1, n_kq=16, n_v=32,
    d_k=128, d_v=128, kernel_size=4,
)


def test_production_entry_points_reject_lengths():
    with pytest.raises(TypeError):
        gdn.choose_gdn_block_config(
            **_STATIC, device_name=DEVICE, lengths=[8192]
        )
    with pytest.raises(TypeError):
        gdn.resolve_gdn_block_sizes(
            **_STATIC, mixed_tile_size=None, compute_chunk_size=None,
            lengths=[8192],
        )
    with pytest.raises(TypeError):
        gdn.fits_domain(
            **_STATIC, device_name=DEVICE, dtype=DTYPE, lengths=[8192]
        )
    with pytest.raises(TypeError):
        gdn.candidates(**_STATIC, lengths=[8192])


def test_production_entry_points_reject_max_len():
    with pytest.raises(TypeError):
        gdn.choose_gdn_block_config(
            **_STATIC, device_name=DEVICE, max_len=8192
        )
    with pytest.raises(TypeError):
        gdn.resolve_gdn_block_sizes(
            **_STATIC, mixed_tile_size=None, compute_chunk_size=None,
            max_len=8192,
        )
    with pytest.raises(TypeError):
        gdn.fits_domain(
            **_STATIC, device_name=DEVICE, dtype=DTYPE, max_len=8192
        )
    with pytest.raises(TypeError):
        gdn.candidates(**_STATIC, max_len=8192)


def test_production_entry_points_reject_bases():
    with pytest.raises(TypeError):
        gdn.choose_gdn_block_config(
            **_STATIC, device_name=DEVICE, bases=(point_mass(8192),)
        )
    with pytest.raises(TypeError):
        gdn.resolve_gdn_block_sizes(
            **_STATIC, mixed_tile_size=None, compute_chunk_size=None,
            bases=(point_mass(8192),),
        )
    with pytest.raises(TypeError):
        gdn.fits_domain(
            **_STATIC, device_name=DEVICE, dtype=DTYPE,
            bases=(point_mass(8192),),
        )
    with pytest.raises(TypeError):
        gdn.candidates(**_STATIC, bases=(point_mass(8192),))


def test_expected_feature_terms_accepts_no_bases():
    with pytest.raises(TypeError):
        gdn.expected_feature_terms(
            num_tokens=8192, nseqs=1, n_kq=16, n_v=32,
            d_k=128, d_v=128, kernel_size=4, tile=512, chunk=64,
            bases=(point_mass(8192),),
        )


def test_production_module_does_not_import_the_offline_module():
    tree = ast.parse(pathlib.Path(gdn.__file__).read_text())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
            imported.update(alias.name for alias in node.names)
    assert not any("gdn_varlen_offline" in name for name in imported)
