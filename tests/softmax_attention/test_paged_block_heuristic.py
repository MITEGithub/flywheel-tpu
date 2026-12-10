"""Tests of the paged varlen block-size heuristic (static inputs only)."""

from __future__ import annotations

import ast
import inspect
import pathlib

import pytest

from flywheel_tpu.softmax_attention import paged_block_heuristic as h
from flywheel_tpu.softmax_attention import paged_varlen_offline as offline

SHAPE = dict(
    total_q=4096,
    nseqs=4,
    max_seqlen_q=2048,
    max_seqlen_k=2048,
    page_size=128,
    num_q_heads=16,
    num_kv_heads=2,
    head_dim=128,
    capacity=2048,
)


def test_candidates_are_legal_builds() -> None:
    points = h.candidates(**SHAPE)
    assert points
    fold = SHAPE["num_q_heads"] // SHAPE["num_kv_heads"]
    for block in points:
        assert block.block_kv % SHAPE["page_size"] == 0
        assert block.block_q % block.block_q_compute == 0
        assert block.block_q // block.block_q_compute >= 2
        assert fold * block.block_q * block.block_kv <= h.MAX_PAGED_BLOCK_AREA
        assert block.block_q <= h.FWD_BLOCKS[0]


def test_candidates_cap_the_tile_by_the_static_q_bound() -> None:
    points = h.candidates(
        **{**SHAPE, "total_q": 2048, "max_seqlen_q": 256, "max_seqlen_k": 512}
    )
    assert max(block.block_q for block in points) <= 256
    assert max(block.block_kv for block in points) <= 512


def test_candidates_are_unique() -> None:
    points = h.candidates(**SHAPE)
    assert len(points) == len(set(points))


def test_expected_terms_are_nonnegative_and_finite() -> None:
    block = h.candidates(**SHAPE)[0]
    terms = h.expected_feature_terms(
        total_q=SHAPE["total_q"],
        nseqs=SHAPE["nseqs"],
        max_seqlen_q=SHAPE["max_seqlen_q"],
        max_seqlen_k=SHAPE["max_seqlen_k"],
        page_size=SHAPE["page_size"],
        num_q_heads=SHAPE["num_q_heads"],
        num_kv_heads=SHAPE["num_kv_heads"],
        head_dim=SHAPE["head_dim"],
        block=block,
        capacity=SHAPE["capacity"],
    )
    assert set(terms) == set(h.FEATURE_KEYS)
    for value in terms.values():
        assert value >= 0.0
        assert value == value  # not NaN
        assert abs(value) != float("inf")


def test_exact_terms_of_one_fixed_split() -> None:
    block = h.BlockSizes(
        block_q=128, block_kv=128, block_q_compute=64, block_kv_compute=128
    )
    terms = offline.feature_terms_for_lengths(
        q_lengths=(256, 128),
        k_lengths=(256, 128),
        causal=True,
        block=block,
        num_kv_heads=2,
        nseqs=2,
    )
    # Sequence 0: two q blocks; the first sees 128 kv tokens, the second 256.
    # Sequence 1: one q block; it sees all 128.  Four kv blocks in total.
    assert terms["kv_stage"] == 4.0 * 128
    assert terms["pad"] == 0.0
    # Two q tiles per q block, so four visits become eight q-tile visits.
    assert terms["qtiles"] == 8.0
    assert terms["fragments"] == 8.0
    assert terms["work"] == 4.0 * 128 * 128


def test_non_causal_visits_every_kv_block_per_q_block() -> None:
    block = h.BlockSizes(
        block_q=128, block_kv=128, block_q_compute=64, block_kv_compute=128
    )
    terms = offline.feature_terms_for_lengths(
        q_lengths=(256,),
        k_lengths=(256,),
        causal=False,
        block=block,
        num_kv_heads=1,
        nseqs=1,
    )
    assert terms["kv_stage"] == 4.0 * 128
    assert terms["qtiles"] == 8.0
    assert terms["work"] == 4.0 * 128 * 128


def test_offline_pads_the_last_tile() -> None:
    block = h.BlockSizes(
        block_q=256, block_kv=256, block_q_compute=128, block_kv_compute=256
    )
    terms = offline.feature_terms_for_lengths(
        q_lengths=(300,),
        k_lengths=(300,),
        causal=True,
        block=block,
        num_kv_heads=1,
        nseqs=1,
    )
    # Two q blocks of 256 rows; the causal frontier is the sequence end
    # (300), so three kv blocks are visited in total and rows/tokens pad.
    assert terms["qtiles"] == 6.0
    assert terms["pad"] > 0.0


def test_production_entry_points_take_static_inputs_only() -> None:
    for function in (
        h.candidates,
        h.choose_paged_block_sizes,
        h.expected_feature_terms,
        h.fits_domain,
        h._lattice,
    ):
        names = set(inspect.signature(function).parameters)
        for forbidden in ("lengths", "q_lengths", "k_lengths", "max_len",
                          "bases", "seq_lens"):
            assert forbidden not in names, (function.__name__, forbidden)


def test_production_does_not_import_the_offline_module() -> None:
    root = pathlib.Path(h.__file__).parent
    for path in root.glob("*.py"):
        if path.stem in {"paged_varlen_offline"}:
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "paged_varlen_offline" not in node.module, path
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert "paged_varlen_offline" not in alias.name, path


def test_chooser_returns_none_without_calibration(monkeypatch) -> None:
    monkeypatch.setattr(h, "HEURISTICS", {})
    assert (
        h.choose_paged_block_sizes(
            **SHAPE,
            device_name="TPU v6",
            dtype="bfloat16",
        )
        is None
    )


def test_installed_prices_are_finite_and_nonnegative() -> None:
    import math

    model = h.TPU_V6_BF16
    for key in h.FEATURE_KEYS:
        price = getattr(model, key)
        assert math.isfinite(price)
        assert price >= 0.0


def test_calibrated_chooser_returns_a_legal_candidate() -> None:
    pick = h.choose_paged_block_sizes(
        **SHAPE,
        device_name="TPU v6",
        dtype="bfloat16",
    )
    assert pick is not None
    assert pick in h.candidates(**SHAPE)


def test_domain_covers_the_measured_families() -> None:
    assert h.fits_domain(
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=128,
        page_size=128,
        device_name="TPU v6",
        dtype="bfloat16",
    )
    assert (16, 2) in h.HEAD_PAIRS
    assert not h.fits_domain(
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=64,
        page_size=128,
        device_name="TPU v6",
        dtype="bfloat16",
    )
