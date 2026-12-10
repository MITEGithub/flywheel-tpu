"""Tests for the shared batch-length prior (flywheel_tpu.length_prior)."""

import math

import pytest

from flywheel_tpu.length_prior import (
    LengthBase,
    LengthComponent,
    _SCALES,
    _SHAPES,
    bases_at_mean,
    WORKLOAD_PRIOR,
)


CAPACITY = 1 << 20


def point_mass(length: float) -> LengthBase:
    """A workload whose every request has exactly `length` tokens."""
    return LengthBase(
        "fixed", 1.0, length, (LengthComponent(1.0, length),)
    )


# --- bases_at_mean ---------------------------------------------------------


def test_bases_at_mean_weights_sum_to_one():
    bases = bases_at_mean(2048.0)
    assert len(bases) == len(_SHAPES) == 4
    assert sum(base.weight for base in bases) == pytest.approx(1.0)
    assert [base.weight for base in bases] == pytest.approx(
        [shape_weight for _, shape_weight, _ in _SHAPES]
    )
    for base in bases:
        assert base.mean == pytest.approx(2048.0)
        # Each shape's own components still carry a full distribution.
        assert sum(
            component.weight for component in base.components
        ) == pytest.approx(1.0)


def test_bases_at_mean_quantiles_are_the_same_order_as_the_mean():
    mean = 2048.0
    levels = (0.1, 0.5, 0.9)
    for base in bases_at_mean(mean):
        values = [
            base.quantile(level, capacity=CAPACITY) for level in levels
        ]
        # Same order of magnitude: within a factor of 100 of the mean.
        for value in values:
            assert 0.01 * mean < value < 100.0 * mean
        # The low/mid/high quantiles' average is also the mean's order.
        assert 0.01 * mean < sum(values) / len(values) < 100.0 * mean


# --- point-mass limits -----------------------------------------------------


@pytest.mark.parametrize(
    "tile,length,offset,expected",
    [
        (128, 200, 0, 2),
        (128, 300, 0, 3),
        (64, 100, 0, 2),
        (128, 200, 10, 2),
        (256, 300, 50, 2),
    ],
)
def test_expected_padded_ceil_is_exact_on_a_point_mass(
    tile, length, offset, expected
):
    base = point_mass(length)
    assert (
        base.expected_padded_ceil(
            tile, offset, capacity=CAPACITY, count=128
        )
        == expected
    )
    if offset == 0:
        assert (
            base.expected_padded_ceil(
                tile, 0, capacity=CAPACITY, count=128
            )
            == math.ceil(length / tile)
        )


@pytest.mark.parametrize(
    "tile,chunk,length,offset,expected_tiles,expected_steps",
    [
        # tiles = 2; last_rows = 72; 1 * 2 + ceil(72/64) = 4.
        (128, 64, 200, 0, 2, 4),
        # tiles = 2; last_rows = 44; 1 * 2 + ceil(44/128) = 3.
        (256, 128, 300, 0, 2, 3),
        # padded = 210; tiles = 4; last_rows = 18; 3 * 1 + 1 = 4.
        (64, 64, 200, 10, 4, 4),
        # tiles = 3; last_rows = 44; 2 * 4 + ceil(44/32) = 10.
        (128, 32, 300, 0, 3, 10),
    ],
)
def test_expected_tile_and_step_matches_hand_calculation(
    tile, chunk, length, offset, expected_tiles, expected_steps
):
    base = point_mass(length)
    tiles, steps = base.expected_tile_and_step(
        tile, chunk, offset=offset, capacity=CAPACITY, count=128
    )
    assert tiles == expected_tiles
    assert steps == expected_steps


# --- Jensen's inequality ---------------------------------------------------


def test_expected_ceil_dominates_ceil_of_the_mean():
    base = LengthBase(
        "lognormal",
        1.0,
        2048.0,
        (LengthComponent(1.0, 2048.0, cv=0.8),),
    )
    block = 128
    expected = base.expected_ceil(
        block, capacity=CAPACITY, count=2048
    )
    assert expected >= math.ceil(base.mean / block)
    # E[ceil((L + 0)/block)] is the same quantity.
    assert base.expected_padded_ceil(
        block, 0, capacity=CAPACITY, count=2048
    ) == pytest.approx(expected)


# --- scaled_to -------------------------------------------------------------


def test_scaled_to_keeps_weights_cv_and_pareto_parameters():
    base = LengthBase(
        "mixed",
        0.25,
        1024.0,
        (
            LengthComponent(0.6, 1024.0, cv=0.7),
            LengthComponent(0.4, 1024.0, pareto_alpha=1.5),
        ),
    )
    scaled = base.scaled_to(4096.0)
    assert scaled.name == base.name
    assert scaled.weight == base.weight
    assert scaled.mean == 4096.0
    assert len(scaled.components) == len(base.components)
    for old, new in zip(base.components, scaled.components):
        assert new.weight == old.weight
        assert new.cv == old.cv
        assert new.pareto_alpha == old.pareto_alpha
        assert new.mean == pytest.approx(old.mean * 4.0)


def test_scaled_to_rejects_a_nonpositive_mean():
    with pytest.raises(ValueError):
        point_mass(100.0).scaled_to(0.0)


def test_bases_at_mean_rejects_a_nonpositive_mean():
    with pytest.raises(ValueError):
        bases_at_mean(0.0)
    with pytest.raises(ValueError):
        bases_at_mean(-16.0)


# --- quantile --------------------------------------------------------------


@pytest.mark.parametrize(
    "base",
    [
        *bases_at_mean(2048.0),
        *WORKLOAD_PRIOR[:4],
        point_mass(300.0),
    ],
    ids=lambda base: base.name,
)
def test_quantile_is_monotone(base):
    levels = (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99)
    values = [
        base.quantile(level, capacity=CAPACITY) for level in levels
    ]
    assert values == sorted(values)
    assert values[0] >= 1.0
    assert values[-1] <= CAPACITY


def test_quantile_clips_to_capacity():
    base = LengthBase(
        "wide", 1.0, 8192.0, (LengthComponent(1.0, 8192.0, cv=1.5),)
    )
    assert base.quantile(0.999, capacity=100) == 100.0


# --- invalid parameters ----------------------------------------------------


def test_invalid_parameters_raise():
    base = point_mass(200.0)
    with pytest.raises(ValueError):
        base.expected_padded_ceil(0, 0, capacity=CAPACITY)
    with pytest.raises(ValueError):
        base.expected_padded_ceil(-8, 0, capacity=CAPACITY)
    with pytest.raises(ValueError):
        base.expected_tile_and_step(
            0, 64, offset=0, capacity=CAPACITY
        )
    with pytest.raises(ValueError):
        base.expected_tile_and_step(
            128, 0, offset=0, capacity=CAPACITY
        )
    with pytest.raises(ValueError):
        # 48 does not divide 128.
        base.expected_tile_and_step(
            128, 48, offset=0, capacity=CAPACITY
        )
    for level in (0.0, 1.0, -0.5, 1.5):
        with pytest.raises(ValueError):
            base.quantile(level, capacity=CAPACITY)
