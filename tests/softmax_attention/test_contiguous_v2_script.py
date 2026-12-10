"""Host-only tests of the v2 contiguous calibration driver.

Nothing here builds a kernel: the row features, the relative-error solve and
the regret accounting are pure functions of JSON-like records.
"""

import math

import pytest

from benchmarks.softmax_attention import (
    calibrate_contiguous_kvcache_decode_v2 as v2,
)


def test_row_terms_follow_the_kernel_block_and_fragment_counts():
    # T = 1536, B = 2048, C = 128: one partial item, no full fragment.
    assert v2.row_terms([1536], 2048, 128) == (1, 0)
    # T = 1536, B = 512, C = 128: two full items (eight fragments).
    assert v2.row_terms([1536], 512, 128) == (3, 8)
    # C = B: every item is one fragment and the last one is partial.
    assert v2.row_terms([1536], 512, 512) == (3, 2)
    # Ragged rows sum their own ceilings.
    assert v2.row_terms([512, 1536], 2048, 512) == (2, 0)


def test_occupancy_terms_scale_items_by_vmem_share():
    items, full = 7.0, 11.0
    block, batch, heads_k = 1024, 8, 4
    occurrence = 0.25
    occ_item, occ_stage = v2.occupancy_features(
        items, block, occurrence, batch=batch, heads_k=heads_k
    )
    assert occ_item == pytest.approx(items * occurrence / batch)
    assert occ_stage == pytest.approx(block * items * occurrence * heads_k)


def _occupancy_row_features(lengths, block, compute, shape):
    heads, heads_k, head_dim, batch, capacity = shape
    items, full = v2.row_terms(lengths, block, compute)
    occurrence = v2.occupancy_fraction(
        block,
        compute,
        {
            "hq": heads,
            "hk": heads_k,
            "head_dim": head_dim,
            "batch": batch,
            "capacity": capacity,
        },
    )
    occ_item, occ_stage = v2.occupancy_features(
        items, block, occurrence, batch=batch, heads_k=heads_k
    )
    return [items, full, occ_item, occ_stage]


def test_nnls_relative_recovers_positive_coefficients():
    beta = (2.0e-3, 1.5e-4, 3.0e-2, 4.0e-7)
    rows = []
    for cell_index in range(6):
        shape = (8, 8, 128, 8, 2048)
        for block, compute in ((512, 128), (1024, 256), (2048, 512), (2048, 2048)):
            for workload, scale in (("prior@cap", 1.0), ("spiky@half", 1.7)):
                features = _occupancy_row_features(
                    [int(scale * 700), int(scale * 1500)], block, compute, shape
                )
                rows.append({
                    "cell": f"C{cell_index}",
                    "cell_key": (f"C{cell_index}", 8, 8, 128, 8, 2048),
                    "workload": workload,
                    "block": block,
                    "compute": compute,
                    "features": features,
                    "time": sum(b * f for b, f in zip(beta, features)),
                })
    model = v2.nnls_relative(rows)
    assert model["terms"] == list(v2.TERMS)
    for recovered, expected in zip(model["beta"], beta):
        assert recovered == pytest.approx(expected, rel=1e-6)
    assert model["condition"] < 1e6


def test_nnls_relative_keeps_weights_nonnegative():
    rows = [
        {
            "cell": "C0",
            "cell_key": ("C0", 8, 8, 128, 8, 2048),
            "workload": "prior@cap",
            "block": 512,
            "compute": 128,
            "features": [1.0, 8.0, 0.0, 1024.0],
            "time": 2.0,
        },
        {
            "cell": "C0",
            "cell_key": ("C0", 8, 8, 128, 8, 2048),
            "workload": "prior@cap",
            "block": 2048,
            "compute": 2048,
            "features": [1.0, 0.0, 8.0, 2048.0],
            "time": 3.0,
        },
    ]
    model = v2.nnls_relative(rows)
    assert all(value >= 0.0 for value in model["beta"])


def test_regret_uses_the_measured_best_and_flags_the_pick():
    rows = [
        {
            "cell": "C0",
            "cell_key": ("C0", 8, 8, 128, 8, 2048),
            "workload": "prior@cap",
            "block": block,
            "compute": compute,
            "features": [float(block != 1024), 0.0, 0.0, 0.0],
            "time": time_ms,
        }
        for block, compute, time_ms in (
            (512, 512, 1.10),
            (1024, 512, 1.00),
            (2048, 1024, 1.05),
        )
    ]
    beta = (1.0, 0.0, 0.0, 0.0)
    # The indicator is zero only at (1024, 512), the measured best.
    regrets = v2.rank_regrets(v2.grouped(rows), beta)
    assert len(regrets) == 1
    assert regrets[0]["block"] == 1024
    assert regrets[0]["regret"] == pytest.approx(0.0)
    assert v2.summarize(regrets) == {
        "n": 1,
        "mean": 0.0,
        "max": 0.0,
        "exact": 1,
    }


def test_acceptance_and_stress_split():
    rows = [
        {"workload": "prior@cap", "regret": 0.01},
        {"workload": "spiky@half", "regret": 0.2},
    ]
    acceptance = [row for row in rows if row["workload"] == v2.ACCEPTANCE_WORKLOAD]
    stress = [row for row in rows if row["workload"] != v2.ACCEPTANCE_WORKLOAD]
    assert math.isclose(v2.summarize(acceptance)["max"], 0.01)
    assert math.isclose(v2.summarize(stress)["max"], 0.2)


def test_fit_path_runs_end_to_end_on_synthetic_times():
    beta = (2.0e-3, 1.5e-4, 3.0e-2, 4.0e-7)
    rows = []
    for cell_index, (heads, capacity) in enumerate(((8, 2048), (4, 4096))):
        shape = (heads, heads, 128, 8, capacity)
        for block, compute in ((512, 128), (1024, 256), (2048, 512), (2048, 2048)):
            for workload, lengths in (
                ("prior@cap", [capacity // 4] * 8),
                ("spiky@half", [capacity // 8] * 7 + [capacity // 2]),
            ):
                features = _occupancy_row_features(
                    lengths, block, compute, shape
                )
                rows.append({
                    "cell": f"C{cell_index}",
                    "cell_key": (f"C{cell_index}", heads, heads, 128, 8, capacity),
                    "workload": workload,
                    "block": block,
                    "compute": compute,
                    "features": features,
                    "time": sum(b * f for b, f in zip(beta, features)),
                })
    groups = v2.grouped(rows)
    expected = v2.expected_feature_map(groups)
    for target in ("exact", "expected"):
        result = v2.fit_path(groups, expected, target)
        assert result["target"] == target
        assert result["loso_deployment_regret"]["n"] >= 1
        assert result["acceptance_regret"]["n"] >= 1
        assert result["stress_regret"]["n"] >= 1
        assert all(value >= 0.0 for value in result["beta"])
