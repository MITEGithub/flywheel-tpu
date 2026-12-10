"""Fit and score the paged varlen attention block-weight model on measured data.

Usage, from this worktree:
    python benchmarks/softmax_attention/fit_paged_block_heuristic.py \
        --results results/paged_heuristic/fit \
        --cells results/paged_heuristic/cells.jsonl \
        --out results/paged_heuristic/model.json

Reads every `*.jsonl` record with status ok, prices each measured config with
the deployment (shared-prior expected) terms of its static shape, and solves
the seven nonnegative prices by relative-error least squares (ridge 1e-8).
The expected path is the same one production uses, so the fit learns the
ranking of the features the chooser can actually see; per-sequence lengths
stay out of the price.  Reports the condition number, MAPE, per-cell argmin
regret (in-sample and leave-one-cell-out), and writes the model.
"""

from __future__ import annotations

import argparse
import glob
import json
import pathlib
import statistics

import numpy as np

from flywheel_tpu.softmax_attention.config import BlockSizes
from flywheel_tpu.softmax_attention.paged_block_heuristic import (
    FEATURE_KEYS,
    expected_feature_terms,
)

RIDGE = 1.0e-8


def load_cells(path: pathlib.Path) -> dict[str, dict]:
    cells = {}
    for line in path.read_text().splitlines():
        if line.strip():
            cell = json.loads(line)
            spec = cell["cell"]
            name = spec["name"] if isinstance(spec, dict) else spec
            shape = dict(cell["shape"])
            shape["q_lengths"] = list(cell["lengths"]["q"])
            shape["k_lengths"] = list(cell["lengths"]["k"])
            shape.setdefault("causal", spec.get("causal", True)
                             if isinstance(spec, dict) else True)
            cells[name] = {"cell": name, "shape": shape}
    return cells


def load_measured(
    results: pathlib.Path,
) -> dict[str, dict[tuple[int, int, int, int], float]]:
    measured: dict[str, dict[tuple[int, int, int, int], float]] = {}
    for path in sorted(glob.glob(str(results / "*.jsonl"))):
        for line in open(path):
            record = json.loads(line)
            if record.get("status") != "ok" or record.get("median_ms") is None:
                continue
            config = record["config"]
            key = (
                int(config["block_q"]),
                int(config["block_kv"]),
                int(config["block_q_compute"]),
                int(config["block_kv_compute"]),
            )
            measured.setdefault(record["cell"]["name"], {})[key] = float(
                record["median_ms"]
            )
    return measured


def block_of(key) -> BlockSizes:
    return BlockSizes(
        block_q=key[0],
        block_kv=key[1],
        block_q_compute=key[2],
        block_kv_compute=key[3],
    )


def design_row(shape: dict, key) -> np.ndarray:
    terms = expected_feature_terms(
        total_q=int(shape["total_q"]),
        nseqs=int(shape["nseqs"]),
        max_seqlen_q=int(shape["max_seqlen_q"]),
        max_seqlen_k=int(shape["max_seqlen_k"]),
        page_size=int(shape["page_size"]),
        num_q_heads=int(shape["num_q_heads"]),
        num_kv_heads=int(shape["num_kv_heads"]),
        head_dim=int(shape["head_dim"]),
        causal=bool(shape.get("causal", True)),
        block=block_of(key),
        capacity=shape.get("capacity"),
    )
    return np.array([terms[name] for name in FEATURE_KEYS], float)


def solve(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    from scipy.optimize import lsq_linear

    rows = X / y[:, None]
    target = np.ones_like(y)
    A = np.vstack([rows, RIDGE * np.eye(X.shape[1])])
    b = np.concatenate([target, np.zeros(X.shape[1])])
    result = lsq_linear(A, b, bounds=(0.0, np.inf))
    return result.x


def predict(weights: np.ndarray, X: np.ndarray) -> np.ndarray:
    return X @ weights


def cell_regret(
    weights: np.ndarray,
    cells: dict[str, dict],
    measured: dict[str, dict],
) -> dict[str, dict]:
    rows = {}
    for cell, lattice in measured.items():
        shape = cells[cell]["shape"]
        keys = list(lattice)
        X = np.stack([design_row(shape, key) for key in keys])
        pick = keys[int(np.argmin(predict(weights, X)))]
        oracle = min(keys, key=lambda key: lattice[key])
        rows[cell] = {
            "pick": list(pick),
            "pick_ms": lattice[pick],
            "oracle": list(oracle),
            "oracle_ms": lattice[oracle],
            "regret": lattice[pick] / lattice[oracle] - 1.0,
        }
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=pathlib.Path, required=True)
    parser.add_argument("--cells", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()

    cells = load_cells(args.cells)
    measured = load_measured(args.results)
    X_rows, y_rows, owners = [], [], []
    for cell, lattice in measured.items():
        shape = cells[cell]["shape"]
        for key, ms in lattice.items():
            X_rows.append(design_row(shape, key))
            y_rows.append(ms)
            owners.append(cell)
    X = np.stack(X_rows)
    y = np.array(y_rows)
    owners = np.array(owners)

    weights = solve(X, y)
    fitted = predict(weights, X)
    relative = np.abs(fitted - y) / y
    # Condition of the design after column scaling, which is what the
    # relative-error solve sees; raw columns carry very different units
    # (const = 1 against work ~ 1e10).
    scale = X.std(axis=0)
    scaled = X / np.where(scale > 0.0, scale, 1.0)
    singular = np.linalg.svd(scaled, compute_uv=False)
    condition = float(singular[0] / singular[-1])

    picks = cell_regret(weights, cells, measured)
    regrets = [row["regret"] for row in picks.values()]

    loso = {}
    for cell in measured:
        mask = owners != cell
        cell_weights = solve(X[mask], y[mask])
        solo = cell_regret(
            cell_weights, {cell: cells[cell]}, {cell: measured[cell]}
        )
        loso[cell] = solo[cell]["regret"]

    payload = {
        "op": "paged",
        "chip": "TPU v6",
        "dtype": "bfloat16",
        "feature_keys": list(FEATURE_KEYS),
        "weights": {name: float(value) for name, value in zip(FEATURE_KEYS, weights)},
        "fit": {
            "rows": int(len(y)),
            "cells": len(measured),
            "condition": condition,
            "mape": float(relative.mean()),
            "max_relative_error": float(relative.max()),
            "zero_prices": [
                name for name, value in zip(FEATURE_KEYS, weights) if value == 0.0
            ],
        },
        "policy": {
            "mean_regret": statistics.fmean(regrets) if regrets else None,
            "max_regret": max(regrets) if regrets else None,
            "exact": sum(1 for value in regrets if value <= 1e-12),
            "rows": sorted(
                ({"cell": cell, **row} for cell, row in picks.items()),
                key=lambda row: -row["regret"],
            ),
        },
        "loso": {
            "mean_regret": statistics.fmean(loso.values()) if loso else None,
            "max_regret": max(loso.values()) if loso else None,
            "exact": sum(1 for value in loso.values() if value <= 1e-12),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + "\n")

    fit = payload["fit"]
    policy = payload["policy"]
    print(
        f"rows {fit['rows']} cells {fit['cells']} cond {condition:.1f} "
        f"MAPE {100 * fit['mape']:.3f}% maxerr "
        f"{100 * fit['max_relative_error']:.2f}% zero {fit['zero_prices']}"
    )
    print(
        f"in-sample mean {100 * (policy['mean_regret'] or 0):.3f}% "
        f"max {100 * (policy['max_regret'] or 0):.3f}% "
        f"exact {policy['exact']}/{len(regrets)}"
    )
    print(
        f"LOSO mean {100 * (payload['loso']['mean_regret'] or 0):.3f}% "
        f"max {100 * (payload['loso']['max_regret'] or 0):.3f}%"
    )
    for row in policy["rows"][:8]:
        print(
            f"  {100 * row['regret']:7.3f}%  {row['cell']}  "
            f"pick {row['pick']}  oracle {row['oracle']}"
        )


if __name__ == "__main__":
    main()
