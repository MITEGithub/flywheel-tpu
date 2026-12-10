"""Nonnegative relative-error least squares over measured times.

The model is the operator's own additive cost:

    time(shape, config) ~= sum_i price_i * feature_i(shape, config)

fitted on measured medians only. The objective is relative error
(``features / measured``), the prices are nonnegative, and a ridge of 1e-8
keeps the design matrix invertible without moving the fit.

Rows whose ``structural_factor`` is not 1 are not in the linear system: the
factor is multiplicative, not additive, and a linear fit would either zero it
or let it corrupt the additive prices. Those rows still score the policy; the
constant itself is copied from the operator into model.json.

``iterate`` uses the same measurements with the operator's current
``features``; it never touches the TPU. A legal config that has no measurement
and no failed smoke record blocks it (exit 5).
"""

from __future__ import annotations

import dataclasses
import json
import math
from typing import Any

import numpy as np

from . import contract, smoke, store

RIDGE = 1e-8
ZERO = 1e-12


@dataclasses.dataclass
class Row:
    cell: str
    shape: dict
    config: Any
    ms: float
    terms: list[float]


@dataclasses.dataclass
class CellData:
    cell: str
    shape: dict
    measured: dict[str, tuple[Any, float]]  # config_key -> (config, median_ms)


def solve_weights(
    A: np.ndarray, b: np.ndarray, ridge: float = RIDGE
) -> tuple[np.ndarray, float, np.ndarray]:
    """Nonnegative fit of ``A @ w ~= b``; returns (w, condition, live mask)."""
    from scipy.optimize import nnls

    col = np.linalg.norm(A, axis=0)
    live = col > 0
    weights = np.zeros(A.shape[1])
    if not live.any():
        return weights, math.inf, live
    scaled = A[:, live] / col[live]
    rows = scaled / b[:, None]
    if ridge > 0:
        rows = np.vstack([rows, math.sqrt(ridge) * np.eye(rows.shape[1])])
        target = np.concatenate([np.ones(len(b)), np.zeros(rows.shape[1])])
    else:
        target = np.ones(len(b))
    solution, _ = nnls(rows, target)
    weights[live] = solution / col[live]
    condition = float(np.linalg.cond(scaled)) if scaled.size else math.inf
    return weights, condition, live


def _term_row(op: Any, shape: dict, config: Any) -> list[float]:
    terms = op.features(shape, config)
    missing = [key for key in op.feature_keys if key not in terms]
    if missing:
        raise contract.ContractError(
            f"{op.name}.features() is missing {missing}"
        )
    return [float(terms[key]) for key in op.feature_keys]


def load_inputs(
    op: Any, exp: Any
) -> tuple[
    list[Row],
    list[Row],
    list[CellData],
    dict[str, Any],
]:
    """(fast rows, structural rows, per-cell measured, diagnostics).

    Only cells listed in cells.jsonl are fitted. A measurement on another
    shape is never used: it may be a held-out cell.
    """
    cells_file = store.cells_path(exp)
    if not cells_file.exists():
        raise contract.ToolError(
            f"no cells file at {cells_file}; the fit set is required", 4
        )
    try:
        cells = store.load_cells(cells_file)
    except ValueError as exc:
        raise contract.ToolError(str(exc), 4) from exc
    if not cells:
        raise contract.ToolError(f"{cells_file} has no cells", 4)
    measurements, bad = store.measurement_map(exp)
    if bad:
        raise contract.ToolError("; ".join(bad), 4)
    if not measurements:
        raise contract.ToolError(
            f"no measurements under {store.measurements_dir(exp)}", 4
        )
    smoke_table, smoke_problems = store.smoke_map(store.smoke_path(exp))
    smoke_present = store.smoke_path(exp).exists()

    fast: list[Row] = []
    structural: list[Row] = []
    data: dict[str, CellData] = {}
    diagnostics = {
        "smoke_present": smoke_present,
        "off_lattice": 0,
        "rejected_by_smoke": 0,
        "missing_configs": 0,
        "unusable_cells": [],
        "structural_rows": 0,
        "excluded_faster": [],
    }
    for row in cells:
        cell, shape = row["cell"], row["shape"]
        legal = op.legal(shape)
        legal_keys = {store.config_key(config): config for config in legal}
        measured: dict[str, tuple[Any, float]] = {}
        excluded: list[tuple[Any, float]] = []
        for (cell_name, key), record in sorted(measurements.items()):
            if cell_name != cell:
                continue
            if record.get("status") != smoke.OK:
                continue
            if record.get("median_ms") in (None, 0):
                continue
            if key not in legal_keys:
                diagnostics["off_lattice"] += 1
                excluded.append(
                    (record.get("config", key), float(record["median_ms"]))
                )
                continue
            config = legal_keys[key]
            if smoke_present:
                smoke_record = smoke_table.get((cell, key))
                if smoke_record is not None and (
                    smoke_record.get("status") != smoke.OK
                ):
                    diagnostics["rejected_by_smoke"] += 1
                    continue
            ms = float(record["median_ms"])
            factor = contract.structural_factor(op, shape, config)
            transform = getattr(op, "fit_transform", None)
            if callable(transform):
                include, scale = transform(shape, config)
            else:
                include, scale = factor == 1.0, 1.0
            terms = _term_row(op, shape, config)
            item = Row(cell, shape, config, ms / scale, terms)
            if include:
                fast.append(item)
            else:
                structural.append(item)
            measured[key] = (config, ms)
        if measured:
            data[cell] = CellData(cell, shape, measured)
        # Lattice audit: a measured config that legal() dropped and that beats
        # every in-lattice config is proof the lattice is incomplete. This is
        # the check whose absence let a 2.5x faster block family sit outside
        # the lattice through a whole round.
        if measured and excluded:
            best_key = min(measured, key=lambda key: measured[key][1])
            best_ms = measured[best_key][1]
            for config, ms in excluded:
                if ms < best_ms:
                    diagnostics["excluded_faster"].append(
                        {
                            "cell": cell,
                            "config": config,
                            "ms": ms,
                            "best_config": measured[best_key][0],
                            "best_ms": best_ms,
                            "speedup": best_ms / ms,
                        }
                    )
    for row in cells:
        if row["cell"] not in data:
            diagnostics["missing_configs"] += 1
            diagnostics["unusable_cells"].append(row["cell"])
    diagnostics["structural_rows"] = len(structural)
    return fast, structural, list(data.values()), diagnostics


def policy_regret(
    op: Any, weights: dict[str, float], cell_data: CellData
) -> dict:
    """Predicted pick and measured-regret on one cell's measured configs.

    This is a *fit diagnostic*: it asks how the model ranks configs on the
    measured shape itself, so it uses ``features`` (``selection=False``) even
    when the operator has ``predict_features``. Deployment selection lives in
    ``freeze``/``score`` and uses the length prior instead.
    """
    costs = {
        key: contract.predicted_cost(
            op, weights, cell_data.shape, config, selection=False
        )
        for key, (config, _) in cell_data.measured.items()
    }
    pick_key = min(costs, key=lambda key: (costs[key], key))
    pick_config, pick_ms = cell_data.measured[pick_key]
    best_key = min(cell_data.measured, key=lambda key: cell_data.measured[key][1])
    best_config, best_ms = cell_data.measured[best_key]
    return {
        "cell": cell_data.cell,
        "shape": cell_data.shape,
        "pick": pick_config,
        "pick_ms": pick_ms,
        "oracle": best_config,
        "oracle_ms": best_ms,
        "regret": pick_ms / best_ms - 1.0,
    }


def _regret_summary(results: list[dict]) -> dict:
    if not results:
        return {"cells": 0, "mean": None, "max": None, "per_cell": []}
    regrets = np.array([result["regret"] for result in results])
    return {
        "cells": len(results),
        "mean": float(regrets.mean()),
        "max": float(regrets.max()),
        "per_cell": sorted(results, key=lambda item: item["regret"]),
    }


def _fixed_weights(op: Any) -> dict[str, float]:
    """The prices the operator pins, validated against feature_keys."""
    fixed = getattr(op, "fixed_weights", None)
    if not fixed:
        return {}
    unknown = [key for key in fixed if key not in op.feature_keys]
    if unknown:
        raise contract.ContractError(
            f"{op.name}.fixed_weights keys are not in feature_keys: "
            f"{sorted(unknown)}"
        )
    return {key: float(value) for key, value in fixed.items()}


def _fit_weights(
    op: Any, fast: list[Row]
) -> tuple[dict[str, float], float, np.ndarray]:
    """Solve the free columns after removing the fixed columns' contribution.

    ``fixed_weights`` (when present) are prices the operator pins: the target
    becomes ``ms - sum(fixed_i * feature_i)`` and only the remaining columns
    enter ``solve_weights``. The returned weight dict and live mask still cover
    every ``feature_key`` in order, so ``model.json`` and write-back see the
    complete price vector.
    """
    fixed = _fixed_weights(op)
    keys = op.feature_keys
    free_indices = [i for i, key in enumerate(keys) if key not in fixed]
    A = np.array([row.terms for row in fast])
    b = np.array([row.ms for row in fast])
    if fixed:
        offset = np.zeros(len(b))
        for index, key in enumerate(keys):
            if key in fixed:
                offset += fixed[key] * A[:, index]
        target = b - offset
    else:
        target = b
    full = np.zeros(len(keys))
    live = np.zeros(len(keys), dtype=bool)
    if free_indices:
        solution, condition, live_free = solve_weights(
            A[:, free_indices], target
        )
        for column, index in enumerate(free_indices):
            full[index] = solution[column]
            live[index] = live_free[column]
    else:
        condition = math.inf
    for index, key in enumerate(keys):
        if key in fixed:
            full[index] = fixed[key]
            live[index] = fixed[key] != 0.0
    return (
        {key: float(full[index]) for index, key in enumerate(keys)},
        condition,
        live,
    )


def _group_counts(op: Any, cell_data: list[CellData]) -> dict[str, dict]:
    """Shape counts per operator-defined group, for rules keyed on shapes."""
    hook = getattr(op, "shape_groups", None)
    if not callable(hook):
        return {}
    counts: dict[str, dict] = {}
    for cell in cell_data:
        for name, value in hook(cell.shape).items():
            bucket = counts.setdefault(name, {})
            bucket[str(value)] = bucket.get(str(value), 0) + 1
    return counts


def _print_fit(
    op: Any,
    weights: dict[str, float],
    condition: float,
    live: np.ndarray,
    fast: list[Row],
    structural: list[Row],
    diagnostics: dict,
    in_sample: list[dict],
    loso: list[dict],
    out,
    groups: dict[str, dict] | None = None,
) -> None:
    text = ", ".join(
        f"{key}={weights[key]:.6g}" for key in op.feature_keys
    )
    print(f"weights: {text}", file=out)
    print(f"condition number: {condition:.1f}", file=out)
    zero = [
        key
        for key, live_flag in zip(op.feature_keys, live)
        if not live_flag or abs(weights[key]) <= ZERO
    ]
    print(
        "zero prices: "
        + (", ".join(zero) if zero else "(none)")
        + " -- a zero price means that term was not needed by this data, "
        "not that it is wrong",
        file=out,
    )
    if len(zero) * 2 > len(op.feature_keys):
        print(
            "note: most terms in the formula got a zero price; the feature "
            "set may have more columns than this data can separate",
            file=out,
        )
    A = np.array([row.terms for row in fast])
    b = np.array([row.ms for row in fast])
    predicted = A @ np.array([weights[key] for key in op.feature_keys])
    relative = np.abs(predicted / b - 1.0)
    print(
        f"fit rows: {len(fast)} over {len({r.cell for r in fast})} cells "
        f"({len(structural)} structural rows excluded, "
        f"{diagnostics['off_lattice']} off-lattice, "
        f"{diagnostics['rejected_by_smoke']} rejected by smoke)",
        file=out,
    )
    for name, bucket in (groups or {}).items():
        text = ", ".join(
            f"{value}: {count}"
            for value, count in sorted(bucket.items(), key=lambda kv: kv[0])
        )
        print(f"shapes per {name}: {text}", file=out)
    print(
        f"MAPE: {relative.mean() * 100:.3f}%  "
        f"max relative error: {relative.max() * 100:.3f}%",
        file=out,
    )
    faster = diagnostics.get("excluded_faster") or []
    if faster:
        print(
            f"lattice audit: {len(faster)} measured config(s) are excluded "
            "by legal() and faster than the best in-lattice config:",
            file=out,
        )
        for item in sorted(faster, key=lambda entry: -entry["speedup"]):
            print(
                f"  {item['cell']}: config={item['config']} "
                f"{item['ms']:.4f} ms vs in-lattice best "
                f"{item['best_ms']:.4f} ms (x{item['speedup']:.2f})",
                file=out,
            )
        print(
            "  -> legal() is missing configs the kernel accepts; add them "
            "before trusting this fit",
            file=out,
        )
    else:
        print(
            "lattice audit: every measured config is inside legal(), or no "
            "excluded config is faster",
            file=out,
        )
    summary = _regret_summary(in_sample)
    if summary["cells"]:
        print(
            f"in-sample shape regret: mean {summary['mean'] * 100:.3f}%, "
            f"max {summary['max'] * 100:.3f}% over {summary['cells']} cells",
            file=out,
        )
        for result in sorted(
            in_sample, key=lambda item: item["regret"], reverse=True
        ):
            print(
                f"    {result['regret'] * 100:6.2f}% {result['cell']} "
                f"pick={result['pick']} "
                f"oracle={result['oracle']}",
                file=out,
            )
    loso_summary = _regret_summary(loso)
    if loso_summary["cells"]:
        print(
            f"leave-one-shape-out regret: mean "
            f"{loso_summary['mean'] * 100:.3f}%, "
            f"max {loso_summary['max'] * 100:.3f}% over "
            f"{loso_summary['cells']} cells",
            file=out,
        )
    else:
        print("leave-one-shape-out regret: not enough cells", file=out)
    if diagnostics.get("missing_configs"):
        print(
            f"note: {diagnostics['missing_configs']} cells have no usable "
            "measurement and were left out of the fit: "
            + ", ".join(diagnostics["unusable_cells"]),
            file=out,
        )


def fit(
    op: Any,
    exp: Any,
    *,
    generation: str = "fit",
    strict_lattice: bool = False,
    out=None,
) -> dict:
    """Fit, print diagnostics, write model.json, return the payload.

    ``strict_lattice`` turns the lattice audit into a failure (exit 6) instead
    of a warning: a measured config outside ``legal()`` that beats every legal
    config on its shape proves the lattice is incomplete, and a fit on that
    lattice is not trustworthy.
    """
    import sys as _sys

    out = out or _sys.stdout
    fast, structural, cell_data, diagnostics = load_inputs(op, exp)
    if not fast:
        raise contract.ToolError(
            "no successful measurements in the fast regime; check smoke "
            "status and measurements (exit 4)",
            4,
        )
    weights, condition, live = _fit_weights(op, fast)

    in_sample = [
        policy_regret(op, weights, cell) for cell in cell_data
    ]

    # Leave one shape out, refit, score the held-out shape with the refit.
    by_cell: dict[str, list[Row]] = {}
    for row in fast:
        by_cell.setdefault(row.cell, []).append(row)
    loso: list[dict] = []
    for cell_data_item in cell_data:
        rows = by_cell.get(cell_data_item.cell)
        if not rows:
            continue
        kept = [row for row in fast if row.cell != cell_data_item.cell]
        if len(kept) < len(op.feature_keys) + 1:
            continue
        loso_weights, _, _ = _fit_weights(op, kept)
        loso.append(policy_regret(op, loso_weights, cell_data_item))

    _print_fit(
        op,
        weights,
        condition,
        live,
        fast,
        structural,
        diagnostics,
        in_sample,
        loso,
        out,
        groups=_group_counts(op, cell_data),
    )
    if strict_lattice and diagnostics.get("excluded_faster"):
        worst = max(
            diagnostics["excluded_faster"], key=lambda item: item["speedup"]
        )
        raise contract.ToolError(
            f"lattice audit failed: {len(diagnostics['excluded_faster'])} "
            f"measured config(s) outside legal() beat the in-lattice best; "
            f"worst {worst['cell']} config {worst['config']} is "
            f"{worst['speedup']:.2f}x faster (exit 6)",
            6,
        )

    A = np.array([row.terms for row in fast])
    b = np.array([row.ms for row in fast])
    predicted = A @ np.array([weights[key] for key in op.feature_keys])
    relative = np.abs(predicted / b - 1.0)
    payload = {
        "op": op.name,
        "chip": op.chip_dtype_key[0],
        "dtype": op.chip_dtype_key[1],
        "weights": weights,
        "fixed_weights": _fixed_weights(op),
        "feature_keys": list(op.feature_keys),
        "structural_constants": contract.structural_constants(op),
        "unidentifiable": (
            op.unidentifiable_terms()
            if callable(getattr(op, "unidentifiable_terms", None))
            else {}
        ),
        "fit": {
            "generation": generation,
            "rows": len(fast),
            "cells": len({row.cell for row in fast}),
            "condition_number": condition,
            "mape": float(relative.mean()),
            "max_relative_error": float(relative.max()),
            "zero_prices": [
                key
                for key in op.feature_keys
                if abs(weights[key]) <= ZERO
            ],
            "ridge": RIDGE,
            "structural_rows_excluded": len(structural),
            "off_lattice": diagnostics["off_lattice"],
            "excluded_faster": diagnostics.get("excluded_faster", []),
            "rejected_by_smoke": diagnostics["rejected_by_smoke"],
            "loo_shape_regret": _regret_summary(loso),
            "in_sample_shape_regret": _regret_summary(in_sample),
        },
        "measurements_sha256": store.measurements_sha256(exp),
        "created_at_utc": store.utc_now(),
    }
    # Re-fitting unchanged data must keep the file bytes: ``score`` pins the
    # model by file sha256, and a fresh ``created_at_utc`` would refuse a batch
    # frozen against this exact fit. Only the timestamp differs, so keep the
    # previous payload.
    previous = store.read_json(store.model_path(exp))
    if previous is not None:
        without_time = {
            key: value
            for key, value in previous.items()
            if key != "created_at_utc"
        }
        fresh = {
            key: value
            for key, value in payload.items()
            if key != "created_at_utc"
        }
        # Compare the JSON form: the file has stringified int keys in the
        # structural constants, the fresh payload still has int keys.
        as_json = json.loads(json.dumps(fresh))
        if store.canonical(without_time) == store.canonical(as_json):
            print(
                f"model unchanged; kept {store.model_path(exp)} "
                f"(created {previous.get('created_at_utc')})",
                file=out,
            )
            return previous
    store.write_json(store.model_path(exp), payload)
    print(f"wrote {store.model_path(exp)}", file=out)
    return payload


def sweep(
    op: Any,
    exp: Any,
    variants: list[dict],
    *,
    out=None,
) -> list[dict]:
    """Score variant overrides by in-sample and leave-one-shape-out regret.

    Each variant is ``{"name": ..., "overrides": {...}}``; the operator applies
    them through ``apply_variant`` and restores its constants afterwards.
    Nothing is written: the point is choosing constants (theta/beta/fold-in-
    steps) before a fit, not producing a model.
    """
    import sys as _sys

    out = out or _sys.stdout
    hook = getattr(op, "apply_variant", None)
    if not callable(hook):
        raise contract.ToolError(
            f"{op.name}: fit --sweep needs apply_variant(overrides)", 4
        )
    if not variants:
        raise contract.ToolError("sweep: the variant list is empty", 4)
    results: list[dict] = []
    for index, row in enumerate(variants, 1):
        name = str(row.get("name") or f"variant-{index}")
        overrides = row.get("overrides") or {}
        with hook(overrides):
            fast, structural, cell_data, diagnostics = load_inputs(op, exp)
            if not fast:
                raise contract.ToolError(
                    f"sweep: {name} leaves no successful measurements", 4
                )
            weights, condition, _ = _fit_weights(op, fast)
            in_sample = [
                policy_regret(op, weights, cell) for cell in cell_data
            ]
            by_cell: dict[str, list[Row]] = {}
            for row_item in fast:
                by_cell.setdefault(row_item.cell, []).append(row_item)
            loso: list[dict] = []
            for cell in cell_data:
                if not by_cell.get(cell.cell):
                    continue
                kept = [r for r in fast if r.cell != cell.cell]
                if len(kept) < len(op.feature_keys) + 1:
                    continue
                loso_weights, _, _ = _fit_weights(op, kept)
                loso.append(policy_regret(op, loso_weights, cell))
            summary = _regret_summary(loso)
            in_summary = _regret_summary(in_sample)
        result = {
            "name": name,
            "overrides": overrides,
            "condition_number": condition,
            "weights": weights,
            "in_sample": in_summary,
            "loso": summary,
        }
        results.append(result)
        print(
            f"{name:32s} in-sample {in_summary['mean'] * 100:6.3f}% / "
            f"{in_summary['max'] * 100:6.3f}%   LOSO "
            f"{summary['mean'] * 100:6.3f}% / {summary['max'] * 100:6.3f}%"
            + (f"   cond {condition:.1f}" if condition != math.inf else ""),
            file=out,
        )
    best = min(results, key=lambda item: (item["loso"]["mean"], item["loso"]["max"]))
    print(f"best by LOSO: {best['name']}", file=out)
    return results


def untested_configs(
    op: Any, exp: Any
) -> list[dict]:
    """Legal configs with neither a successful measurement nor a failed smoke.

    A config that smoke rejected is known and cannot be timed, so it does not
    block an iterated fit. Anything else means the legal set grew after the
    measurements were taken.
    """
    try:
        cells = store.load_cells(store.cells_path(exp))
    except ValueError as exc:
        raise contract.ToolError(str(exc), 4) from exc
    measurements, _ = store.measurement_map(exp)
    smoke_table, _ = store.smoke_map(store.smoke_path(exp))
    missing: list[dict] = []
    for row in cells:
        cell, shape = row["cell"], row["shape"]
        for config in op.legal(shape):
            key = store.config_key(config)
            record = measurements.get((cell, key))
            measured_ok = record is not None and (
                record.get("status") == smoke.OK
            ) and record.get("median_ms") not in (None, 0)
            smoke_record = smoke_table.get((cell, key))
            known_bad = smoke_record is not None and (
                smoke_record.get("status") != smoke.OK
            )
            if not measured_ok and not known_bad:
                missing.append({"cell": cell, "config": config})
    return missing


def iterate(op: Any, exp: Any, out=None) -> dict:
    """Re-solve prices with the current features; refuse if legal grew."""
    if not store.model_path(exp).exists():
        raise contract.ToolError(
            f"no model at {store.model_path(exp)}; run `fit` first", 4
        )
    missing = untested_configs(op, exp)
    if missing:
        preview = "; ".join(
            f"{item['cell']} {item['config']}" for item in missing[:5]
        )
        raise contract.ToolError(
            f"the current legal set contains {len(missing)} configs with no "
            f"measurement: {preview} -- measure them before iterating (exit 5)",
            5,
        )
    return fit(op, exp, generation="iterate", out=out)


def load_model(exp: Any, op: Any) -> dict:
    payload = store.read_json(store.model_path(exp))
    if payload is None:
        raise contract.ToolError(
            f"no model.json at {store.model_path(exp)}", 4
        )
    keys = payload.get("feature_keys")
    if list(keys or []) != list(op.feature_keys):
        raise contract.ContractError(
            "model.json feature_keys do not match the operator's current "
            f"feature_keys: {keys} vs {list(op.feature_keys)}"
        )
    weights = payload.get("weights") or {}
    missing = [key for key in op.feature_keys if key not in weights]
    if missing:
        raise contract.ContractError(f"model.json is missing weights {missing}")
    fixed = _fixed_weights(op)
    recorded = payload.get("fixed_weights") or {}
    if {key: float(value) for key, value in recorded.items()} != fixed:
        raise contract.ContractError(
            "model.json fixed_weights do not match the operator's current "
            f"fixed_weights: {recorded} vs {fixed}"
        )
    return payload
