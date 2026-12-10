"""Fit, freeze and score the ragged dense-forward cost model (host only).

Subcommands:

    fit     fit the seven non-negative additive prices on measured fit events
    freeze  choose one config per held-out cell from the shared prior, then
            write a timestamped + hashed prediction file BEFORE measuring
    score   compare the frozen choices with the measured held-out oracle

The model is the one in `fwd_block_heuristic` (VarlenFwdCostWeights). `fit`
uses the exact per-sequence features; `freeze` uses the expected features over
the shared prior, which is what production sees.

Usage:
    PYTHONPATH=. .venv/bin/python \
        benchmarks/softmax_attention/fit_fwd_varlen.py fit \
        --events results/fwd_varlen/fit_events \
        --events results/fwd_varlen/round5_events \
        --roundrobin results/fwd_varlen/round6_rr \
        --out results/fwd_varlen/fit_weights_deployed.json
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from flywheel_tpu.core.tiling import round_up
from flywheel_tpu.softmax_attention import fwd_block_heuristic as fwd

# `const` is in the cost dataclass but is not fitted: under the relative-error
# objective its design column is 1 / measured_ms, which varies across rows and
# turns a per-config intercept into a per-row shrinker. Fitting it changed the
# shared prices and cost the LOSO selection up to 60% on one cell, so it stays
# at zero (see results/fwd_varlen/README).
TERMS = (
    "const", "program", "tiles", "q_dma", "kv_dma", "mma", "pad",
    "processed",
)
FIT_TERMS = (
    "program", "tiles", "q_dma", "kv_dma", "mma", "pad", "processed",
)
CHIP = "TPU v6e"
DTYPE = "bfloat16"
RIDGE = 1e-8


def _config(entry: dict[str, Any]) -> fwd.FwdBlockConfig:
    return fwd.FwdBlockConfig(
        block_q=entry["block_q"],
        block_kv=entry["block_kv"],
        block_q_compute=entry["block_q_compute"],
        block_kv_compute=entry["block_kv_compute"],
        num_stages=entry["num_stages"],
        head_fold=entry["head_fold"],
        qkv_layout="head_dim_minor",
        transposed_pv=False,
    )


def load_events(directory: Path) -> list[dict[str, Any]]:
    """The successful timing event of every cell file, sorted by cell."""
    events = []
    for path in sorted(directory.glob("*.jsonl")):
        last = None
        for line in path.read_text().splitlines():
            if line.strip():
                last = json.loads(line)
        if last is None:
            continue
        if last.get("status") != "ok" or last.get("median_ms") is None:
            print(f"[skip] {path.name}: {last.get('status')}")
            continue
        events.append(last)
    if not events:
        raise SystemExit(f"no successful timing events under {directory}")
    return events


def design(
    events: list[dict[str, Any]], *, exact: bool
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    rows = []
    ys = []
    used = []
    for event in events:
        shape = event["shape"]
        config = _config(event["config"])
        lengths = shape["lengths"]
        terms = fwd.varlen_feature_terms(
            num_tokens=sum(lengths),
            nseqs=shape["nseqs"],
            num_heads=shape["num_heads"],
            num_kv_heads=shape["num_kv_heads"],
            head_dim=shape["head_dim"],
            config=config,
            causal=bool(shape["causal"]),
            lengths=lengths if exact else None,
            bases=None if exact else fwd.bases_at_mean(sum(lengths) / len(lengths)),
        )
        rows.append([terms[name] for name in FIT_TERMS])
        ys.append(float(event["median_ms"]))
        used.append(event)
    return np.asarray(rows), np.asarray(ys), used


def nnls_rel(X: np.ndarray, y: np.ndarray, ridge: float = RIDGE) -> np.ndarray:
    """Non-negative least squares on relative error, with a tiny ridge."""
    from scipy.optimize import nnls

    A = X / y[:, None]
    b = np.ones_like(y)
    if ridge:
        A = np.vstack([A, math.sqrt(ridge) * np.eye(X.shape[1])])
        b = np.concatenate([b, np.zeros(X.shape[1])])
    weights, _ = nnls(A, b)
    return weights


def _mape(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    return float(np.mean(np.abs(X @ w / y - 1.0)))


def _log_r2(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    pred = X @ w
    mask = (pred > 0) & (y > 0)
    if mask.sum() < 2:
        return float("nan")
    ly = np.log(y[mask])
    lp = np.log(pred[mask])
    ss_res = float(np.sum((ly - lp) ** 2))
    ss_tot = float(np.sum((ly - ly.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot else float("nan")


def _family(cell: str) -> str:
    return cell.split("-n", 1)[0]


def fit_summary(
    X: np.ndarray, y: np.ndarray, w: np.ndarray, used: list[dict[str, Any]]
) -> dict[str, Any]:
    A = np.vstack([X / y[:, None], math.sqrt(RIDGE) * np.eye(X.shape[1])])
    cells = [event["cell"].rsplit("-b", 1)[0] for event in used]
    families = [_family(cell) for cell in cells]
    weight_row = {"const": 0.0}
    weight_row.update({name: float(value) for name, value in zip(FIT_TERMS, w)})
    active = [name for name in TERMS if weight_row[name] > 1e-12]
    zero = [name for name in TERMS if name not in active]
    per_family = {}
    for family in sorted(set(families)):
        idx = [i for i, value in enumerate(families) if value == family]
        per_family[family] = {
            "rows": len(idx),
            "mape": _mape(X[idx], y[idx], w),
        }
    loso = {}
    loso_rows = []
    for cell in sorted(set(cells)):
        test = [i for i, value in enumerate(cells) if value == cell]
        train = [i for i, value in enumerate(cells) if value != cell]
        w_cell = nnls_rel(X[train], y[train])
        loso_rows.append(
            {
                "cell": cell,
                "mape": _mape(X[test], y[test], w_cell),
            }
        )
    if loso_rows:
        values = [row["mape"] for row in loso_rows]
        loso = {
            "mean": float(np.mean(values)),
            "max": float(np.max(values)),
            "worst": max(loso_rows, key=lambda row: row["mape"]),
            "rows": loso_rows,
        }
    column_range = {
        name: [float(X[:, i].min()), float(X[:, i].max())]
        for i, name in enumerate(FIT_TERMS)
    }
    return {
        "rows": int(X.shape[0]),
        "cells": len(set(cells)),
        "weights": weight_row,
        "active": active,
        "zero": zero,
        "condition_number": float(np.linalg.cond(A)),
        "mape": _mape(X, y, w),
        "log_r2": _log_r2(X, y, w),
        "per_family": per_family,
        "loso": loso,
        "column_range": column_range,
    }


def merge_events(
    event_dirs: list[Path], roundrobin_dirs: list[Path] | None = None
) -> list[dict[str, Any]]:
    """Base sweeps plus later interleaved repeats.

    A repeat of a cell already present replaces that cell's median. A repeat
    whose full config was not in the base sweep is appended; dropping it would
    leave the production lattice point out of the fit. A later directory wins
    over an earlier one.
    """
    events: list[dict[str, Any]] = []
    for directory in event_dirs:
        events.extend(load_events(directory))
    index = {event["cell"]: i for i, event in enumerate(events)}
    for directory in roundrobin_dirs or ():
        replaced = added = 0
        for event in load_events(directory):
            cell = event["cell"]
            if cell in index:
                events[index[cell]]["median_ms"] = float(event["median_ms"])
                replaced += 1
            else:
                events.append(event)
                index[cell] = len(events) - 1
                added += 1
        print(
            f"[roundrobin] replaced {replaced} and added {added} "
            f"rows from {directory}"
        )
    return events


def _tag(config: dict[str, Any]) -> str:
    return (
        f"b{int(config['block_q'])}qc{int(config['block_q_compute'])}"
        f"kvc{int(config['block_kv_compute'])}f{int(config['head_fold'])}"
    )


def _base(cell: str) -> str:
    return cell.rsplit("-b", 1)[0]


def _as_config(chosen: Any) -> dict[str, Any] | None:
    if chosen is None:
        return None
    if dataclasses.is_dataclass(chosen):
        return dataclasses.asdict(chosen)
    return dict(chosen)


def score_measured(
    events: list[dict[str, Any]],
    choose,
    legal_tags=None,
) -> dict[str, Any]:
    """Regret of a chooser against measured configs of the same cell.

    A choice with no measurement is counted separately and is not given a
    regret. When `legal_tags` is set, the oracle is the fastest measured
    config inside that lattice; otherwise it is the fastest measurement.
    """
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for event in events:
        grouped.setdefault(_base(event["cell"]), {})[
            _tag(event["config"])
        ] = event
    rows = []
    for base, measured in sorted(grouped.items()):
        shape = next(iter(measured.values()))["shape"]
        allowed = None if legal_tags is None else set(legal_tags(shape))
        pool = measured
        if allowed is not None:
            pool = {
                tag: event
                for tag, event in measured.items()
                if tag in allowed
            }
        chosen = _as_config(choose(shape))
        if chosen is None:
            rows.append({"cell": base, "status": "declined"})
            continue
        if not pool:
            rows.append(
                {
                    "cell": base,
                    "status": "unmeasured",
                    "chosen": _tag(chosen),
                }
            )
            continue
        oracle = min(pool.values(), key=lambda event: float(event["median_ms"]))
        tag = _tag(chosen)
        picked = pool.get(tag)
        if picked is None:
            rows.append(
                {
                    "cell": base,
                    "status": "unmeasured",
                    "chosen": tag,
                    "oracle_ms": float(oracle["median_ms"]),
                }
            )
            continue
        regret = float(picked["median_ms"]) / float(oracle["median_ms"]) - 1.0
        row = {
            "cell": base,
            "status": "ok",
            "chosen": tag,
            "regret": regret,
            "picked_ms": float(picked["median_ms"]),
            "oracle_ms": float(oracle["median_ms"]),
            "measured_configs": len(pool),
        }
        if allowed is not None:
            row["missing_candidates"] = len(allowed - set(measured))
        rows.append(row)
    scored = [row["regret"] for row in rows if row["status"] == "ok"]
    summary: dict[str, Any] = {
        "cells": len(rows),
        "scored": len(scored),
        "unmeasured": sum(row["status"] == "unmeasured" for row in rows),
        "declined": sum(row["status"] == "declined" for row in rows),
        "rows": rows,
    }
    if scored:
        summary["exact"] = sum(value <= 1e-9 for value in scored)
        summary["mean_regret"] = float(np.mean(scored))
        summary["max_regret"] = float(np.max(scored))
    return summary


def production_choice(shape: dict[str, Any], *, choose=None):
    """The deployed chooser, given only compile-time shape fields."""
    if choose is None:
        choose = fwd.choose_fwd_varlen_block_config
    lengths = [int(length) for length in shape["lengths"]]
    num_tokens = sum(lengths)
    return choose(
        num_tokens=num_tokens,
        nseqs=int(shape["nseqs"]),
        num_heads=int(shape["num_heads"]),
        num_kv_heads=int(shape["num_kv_heads"]),
        head_dim=int(shape["head_dim"]),
        head_dim_v=int(shape.get("head_dim_v", shape["head_dim"])),
        causal=bool(shape["causal"]),
        max_seqlen=max(lengths),
        padded_total=round_up(num_tokens, 128),
        chip=CHIP,
        dtype=DTYPE,
        lengths=None,
        bases=None,
    )


def _candidate_tags(shape: dict[str, Any]) -> set[str]:
    lengths = [int(length) for length in shape["lengths"]]
    points = fwd.varlen_candidates(
        num_heads=int(shape["num_heads"]),
        num_kv_heads=int(shape["num_kv_heads"]),
        head_dim=int(shape["head_dim"]),
        head_dim_v=int(shape.get("head_dim_v", shape["head_dim"])),
        causal=bool(shape["causal"]),
        max_seqlen=max(lengths),
        padded_total=round_up(sum(lengths), 128),
    )
    return {_tag(dataclasses.asdict(config)) for config in points}


def fold_audit(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Spans where a measured fold beats the fold the production table picks."""
    grouped: dict[tuple, list[dict[str, Any]]] = {}
    for event in events:
        config = event["config"]
        key = (
            _base(event["cell"]),
            int(config["block_q"]),
            int(config["block_q_compute"]),
            int(config["block_kv_compute"]),
        )
        grouped.setdefault(key, []).append(event)
    disagreements = []
    for (cell, span, q_compute, kv_compute), group in sorted(grouped.items()):
        folds = {
            int(event["config"]["head_fold"]): float(event["median_ms"])
            for event in group
        }
        if len(folds) < 2:
            continue
        shape = group[0]["shape"]
        expected = fwd.varlen_fold_for(
            span=span,
            causal=bool(shape["causal"]),
            num_heads=int(shape["num_heads"]),
            head_dim=int(shape["head_dim"]),
            head_dim_v=int(shape.get("head_dim_v", shape["head_dim"])),
        )
        best = min(folds, key=folds.get)
        if best != expected:
            disagreements.append(
                {
                    "cell": cell,
                    "span": span,
                    "q_compute": q_compute,
                    "kv_compute": kv_compute,
                    "table_fold": expected,
                    "best_fold": best,
                    "folds_ms": folds,
                }
            )
    return disagreements


def cmd_fit(args) -> int:
    events = merge_events(args.events, args.roundrobin)
    X, y, used = design(events, exact=True)
    w = nnls_rel(X, y)
    summary = fit_summary(X, y, w, used)
    summary["fitted_at"] = datetime.now(timezone.utc).isoformat()
    summary["events_sha256"] = hashlib.sha256(
        json.dumps(events, sort_keys=True).encode()
    ).hexdigest()
    summary["term_order"] = list(TERMS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


def _weights_from(summary: dict[str, Any]) -> fwd.VarlenFwdCostWeights:
    return fwd.VarlenFwdCostWeights(
        device=CHIP,
        dtype=DTYPE,
        **{name: float(summary["weights"][name]) for name in TERMS},
    )


def cmd_freeze(args) -> int:
    summary = json.loads(args.fit.read_text())
    weights = _weights_from(summary)
    cells = [
        json.loads(line)
        for line in args.cells.read_text().splitlines()
        if line.strip()
    ]
    predictions = []
    for cell in cells:
        shape = cell["shape"]
        lengths = shape["lengths"]
        num_tokens = sum(lengths)
        nseqs = shape["nseqs"]
        max_seqlen = max(lengths)
        padded_total = round_up(num_tokens, 128)
        points = fwd.varlen_candidates(
            num_heads=shape["num_heads"],
            num_kv_heads=shape["num_kv_heads"],
            head_dim=shape["head_dim"],
            head_dim_v=shape["head_dim"],
            causal=bool(shape["causal"]),
            max_seqlen=max_seqlen,
            padded_total=padded_total,
        )
        costs = []
        for config in points:
            costs.append(
                (
                    weights.cost(
                        num_tokens=num_tokens,
                        nseqs=nseqs,
                        num_heads=shape["num_heads"],
                        num_kv_heads=shape["num_kv_heads"],
                        head_dim=shape["head_dim"],
                        config=config,
                        causal=bool(shape["causal"]),
                        bases=fwd.bases_at_mean_given_max(
                            num_tokens / nseqs,
                            max_seqlen,
                            nseqs,
                            capacity=num_tokens,
                        ),
                    ),
                    config,
                )
            )
        cost, chosen = min(
            costs,
            key=lambda item: (
                item[0],
                -item[1].block_q_compute,
                -item[1].block_kv_compute,
                -item[1].block_q,
            ),
        )
        predictions.append(
            {
                "cell": cell["cell"],
                "shape": shape,
                "config": dataclasses.asdict(chosen),
                "predicted_cost": cost,
                "num_candidates": len(points),
            }
        )
        print(
            f"{cell['cell']}: b{chosen.block_q} qc{chosen.block_q_compute}"
            f" kvc{chosen.block_kv_compute} f{chosen.head_fold}"
            f" (cost {cost:.4f}, {len(points)} candidates)"
        )
    doc = {
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "model": "varlen-fwd-additive-7",
        "chip": CHIP,
        "dtype": DTYPE,
        "weights": summary["weights"],
        "fit_events_sha256": summary["events_sha256"],
        "predictions": predictions,
    }
    payload = json.dumps(doc, sort_keys=True, indent=1)
    doc["sha256"] = hashlib.sha256(payload.encode()).hexdigest()
    text = json.dumps(doc, sort_keys=True, indent=1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(f"frozen {len(predictions)} held-out predictions -> {args.out}")
    print(f"sha256 {doc['sha256']}")
    return 0


def cmd_score(args) -> int:
    frozen = json.loads(args.frozen.read_text())
    events = {event["cell"]: event for event in load_events(args.events)}
    rows = []
    for prediction in frozen["predictions"]:
        base = prediction["cell"]
        config = prediction["config"]
        tag = (
            f"b{config['block_q']}qc{config['block_q_compute']}"
            f"kvc{config['block_kv_compute']}f{config['head_fold']}"
        )
        picked_cell = f"{base}-{tag}"
        # Every config of this cell is named `<cell>-b<block_q>qc...`; the
        # lattice tags cannot collide across cells.
        measured = [
            (name, event)
            for name, event in events.items()
            if name.startswith(base + "-b")
        ]
        picked = events.get(picked_cell)
        if not measured:
            rows.append({"cell": base, "error": "no measured configs"})
            continue
        oracle_name, oracle = min(
            measured, key=lambda item: item[1]["median_ms"]
        )
        if picked is None:
            rows.append(
                {
                    "cell": base,
                    "error": f"chosen config not measured: {picked_cell}",
                    "oracle_cell": oracle_name,
                    "oracle_ms": oracle["median_ms"],
                }
            )
            continue
        regret = picked["median_ms"] / oracle["median_ms"] - 1.0
        rows.append(
            {
                "cell": base,
                "picked_cell": picked_cell,
                "picked_ms": picked["median_ms"],
                "oracle_cell": oracle_name,
                "oracle_ms": oracle["median_ms"],
                "regret": regret,
                "measured_configs": len(measured),
            }
        )
    regret_rows = [row for row in rows if "regret" in row]
    if regret_rows:
        regrets = [row["regret"] for row in regret_rows]
        summary = {
            "cells": len(rows),
            "scored": len(regret_rows),
            "exact": sum(1 for value in regrets if value <= 1e-9),
            "mean_regret": float(np.mean(regrets)),
            "max_regret": float(np.max(regrets)),
        }
    else:
        summary = {"cells": len(rows), "scored": 0}
    doc = {
        "scored_at": datetime.now(timezone.utc).isoformat(),
        "frozen_sha256": frozen.get("sha256"),
        "summary": summary,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=1))
    print(json.dumps(summary, indent=1))
    for row in rows:
        print(json.dumps(row))
    return 0


def cmd_score_production(args) -> int:
    events = merge_events(args.events, args.roundrobin)
    summary = score_measured(
        events, production_choice, legal_tags=_candidate_tags
    )
    summary["fold_disagreements"] = fold_audit(events)
    summary["scored_at"] = datetime.now(timezone.utc).isoformat()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=1))
    public = {
        key: summary[key]
        for key in (
            "cells", "scored", "unmeasured", "declined", "exact",
            "mean_regret", "max_regret",
        )
        if key in summary
    }
    public["fold_disagreements"] = len(summary["fold_disagreements"])
    public["incomplete"] = sum(
        row.get("missing_candidates", 0) > 0 for row in summary["rows"]
    )
    print(json.dumps(public, indent=1))
    for row in summary["rows"]:
        if row["status"] != "ok":
            print(json.dumps(row))
    for row in summary["fold_disagreements"]:
        print(json.dumps(row))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("fit")
    fit.add_argument(
        "--events", type=Path, action="append", required=True,
        help="event directory; repeat to merge several sweeps",
    )
    fit.add_argument(
        "--roundrobin", type=Path, action="append", default=None,
        help="optional interleaved-round directory; medians replace the "
        "same plans and new configs are added; repeat to merge several",
    )
    fit.add_argument("--out", type=Path, required=True)
    fit.set_defaults(func=cmd_fit)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--fit", type=Path, required=True)
    freeze.add_argument("--cells", type=Path, required=True)
    freeze.add_argument("--out", type=Path, required=True)
    freeze.set_defaults(func=cmd_freeze)
    score = sub.add_parser("score")
    score.add_argument("--frozen", type=Path, required=True)
    score.add_argument("--events", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    score.set_defaults(func=cmd_score)
    deployed = sub.add_parser("score-production")
    deployed.add_argument(
        "--events", type=Path, action="append", required=True,
    )
    deployed.add_argument(
        "--roundrobin", type=Path, action="append", default=None,
    )
    deployed.add_argument("--out", type=Path, required=True)
    deployed.set_defaults(func=cmd_score_production)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
