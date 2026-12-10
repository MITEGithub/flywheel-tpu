"""Fit the fused-GDN prefill tile heuristic on the 2026-11-18 v6e sweep.

The harness reads the measured per-cell records (candidate screens and full
finalists), assigns cells to a fit / validation split by a stable hash of the
exact shape, and fits the heuristic's nine linear cost terms by nonnegative
relative-error least squares. Ragged-batch measurements from
measure_gdn_varlen.py can be mixed in with --varlen; they use the exact
per-sequence tile boundaries and are fit-only (never hash-split). It prints
the design diagnostics and the
per-cell argmin regret the fitted policy would take, and --write rewrites the
weights in flywheel_tpu/linear_attention/gdn_block_heuristic.py's model.json.

Usage, on the host:
  uv run --with numpy --with scipy python3 \
      benchmarks/linear_attention/distill_gdn_block_heuristic.py fit [--write]
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import pathlib
import re
import sys

import numpy as np
from scipy.optimize import lsq_linear

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from flywheel_tpu.linear_attention import gdn_block_heuristic as gdn  # noqa: E402
from flywheel_tpu.linear_attention import (  # noqa: E402
    gdn_varlen_offline as offline,
)

ROOT = (
    REPO / "benchmarks/linear_attention/results/gdn_tune_20261118"
)
MODEL_PATH = REPO / "results/gdn_heuristic/model.json"
RIDGE = 1.0e-8
FEATURE_KEYS = (
    "const", "program", "step", "tile", "dma", "halo",
    "chunk_math", "state_math", "conv_math", "pad",
)
_COUNTER_FILES = {
    "summary.jsonl", "cells.jsonl", "cells_full_407.jsonl",
    "cells_trimmed.jsonl", "cells_supplement.jsonl", "dataset.jsonl",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "report"), default="fit",
                        nargs="?")
    parser.add_argument("--root", type=pathlib.Path, default=ROOT)
    parser.add_argument("--out", type=pathlib.Path, default=MODEL_PATH)
    parser.add_argument("--write", action="store_true")
    parser.add_argument(
        "--varlen", type=pathlib.Path, action="append", default=[],
        help="measure_gdn_varlen output (JSON or JSONL); repeatable",
    )
    return parser.parse_args(argv)


def _normalize_shape(shape: dict) -> dict:
    """A shape with an explicit `lengths` list.

    A measure_gdn_varlen shape already carries `lengths`; a legacy sweep shape
    carries `nseqs` + `seq` and becomes `[seq] * nseqs`.
    """
    shape = dict(shape)
    if shape.get("lengths") is not None:
        lengths = [int(length) for length in shape["lengths"]]
        shape["lengths"] = lengths
        shape.setdefault("nseqs", len(lengths))
        if "seq" not in shape and lengths:
            shape["seq"] = sum(lengths) / len(lengths)
    else:
        nseqs = int(shape["nseqs"])
        seq = int(shape["seq"])
        shape["lengths"] = [seq] * nseqs
    return shape


def parse_cell(cell) -> dict:
    """Parse a legacy cell string (or a shape object) into a normalized shape.

    A cell string may also carry a `l<comma-separated lengths>` segment, and a
    JSON object string is parsed directly; both make `nseqs = len(lengths)`.
    """
    if isinstance(cell, dict):
        return _normalize_shape(cell)
    text = cell.strip()
    if text.startswith("{"):
        return _normalize_shape(json.loads(text))
    parts = text.split("-")
    match = re.match(r"kq(\d+)v(\d+)", parts[1])
    d_k, d_v = parts[2][1:].split("x")
    shape = {
        "n_kq": int(match.group(1)),
        "n_v": int(match.group(2)),
        "d_k": int(d_k),
        "d_v": int(d_v),
        "kernel_size": int(parts[3][1:]),
        "nseqs": int(parts[4][1:]),
        "seq": int(parts[5][1:]),
    }
    for part in parts[6:]:
        if re.fullmatch(r"l[\d,]+", part):
            lengths = [int(value) for value in part[1:].split(",")]
            shape["lengths"] = lengths
            shape["nseqs"] = len(lengths)
            break
    return _normalize_shape(shape)


def _shape_key(shape: dict) -> tuple:
    """A hashable key for a shape whose `lengths` is a list."""
    return tuple(
        sorted(
            (key, tuple(value) if isinstance(value, list) else value)
            for key, value in shape.items()
        )
    )


def split_of(shape: dict) -> str:
    key = (
        "gdn-split-v1#gdn|{nseqs}|{seq}|{n_kq}|{n_v}|{d_k}|{d_v}"
        "|{kernel_size}|bfloat16"
    ).format(**shape)
    x = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 100
    return "fit" if x < 70 else "validation" if x < 85 else "held_out"


def load_measurements(root: pathlib.Path):
    """(shape, tile, chunk, median_ms) for every usable measured config.

    Screening and finalist protocols agree to 0.1% on the 1079 configs both
    measured; the screen time is used uniformly, preferring the finalist
    value when a config has one.
    """
    cells: dict[str, dict] = {}
    for path in sorted(glob.glob(str(root / "*.jsonl"))) + sorted(
        glob.glob(str(root / "refine" / "*.jsonl"))
    ):
        if pathlib.Path(path).name in _COUNTER_FILES:
            continue
        for line in open(path):
            rec = json.loads(line)
            if rec.get("kind") not in ("candidate", "finalist"):
                continue
            if rec.get("status") != "ok":
                continue
            cell = cells.setdefault(rec["cell"], {})
            key = (rec["tile"], rec["chunk"])
            if rec["kind"] == "finalist" or key not in cell:
                cell[key] = rec["median_ms"]
    out = []
    for cell, configs in cells.items():
        shape = parse_cell(cell)
        for (tile, chunk), ms in configs.items():
            out.append((shape, tile, chunk, ms))
    return out


def load_varlen(paths) -> list[tuple[dict, int, int, float]]:
    """(shape, tile, chunk, median_ms) from measure_gdn_varlen outputs.

    Each file is a JSON document (a record, a list, or an object holding
    `records`/`events`) or JSONL. Only `status == "ok"` records with a
    `median_ms` are kept; the varlen set is fit-only and never split.
    """
    out = []
    for path in paths:
        text = pathlib.Path(path).read_text()
        try:
            doc = json.loads(text)
        except json.JSONDecodeError:
            doc = None
        if isinstance(doc, list):
            records = doc
        elif isinstance(doc, dict):
            records = doc.get("records") or doc.get("events") or [doc]
        else:
            records = [
                json.loads(line) for line in text.splitlines() if line.strip()
            ]
        for record in records:
            if record.get("status") != "ok":
                continue
            if record.get("median_ms") is None:
                continue
            shape = record.get("shape")
            config = record.get("config")
            if not isinstance(shape, dict) or not isinstance(config, dict):
                continue
            if "lengths" not in shape or "tile" not in config:
                continue
            out.append(
                (
                    _normalize_shape(shape),
                    int(config["tile"]),
                    int(config["chunk"]),
                    float(record["median_ms"]),
                )
            )
    return out


def in_domain(shape: dict) -> bool:
    return gdn.fits_domain(
        num_tokens=sum(shape["lengths"]),
        nseqs=shape["nseqs"],
        n_kq=shape["n_kq"],
        n_v=shape["n_v"],
        d_k=shape["d_k"],
        d_v=shape["d_v"],
        kernel_size=shape["kernel_size"],
        device_name=gdn.TPU_V6_BF16.device,
        dtype=gdn.TPU_V6_BF16.dtype,
    )


def lattice_for(shape: dict) -> list[tuple[int, int]]:
    return offline.candidates_for_lengths(
        lengths=shape["lengths"],
        nseqs=shape["nseqs"],
        n_kq=shape["n_kq"],
        n_v=shape["n_v"],
        d_k=shape["d_k"],
        d_v=shape["d_v"],
        kernel_size=shape["kernel_size"],
    )


def feature_row(model, shape: dict, tile: int, chunk: int) -> list[float]:
    terms = offline.feature_terms_for_lengths(
        lengths=shape["lengths"],
        nseqs=shape["nseqs"],
        n_kq=shape["n_kq"],
        n_v=shape["n_v"],
        d_k=shape["d_k"],
        d_v=shape["d_v"],
        kernel_size=shape["kernel_size"],
        tile=tile,
        chunk=chunk,
    )
    return [terms[key] for key in FEATURE_KEYS]


def solve_weights(A: np.ndarray, b: np.ndarray):
    """Nonnegative relative-error fit, with a tiny ridge for stability."""
    col = np.linalg.norm(A, axis=0)
    live = col > 0
    weights = np.zeros(A.shape[1])
    An = A[:, live] / col[live]
    rows = An / b[:, None]
    ridge = RIDGE * np.eye(An.shape[1])
    res = lsq_linear(
        np.vstack([rows, ridge]),
        np.concatenate([np.ones_like(b), np.zeros(An.shape[1])]),
        bounds=(0, np.inf),
        method="bvls",
    )
    weights[live] = res.x / col[live]
    design = An
    condition = float(np.linalg.cond(design)) if design.size else math.inf
    return weights, condition, live


def policy(model, shape: dict, measured: dict) -> dict:
    """The heuristic's pick and the measured regret on one cell."""
    lattice = set(lattice_for(shape))
    candidates = [
        (tile, chunk, ms)
        for (tile, chunk), ms in measured.items()
        if (tile, chunk) in lattice
    ]
    if not candidates:
        return {}
    best = min(ms for *_, ms in candidates)

    def exact_cost(c: tuple) -> float:
        terms = offline.feature_terms_for_lengths(
            lengths=shape["lengths"],
            nseqs=shape["nseqs"],
            n_kq=shape["n_kq"],
            n_v=shape["n_v"],
            d_k=shape["d_k"],
            d_v=shape["d_v"],
            kernel_size=shape["kernel_size"],
            tile=c[0],
            chunk=c[1],
        )
        return sum(getattr(model, key) * terms[key] for key in FEATURE_KEYS)

    pick = min(candidates, key=exact_cost)
    return {
        "pick": [pick[0], pick[1]],
        "pick_ms": pick[2],
        "best_ms": best,
        "regret": pick[2] / best - 1,
        "in_lattice": len(candidates),
    }


def _stack(rows) -> np.ndarray:
    return np.array(rows, dtype=float) if rows else np.zeros(
        (0, len(FEATURE_KEYS))
    )


def fit(measurements, args, varlen=()):
    cells: dict[tuple, dict] = {}
    for shape, tile, chunk, ms in measurements:
        key = _shape_key(shape)
        cells.setdefault(key, (shape, {}))[1][(tile, chunk)] = ms

    fit_rows, legacy_rows, legacy_targets = [], [], []
    for (shape, measured) in cells.values():
        if split_of(shape) != "fit" or not in_domain(shape):
            continue
        lattice = set(lattice_for(shape))
        for (tile, chunk), ms in measured.items():
            if (tile, chunk) not in lattice:
                continue
            legacy_rows.append(feature_row(gdn.TPU_V6_BF16, shape, tile, chunk))
            legacy_targets.append(ms)
            fit_rows.append((shape, tile, chunk))

    varlen_rows = [feature_row(gdn.TPU_V6_BF16, shape, tile, chunk)
                   for shape, tile, chunk, _ in varlen]
    varlen_targets = [ms for *_, ms in varlen]
    A_legacy = _stack(legacy_rows)
    b_legacy = np.array(legacy_targets)
    # The varlen set is fit-only: it never enters the hash split or the policy
    # summary, but every refit sees it, so the weights are shared.
    A = np.vstack([A_legacy, _stack(varlen_rows)])
    b = np.concatenate([b_legacy, np.array(varlen_targets)])
    weights, condition, live = solve_weights(A, b)
    text = ", ".join(
        f"{key}={w:.6g}" for key, w in zip(FEATURE_KEYS, weights)
    )
    cell_count = len({_shape_key(r[0]) for r in fit_rows})
    print(
        f"fit rows {len(fit_rows)} legacy + {len(varlen_rows)} varlen over "
        f"{cell_count} legacy cells"
    )
    print(f"weights: {text}")
    print(f"design condition number {condition:.1f}")
    print(f"live terms: {[k for k, ok in zip(FEATURE_KEYS, live) if ok]}")

    model = gdn.GdnBlockHeuristic(
        device=gdn.TPU_V6_BF16.device,
        dtype=gdn.TPU_V6_BF16.dtype,
        **{key: float(w) for key, w in zip(FEATURE_KEYS, weights)},
    )
    pred = A @ weights
    rel = pred / b - 1
    log_r2 = 1 - np.sum((np.log(pred) - np.log(b)) ** 2) / np.sum(
        (np.log(b) - np.log(b).mean()) ** 2
    )
    print(
        f"in-sample relative error: mean {np.mean(np.abs(rel))*100:.2f}% "
        f"median {np.median(np.abs(rel))*100:.2f}% "
        f"p90 {np.percentile(np.abs(rel), 90)*100:.2f}% "
        f"max {np.max(np.abs(rel))*100:.2f}%; log-R2 {log_r2:.4f}"
    )
    varying = [i for i in range(len(FEATURE_KEYS)) if np.ptp(A[:, i]) > 0]
    correlations = np.corrcoef(np.log(np.maximum(A[:, varying], 1e-30)).T)
    print("feature correlations (log terms):")
    print("            " + " ".join(f"{FEATURE_KEYS[i][:6]:>7}" for i in varying))
    for row_index, i in enumerate(varying):
        row = " ".join(
            f"{correlations[row_index, j]:+7.2f}" for j in range(len(varying))
        )
        print(f"  {FEATURE_KEYS[i]:>10} {row}")

    summaries = {}
    for split in ("fit", "validation", "held_out"):
        per_cell = []
        for shape, measured in cells.values():
            if split_of(shape) != split or not in_domain(shape):
                continue
            result = policy(model, shape, measured)
            if result:
                per_cell.append((result, shape))
        regrets = np.array([r["regret"] for r, _ in per_cell])
        summaries[split] = {
            "cells": len(regrets),
            "mean_regret": float(regrets.mean()),
            "max_regret": float(regrets.max()),
            "exact": int(np.sum(np.abs(regrets) < 1e-9)),
        }
        print(
            f"{split}: {len(regrets)} cells, mean regret "
            f"{regrets.mean()*100:.3f}%, max {regrets.max()*100:.3f}%, "
            f"exact {int(np.sum(np.abs(regrets) < 1e-9))}"
        )
        worst = sorted(
            ((r["regret"], shape, r) for r, shape in per_cell),
            key=lambda item: item[0],
            reverse=True,
        )[:5]
        for regret, shape, result in worst:
            if regret <= 1e-9:
                break
            print(
                f"    {regret*100:6.2f}% n{shape['nseqs']} s{shape['seq']} "
                f"kq{shape['n_kq']}/v{shape['n_v']} k{shape['kernel_size']} "
                f"pick={result['pick']} best={result['best_ms']*1000:.1f}us"
            )

    # Leave-one-cell-out refits for the argmin regret of a model that has not
    # seen the cell. The varlen rows stay in every refit.
    cell_keys = [_shape_key(shape) for shape, _, _ in fit_rows]
    loso_regret = []
    for key in sorted(set(cell_keys)):
        keep = np.array([shape_key != key for shape_key in cell_keys])
        if keep.sum() < 20:
            continue
        A_refit = np.vstack([A_legacy[keep], _stack(varlen_rows)])
        b_refit = np.concatenate(
            [b_legacy[keep], np.array(varlen_targets)]
        )
        w_loso, _, _ = solve_weights(A_refit, b_refit)
        shape, measured = cells[key]
        model_loso = gdn.GdnBlockHeuristic(
            device=gdn.TPU_V6_BF16.device,
            dtype=gdn.TPU_V6_BF16.dtype,
            **{k: float(v) for k, v in zip(FEATURE_KEYS, w_loso)},
        )
        result = policy(model_loso, shape, measured)
        loso_regret.append(result["regret"])
    loso = np.array(loso_regret)
    print(
        f"LOSO argmin regret: mean {loso.mean()*100:.3f}%, "
        f"p90 {np.percentile(loso, 90)*100:.3f}%, max {loso.max()*100:.2f}%"
    )

    payload = {
        "op": "gdn",
        "device": model.device,
        "dtype": model.dtype,
        "weights": {k: float(v) for k, v in zip(FEATURE_KEYS, weights)},
        "lattice": {
            "tiles": list(gdn.PREFILL_TILES),
            "default_tile": gdn.DEFAULT_TILE,
            "default_chunk": gdn.DEFAULT_CHUNK,
            "wide_chunk_nv_dv": gdn.WIDE_CHUNK_NV_DV,
            "tile_1024_min_seq": gdn.TILE_1024_MIN_SEQ,
            "tile_1024_min_tokens": gdn.TILE_1024_MIN_TOKENS,
            "v32_dim6144_tile512_tokens": gdn.V32_DIM6144_TILE512_TOKENS,
            "head_pairs": sorted([list(p) for p in gdn.HEAD_PAIRS]),
            "wide_dim": gdn.WIDE_DIM,
            "wide_tile_token_floor": gdn.WIDE_TILE_TOKEN_FLOOR,
            "wide_tile_max": gdn.WIDE_TILE_MAX,
        },
        "fit": {
            "rows": len(fit_rows),
            "varlen_rows": len(varlen_rows),
            "cells": len({_shape_key(s) for s, _, _ in fit_rows}),
            "condition": condition,
            "log_r2": float(log_r2),
            "mape": float(np.mean(np.abs(rel))),
            "max_relative_error": float(np.max(np.abs(rel))),
            "loso_argmin_regret_mean": float(loso.mean()),
            "loso_argmin_regret_max": float(loso.max()),
        },
        "policy": summaries,
    }
    if args.write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"wrote {args.out}")
    return payload


def main(argv=None):
    args = parse_args(argv)
    measurements = load_measurements(args.root)
    print(f"measurements {len(measurements)}")
    varlen = load_varlen(args.varlen)
    if varlen:
        print(f"varlen measurements {len(varlen)}")
    fit(measurements, args, varlen=varlen)


if __name__ == "__main__":
    main()
