"""Fit the fused-KDA prefill block heuristic on a tuner sweep.

Unlike the GDN distiller, this one fits a derived cost model rather than a
measured rule table: the legal lattice comes from the kernel's launch checks
and its measured VMEM ceiling
(flywheel_tpu/linear_attention/kda_block_heuristic.py), and this script only
fixes the seven weights and the pipeline-cliff factor.

It reads a tune_linear_blocks.py output directory (one <cell>.jsonl per cell,
records kind=candidate|finalist|summary), keeps the measured configs that are
on the heuristic's lattice for their shape, and fits the linear terms by
nonnegative relative-error least squares.

Two structural choices, both forced by the measurements:

  * The fit is on the *absolute* time of the fast-regime rows (those whose
    per-tile explicit VMEM ring is at or under `TILE_STREAM_LIMIT`). Above that
    threshold the compiler serialises the DMA pipeline against the chunk math
    and every row measures 19-21% slower. That is a multiplicative effect, not
    an additive term: a linear "pressure" feature is collinear enough with the
    tile terms that the nonnegative fit drives it to zero. So the fast rows
    set the weights and the cliff rows only set one ratio.
  * Cells are ranked by their own measured lattice, not by the whole sweep, so
    the reported regret is the regret the shipped policy would have had on
    those cells.

It prints the design diagnostics, the per-cell argmin regret of the fitted
policy, the leave-one-cell-out argmin regret, and the cliff factor. --write
stores the weights and lattice constants in results/kda_heuristic/model.json.

Any measured config that is not on the lattice is printed as a warning: that
is evidence the lattice itself is wrong, not something the weights can fix.

Usage, on the host:
  uv run --with numpy --with scipy --with jax python \
      benchmarks/linear_attention/distill_kda_block_heuristic.py fit [--write]
  uv run --with numpy --with scipy --with jax python \
      benchmarks/linear_attention/distill_kda_block_heuristic.py report
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import pathlib
import re
import sys

import numpy as np
from scipy.optimize import nnls

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from flywheel_tpu.linear_attention import kda_block_heuristic as kda  # noqa: E402
from flywheel_tpu.linear_attention import (  # noqa: E402
    kda_varlen_offline as offline,
)

ROOT = REPO / "results/kda_heuristic/calibration"
# Note (david): the follow-up probes that filled lattice gaps found after the
# main sweep: the tile-64 scan, chunk 32 across the wider tiles, and chunk 16.
EXTRA_ROOTS = (
    REPO / "results/kda_heuristic/tile64",
    REPO / "results/kda_heuristic/chunk32",
    REPO / "results/kda_heuristic/chunk16",
)
MODEL_PATH = REPO / "results/kda_heuristic/model.json"
# The order of KdaBlockHeuristic's cost terms; model.json and the fit share it.
FEATURE_KEYS = (
    "const", "program", "tiles", "dma", "state", "conv", "math", "pad"
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "report"), default="fit",
                        nargs="?")
    parser.add_argument(
        "--root", type=pathlib.Path, action="append",
        help="measurement directory; repeatable, defaults to the sweep plus "
             "the follow-up probes",
    )
    parser.add_argument("--out", type=pathlib.Path, default=MODEL_PATH)
    parser.add_argument("--write", action="store_true")
    parser.add_argument(
        "--varlen", type=pathlib.Path, action="append", default=[],
        help="measure_kda_varlen output (JSON or JSONL); repeatable",
    )
    return parser.parse_args(argv)


def _normalize_shape(shape: dict) -> dict:
    """A ragged measure_kda_varlen shape with an integer `lengths` list."""
    shape = dict(shape)
    lengths = [int(length) for length in shape["lengths"]]
    shape["lengths"] = lengths
    shape.setdefault("nseqs", len(lengths))
    return shape


def _num_tokens(shape: dict) -> int:
    if "lengths" in shape:
        return sum(shape["lengths"])
    return shape["nseqs"] * shape["seq"]


def _lengths(shape: dict):
    """The ragged lengths, or None for a legacy equal-length sweep shape."""
    return shape.get("lengths")


def _mean_seq(shape: dict) -> float:
    return _num_tokens(shape) / shape["nseqs"]


def load_varlen(paths) -> list[tuple[str, dict, int, int, float]]:
    """(cell, shape, tile, chunk, median_ms) from measure_kda_varlen outputs.

    Each file is a JSON document (a record, a list, or an object holding
    `records`/`events`/`plans`) or JSONL. Only `status == "ok"` records with a
    `median_ms` are kept; the varlen set is fit-only and never hash-split.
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
            cell = re.sub(r"-t\d+c\d+$", "", str(record.get("cell", "")))
            out.append(
                (
                    cell,
                    _normalize_shape(shape),
                    int(config["tile"]),
                    int(config["chunk"]),
                    float(record["median_ms"]),
                )
            )
    return out


def parse_cell(cell: str) -> dict:
    """Shape dict of a `kda-kq<N>v<M>-d<K>x<V>-k<KS>-n<NSEQ>-s<SEQ>-bf16` key."""
    parts = cell.split("-")
    match = re.match(r"kq(\d+)v(\d+)", parts[1])
    d_k, d_v = parts[2][1:].split("x")
    return {
        "n_kq": int(match.group(1)),
        "n_v": int(match.group(2)),
        "d_k": int(d_k),
        "d_v": int(d_v),
        "kernel_size": int(parts[3][1:]),
        "nseqs": int(parts[4][1:]),
        "seq": int(parts[5][1:]),
    }


def load_measurements(root):
    """(cell, shape, tile, chunk, median_ms) for every measured config.

    Screening and finalist protocols may both report a config; the finalist
    value is the fuller protocol and wins. summary.jsonl and the tuner's input
    cell lists have no candidate records, so their kind filters them out.
    `root` is one directory or a list of them; the first directory listed wins
    when the same cell and config appear twice.
    """
    roots = [root] if isinstance(root, (str, pathlib.Path)) else list(root)
    cells: dict[str, dict] = {}
    for path in [
        p for r in roots for p in sorted(glob.glob(str(r / "*.jsonl")))
    ]:
        for line in open(path):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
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
            out.append((cell, shape, tile, chunk, ms))
    return out


def collect_cells(measurements):
    """{cell: (shape, {(tile, chunk): median_ms})}."""
    cells: dict[str, tuple[dict, dict]] = {}
    for cell, shape, tile, chunk, ms in measurements:
        cells.setdefault(cell, (shape, {}))[1][(tile, chunk)] = ms
    return cells


def in_domain(shape: dict) -> bool:
    return kda.fits_domain(
        num_tokens=_num_tokens(shape),
        nseqs=shape["nseqs"],
        n_kq=shape["n_kq"],
        n_v=shape["n_v"],
        d_k=shape["d_k"],
        d_v=shape["d_v"],
        kernel_size=shape["kernel_size"],
        device_name=kda.TPU_V6_BF16.device,
        dtype=kda.TPU_V6_BF16.dtype,
    )


def exact_lengths(shape: dict) -> list[int]:
    """The realized lengths: the ragged split, or `nseqs` copies of `seq`."""
    lengths = _lengths(shape)
    if lengths is not None:
        return lengths
    return [shape["seq"]] * shape["nseqs"]


def lattice_for(shape: dict) -> list[tuple[int, int]]:
    """The deployed static lattice for this shape.

    Production cannot see the split, so the tile is capped by the prior's q99
    scaled to the batch mean. Must match make_kda_varlen_plans.py exactly.
    """
    return kda.candidates(
        num_tokens=_num_tokens(shape),
        nseqs=shape["nseqs"],
        n_kq=shape["n_kq"],
        n_v=shape["n_v"],
        d_k=shape["d_k"],
        d_v=shape["d_v"],
        kernel_size=shape["kernel_size"],
    )


def exact_terms(shape: dict, tile: int, chunk: int) -> dict[str, float]:
    """Exact per-length cost terms (offline-only)."""
    return offline.feature_terms_for_lengths(
        lengths=exact_lengths(shape),
        nseqs=shape["nseqs"],
        n_kq=shape["n_kq"],
        n_v=shape["n_v"],
        d_k=shape["d_k"],
        d_v=shape["d_v"],
        kernel_size=shape["kernel_size"],
        tile=tile,
        chunk=chunk,
    )


def feature_row(shape: dict, tile: int, chunk: int) -> list[float]:
    terms = exact_terms(shape, tile, chunk)
    return [terms[key] for key in FEATURE_KEYS]


def exact_cost(model, shape: dict, tile: int, chunk: int) -> float:
    """The fitted model's predicted time for a known split (offline-only)."""
    terms = exact_terms(shape, tile, chunk)
    total = sum(getattr(model, key) * terms[key] for key in FEATURE_KEYS)
    # The deployed cost() applies the serialized-pipeline cliff.
    if not in_fast_regime(shape, tile):
        total *= kda.SERIALIZED_FACTOR
    return total


def explicit_of(shape: dict, tile: int) -> int:
    return kda.explicit_bytes(
        n_kq=shape["n_kq"],
        n_v=shape["n_v"],
        d_k=shape["d_k"],
        d_v=shape["d_v"],
        kernel_size=shape["kernel_size"],
        tile=tile,
    )


def in_fast_regime(shape: dict, tile: int) -> bool:
    return explicit_of(shape, tile) <= kda.TILE_STREAM_LIMIT


def solve_weights(A: np.ndarray, b: np.ndarray):
    """Nonnegative relative-error fit over the absolute times.

    Columns are scaled to unit norm before the relative rows are formed, so
    the answer does not depend on the arbitrary byte / MAC units of the terms;
    the nonnegativity is what keeps a term from flipping sign to chase noise.
    """
    col = np.linalg.norm(A, axis=0)
    live = col > 0
    weights = np.zeros(A.shape[1])
    An = A[:, live] / col[live]
    rows = An / b[:, None]
    solution, _ = nnls(rows, np.ones_like(b))
    weights[live] = solution / col[live]
    condition = float(np.linalg.cond(An)) if An.size else math.inf
    return weights, condition, live


def build_model(weights) -> kda.KdaBlockHeuristic:
    return kda.KdaBlockHeuristic(
        device=kda.TPU_V6_BF16.device,
        dtype=kda.TPU_V6_BF16.dtype,
        **{key: float(w) for key, w in zip(FEATURE_KEYS, weights)},
    )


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
    pick = min(candidates, key=lambda c: exact_cost(model, shape, c[0], c[1]))
    return {
        "pick": [pick[0], pick[1]],
        "pick_ms": pick[2],
        "best_ms": best,
        "regret": pick[2] / best - 1,
        "in_lattice": len(candidates),
    }


def warn_off_lattice(cells) -> int:
    """Print measured configs the lattice does not contain; return the count."""
    count = 0
    for _, (shape, measured) in sorted(cells.items()):
        lattice = set(lattice_for(shape))
        for (tile, chunk), ms in sorted(measured.items()):
            if (tile, chunk) in lattice:
                continue
            count += 1
            print(
                f"WARNING off-lattice: n{shape['nseqs']} "
                f"s{_mean_seq(shape):.0f} "
                f"kq{shape['n_kq']}/v{shape['n_v']} k{shape['kernel_size']} "
                f"measured ({tile}, {chunk}) {ms*1e3:.1f}us"
            )
    return count


def print_cell_summary(model, cells, split_name="all") -> dict:
    per_cell = []
    for (shape, measured) in cells.values():
        if not in_domain(shape):
            continue
        result = policy(model, shape, measured)
        if result:
            per_cell.append((result, shape))
    regrets = np.array([r["regret"] for r, _ in per_cell])
    if not len(regrets):
        print(f"{split_name}: no in-domain cells with a measured lattice")
        return {}
    summary = {
        "cells": len(regrets),
        "mean_regret": float(regrets.mean()),
        "max_regret": float(regrets.max()),
        "exact": int(np.sum(np.abs(regrets) < 1e-9)),
    }
    print(
        f"{split_name}: {len(regrets)} cells, mean regret "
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
            f"    {regret*100:6.2f}% n{shape['nseqs']} "
            f"s{_mean_seq(shape):.0f} "
            f"kq{shape['n_kq']}/v{shape['n_v']} k{shape['kernel_size']} "
            f"pick={result['pick']} best={result['best_ms']*1000:.1f}us"
        )
    return summary


def fit(measurements, args, varlen=()):
    # The varlen rows are fit-only: they never enter the legacy cell report
    # separately, but every weight (and every LOCO refit) sees them.
    n_legacy = len(measurements)
    measurements = list(measurements) + list(varlen)
    cells = collect_cells(measurements)
    off_lattice = warn_off_lattice(cells)

    fast_rows, fast_targets, cliff_rows, cliff_targets = [], [], [], []
    fast_cells, cliff_cells = set(), set()
    for cell, (shape, measured) in cells.items():
        if not in_domain(shape):
            continue
        lattice = set(lattice_for(shape))
        for (tile, chunk), ms in measured.items():
            if (tile, chunk) not in lattice:
                continue
            row = feature_row(shape, tile, chunk)
            if in_fast_regime(shape, tile):
                fast_rows.append(row)
                fast_targets.append(ms)
                fast_cells.add(cell)
            else:
                cliff_rows.append(row)
                cliff_targets.append(ms)
                cliff_cells.add(cell)
    if not fast_rows:
        raise SystemExit(f"no fast-regime measurements under {args.root}")
    A = np.array(fast_rows)
    b = np.array(fast_targets)
    weights, condition, live = solve_weights(A, b)
    text = ", ".join(
        f"{key}={w:.6g}" for key, w in zip(FEATURE_KEYS, weights)
    )
    print(f"measurements {len(measurements)}, off-lattice {off_lattice}")
    print(
        f"fit rows {len(fast_rows)} over {len(fast_cells)} fast cells; "
        f"cliff rows {len(cliff_rows)} over {len(cliff_cells)} cells"
    )
    print(f"weights: {text}")
    print(f"design condition number {condition:.1f}")
    print(f"live terms: {[k for k, ok in zip(FEATURE_KEYS, live) if ok]}")

    pred = A @ weights
    rel = pred / b - 1
    log_r2 = 1 - np.sum((np.log(pred) - np.log(b)) ** 2) / np.sum(
        (np.log(b) - np.log(b).mean()) ** 2
    )
    print(
        f"fast-row relative error: mean {np.mean(np.abs(rel))*100:.2f}% "
        f"median {np.median(np.abs(rel))*100:.2f}% "
        f"p90 {np.percentile(np.abs(rel), 90)*100:.2f}% "
        f"max {np.max(np.abs(rel))*100:.2f}%; log-R2 {log_r2:.4f}"
    )

    cliff_factor = kda.SERIALIZED_FACTOR
    if cliff_rows:
        ratio = np.array(cliff_targets) / (np.array(cliff_rows) @ weights)
        cliff_factor = float(np.mean(ratio))
        print(
            f"cliff factor: mean {cliff_factor:.4f} "
            f"median {np.median(ratio):.4f} "
            f"range [{ratio.min():.4f}, {ratio.max():.4f}]"
        )
    else:
        print(f"cliff factor: no cliff rows; keeping {cliff_factor}")

    model = build_model(weights)
    summaries = {"all": print_cell_summary(model, cells)}

    # Leave-one-cell-out refits: the argmin regret of a model that has not seen
    # the cell at all. The cliff factor is structural, so it is held fixed.
    row_cell = []
    for cell, (shape, measured) in cells.items():
        if not in_domain(shape):
            continue
        lattice = set(lattice_for(shape))
        for (tile, chunk) in measured:
            if (tile, chunk) in lattice and in_fast_regime(shape, tile):
                row_cell.append(cell)
    row_cell = np.array(row_cell)
    loso_regret = []
    for cell in sorted(set(row_cell)):
        keep = row_cell != cell
        if keep.sum() < len(FEATURE_KEYS) + 1:
            continue
        w_loso, _, _ = solve_weights(A[keep], b[keep])
        shape, measured = cells[cell]
        result = policy(build_model(w_loso), shape, measured)
        if result:
            loso_regret.append(result["regret"])
    loso = np.array(loso_regret)
    if len(loso):
        print(
            f"LOSO argmin regret: mean {loso.mean()*100:.3f}%, "
            f"p90 {np.percentile(loso, 90)*100:.3f}%, "
            f"max {loso.max()*100:.2f}%"
        )
    else:
        print("LOSO argmin regret: not enough cells")

    payload = {
        "op": "kda",
        "device": model.device,
        "dtype": model.dtype,
        "weights": {k: float(v) for k, v in zip(FEATURE_KEYS, weights)},
        "lattice": {
            "tiles": list(kda.PREFILL_TILES),
            "chunks": list(kda.PREFILL_CHUNKS),
            "default_tile": kda.DEFAULT_TILE,
            "default_chunk": kda.DEFAULT_CHUNK,
            "head_pairs": sorted([list(p) for p in kda.HEAD_PAIRS]),
            "halo_rows": kda.HALO_ROWS,
            "tile_stream_limit": kda.TILE_STREAM_LIMIT,
            "serialized_factor": cliff_factor,
        },
        "fit": {
            "rows": len(fast_rows),
            "varlen_rows": len(varlen),
            "cells": len(fast_cells),
            "cliff_rows": len(cliff_rows),
            "off_lattice": off_lattice,
            "condition": condition,
            "log_r2": float(log_r2),
            "mape": float(np.mean(np.abs(rel))),
            "max_relative_error": float(np.max(np.abs(rel))),
            "cliff_factor": cliff_factor,
            "loso_argmin_regret_mean": float(loso.mean()) if len(loso) else None,
            "loso_argmin_regret_max": float(loso.max()) if len(loso) else None,
        },
        "policy": summaries,
    }
    if args.write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"wrote {args.out}")
    return payload


def report(args):
    """Re-score the frozen model.json against a measurement directory."""
    if not args.out.exists():
        raise SystemExit(f"no model at {args.out}; run fit --write first")
    payload = json.loads(args.out.read_text())
    missing = [k for k in FEATURE_KEYS if k not in payload.get("weights", {})]
    if missing:
        raise SystemExit(f"{args.out} is missing weights {missing}")
    weights = [payload["weights"][key] for key in FEATURE_KEYS]
    model = build_model(weights)
    text = ", ".join(
        f"{key}={w:.6g}" for key, w in zip(FEATURE_KEYS, weights)
    )
    print(f"model {args.out}")
    print(f"weights: {text}")
    fit = payload.get("fit", {})
    print(
        f"stored fit: rows {fit.get('rows')} cells {fit.get('cells')} "
        f"condition {fit.get('condition')} log-R2 {fit.get('log_r2')} "
        f"MAPE {fit.get('mape')} max {fit.get('max_relative_error')} "
        f"cliff {fit.get('cliff_factor')}"
    )
    args.root = args.root or [ROOT, *EXTRA_ROOTS]
    measurements = load_measurements(args.root)
    cells = collect_cells(measurements)
    print(f"measurements {len(measurements)}")
    warn_off_lattice(cells)
    print_cell_summary(model, cells)


def main(argv=None):
    args = parse_args(argv)
    if args.command == "report":
        report(args)
        return 0
    args.root = args.root or [ROOT, *EXTRA_ROOTS]
    measurements = load_measurements(args.root)
    print(f"measurements {len(measurements)}")
    varlen = load_varlen(args.varlen)
    if varlen:
        print(f"varlen measurements {len(varlen)}")
    fit(measurements, args, varlen=varlen)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
