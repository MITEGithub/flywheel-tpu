"""Score the frozen KDA block heuristic on a held-out tuner measurement.

The predictions JSON was written before the shapes were measured. This script
only joins it with the measured cell files and reports the measured argmin
regret; it never re-fits. It exits nonzero if the heuristic picked a config the
cell did not measure or if that config's status was not ok, since either means
the frozen pick cannot be scored.

Predictions may be a list of {"cell": ..., "pick": [tile, chunk]} records or a
mapping cell -> [tile, chunk] / {"pick": [...]}; a top-level "predictions" or
"rows" key is unwrapped.

Usage:
  uv run --with numpy --with jax python \
      benchmarks/linear_attention/evaluate_kda_heldout.py \
      --results benchmarks/linear_attention/results/kda_heuristic/heldout \
      --predictions benchmarks/linear_attention/results/kda_heuristic/heldout_predictions.json
"""

from __future__ import annotations

import argparse
import glob
import json
import pathlib
import re
import statistics
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from flywheel_tpu.linear_attention import kda_block_heuristic as kda  # noqa: E402

DEFAULT_TILE = 128
DEFAULT_CHUNK = 64


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=pathlib.Path,
        default=pathlib.Path(
            "benchmarks/linear_attention/results/kda_heuristic/heldout"
        ),
    )
    parser.add_argument(
        "--predictions",
        type=pathlib.Path,
        default=pathlib.Path(
            "benchmarks/linear_attention/results/kda_heuristic/"
            "heldout_predictions.json"
        ),
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path(
            "benchmarks/linear_attention/results/kda_heuristic/"
            "heldout_summary.json"
        ),
    )
    return parser.parse_args(argv)


def parse_cell(cell: str) -> dict:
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


def load_measured(results: pathlib.Path) -> dict[str, dict]:
    """cell -> {(tile, chunk): {"ms": median_ms, "status": status}}.

    Both candidate and non-ok records are kept: a picked config that failed is
    a scoring failure, not a silent omission.
    """
    cells: dict[str, dict] = {}
    for path in sorted(glob.glob(str(results / "*.jsonl"))):
        for line in open(path):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("kind") not in ("candidate", "finalist"):
                continue
            cell = cells.setdefault(rec["cell"], {})
            key = (rec["tile"], rec["chunk"])
            # The full protocol supersedes the screening value, but an ok
            # record never gets overwritten by an error or vice versa.
            if rec["kind"] == "finalist" or key not in cell:
                cell[key] = {
                    "ms": rec.get("median_ms"),
                    "status": rec.get("status"),
                }
    return cells


def load_predictions(
    path: pathlib.Path,
) -> tuple[dict[str, tuple[int, int]], list[str]]:
    """(scored picks, cells the freeze recorded as infeasible).

    A null pick means no tile and chunk compiled for that shape, so there is
    nothing to measure or score; those cells are reported, not failed.
    """
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        for wrapper in ("predictions", "rows"):
            if wrapper in data and isinstance(data[wrapper], (list, dict)):
                data = data[wrapper]
                break
    out: dict[str, tuple[int, int]] = {}
    infeasible: list[str] = []
    if isinstance(data, dict):
        for cell, value in data.items():
            pick = value.get("pick") if isinstance(value, dict) else value
            if pick is None:
                infeasible.append(cell)
            else:
                out[cell] = (int(pick[0]), int(pick[1]))
    elif isinstance(data, list):
        for item in data:
            pick = item.get("pick")
            if pick is None:
                infeasible.append(item["cell"])
            else:
                out[item["cell"]] = (int(pick[0]), int(pick[1]))
    else:
        raise SystemExit(f"unsupported predictions format in {path}")
    return out, sorted(infeasible)


def default_config(cell: str) -> tuple[int, int]:
    """The kernel default (128, 64) after the wrapper's tile cap."""
    shape = parse_cell(cell)
    num_tokens = shape["nseqs"] * shape["seq"]
    return min(DEFAULT_TILE, kda.round_up(num_tokens, DEFAULT_CHUNK)), DEFAULT_CHUNK


def main(argv=None):
    args = parse_args(argv)
    measured = load_measured(args.results)
    predictions, infeasible = load_predictions(args.predictions)

    failures = []
    rows = []
    for cell, pick in sorted(predictions.items()):
        configs = measured.get(cell)
        if not configs:
            failures.append(f"{cell}: no measured configs")
            continue
        if pick not in configs:
            failures.append(f"{cell}: pick {list(pick)} was not measured")
            continue
        if configs[pick]["status"] != "ok":
            failures.append(
                f"{cell}: pick {list(pick)} status {configs[pick]['status']}"
            )
            continue
        ok = {
            config: item["ms"]
            for config, item in configs.items()
            if item["status"] == "ok" and item["ms"] is not None
        }
        best = min(ok, key=ok.get)
        default = default_config(cell)
        default_ms = ok.get(default)
        took = ok[pick]
        rows.append(
            {
                "cell": cell,
                "pick": list(pick),
                "pick_ms": took,
                "best": list(best),
                "best_ms": ok[best],
                "regret": took / ok[best] - 1,
                "default": list(default),
                "default_ms": default_ms,
                "speedup_vs_default": (
                    None if default_ms is None else default_ms / took
                ),
                "tested": len(ok),
            }
        )

    if failures:
        for failure in failures:
            print(f"FAIL {failure}")
        raise SystemExit(f"{len(failures)} scoring failure(s)")
    if not rows:
        raise SystemExit("no predictions to score")

    regrets = [row["regret"] for row in rows]
    speedups = [
        row["speedup_vs_default"] for row in rows
        if row["speedup_vs_default"] is not None
    ]
    summary = {
        "cells": len(rows),
        "mean_regret": statistics.fmean(regrets),
        "max_regret": max(regrets),
        "exact": sum(1 for value in regrets if value < 1e-9),
        "mean_speedup_vs_default": (
            statistics.fmean(speedups) if speedups else None
        ),
        "max_speedup_vs_default": max(speedups) if speedups else None,
        "infeasible_cells": infeasible,
        "rows": sorted(rows, key=lambda row: row["regret"], reverse=True),
    }
    worst = summary["rows"][:5]
    for row in summary["rows"]:
        speedup = row["speedup_vs_default"]
        speedup_text = "n/a" if speedup is None else f"{speedup:.2f}x"
        print(
            f"{row['regret']*100:6.2f}% {row['cell']} pick={row['pick']} "
            f"{row['pick_ms']*1000:8.1f}us best={row['best']} "
            f"{row['best_ms']*1000:8.1f}us default {speedup_text}"
        )
    print("worst five:")
    for row in worst:
        print(
            f"    {row['regret']*100:6.2f}% {row['cell']} pick={row['pick']}"
        )
    if infeasible:
        print(
            f"infeasible (no tile compiles, unscored): {len(infeasible)} cells"
        )
        for cell in infeasible:
            print(f"    {cell}")
    print(
        f"held-out: {summary['cells']} cells, mean regret "
        f"{summary['mean_regret']*100:.3f}%, max {summary['max_regret']*100:.3f}%, "
        f"exact {summary['exact']}, mean speedup vs default "
        f"{summary['mean_speedup_vs_default']}"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
