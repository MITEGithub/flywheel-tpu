"""Score the frozen GDN tile heuristic on the held-out TPU measurement.

The predictions were written by heldout_predictions.json before the shapes
were measured, so this script only joins them with the measured lattice and
reports the measured argmin regret. It does not re-fit anything.

Usage:
  python3 benchmarks/linear_attention/evaluate_gdn_heldout.py \
      --results benchmarks/linear_attention/results/gdn_heuristic/heldout \
      --predictions benchmarks/linear_attention/results/gdn_heuristic/heldout_predictions.json \
      --out benchmarks/linear_attention/results/gdn_heuristic/heldout_summary.json
"""

import argparse
import glob
import json
import pathlib
import statistics


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=pathlib.Path,
        default=pathlib.Path(
            "benchmarks/linear_attention/results/gdn_heuristic/heldout"
        ),
    )
    parser.add_argument(
        "--predictions",
        type=pathlib.Path,
        default=pathlib.Path(
            "benchmarks/linear_attention/results/gdn_heuristic/"
            "heldout_predictions.json"
        ),
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path(
            "benchmarks/linear_attention/results/gdn_heuristic/"
            "heldout_summary.json"
        ),
    )
    return parser.parse_args(argv)


def load_measured(results: pathlib.Path) -> dict[str, dict]:
    cells: dict[str, dict] = {}
    for path in glob.glob(str(results / "*.jsonl")):
        if pathlib.Path(path).name == "summary.jsonl":
            continue
        for line in open(path):
            rec = json.loads(line)
            if rec.get("kind") not in ("candidate", "finalist"):
                continue
            if rec.get("status") != "ok":
                continue
            cell = cells.setdefault(rec["cell"], {})
            key = (rec["tile"], rec["chunk"])
            # The full protocol supersedes the screening value.
            if rec["kind"] == "finalist" or key not in cell:
                cell[key] = rec["median_ms"]
    return cells


def main(argv=None):
    args = parse_args(argv)
    measured = load_measured(args.results)
    predictions = {
        item["cell"]: item for item in json.loads(args.predictions.read_text())
    }
    rows = []
    for cell, predicted in predictions.items():
        configs = measured.get(cell)
        if not configs:
            raise SystemExit(f"no measured configs for {cell}")
        best = min(configs, key=configs.get)
        pick = tuple(predicted["pick"])
        if pick not in configs:
            raise SystemExit(f"pick {pick} for {cell} was not measured")
        took = configs[pick]
        rows.append(
            {
                "cell": cell,
                "pick": list(pick),
                "pick_ms": took,
                "best": list(best),
                "best_ms": configs[best],
                "regret": took / configs[best] - 1,
                "tested": len(configs),
            }
        )
    regrets = [row["regret"] for row in rows]
    summary = {
        "cells": len(rows),
        "mean_regret": statistics.fmean(regrets),
        "max_regret": max(regrets),
        "exact": sum(1 for value in regrets if value < 1e-9),
        "rows": sorted(rows, key=lambda row: row["regret"], reverse=True),
    }
    for row in summary["rows"]:
        print(
            f"{row['regret']*100:6.2f}% {row['cell']} pick={row['pick']} "
            f"{row['pick_ms']*1000:8.1f}us best={row['best']} "
            f"{row['best_ms']*1000:8.1f}us"
        )
    print(
        f"held-out: {summary['cells']} cells, mean regret "
        f"{summary['mean_regret']*100:.3f}%, max {summary['max_regret']*100:.3f}%, "
        f"exact {summary['exact']}"
    )
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
