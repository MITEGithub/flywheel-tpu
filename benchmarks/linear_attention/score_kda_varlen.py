"""Score frozen KDA picks against the measured ragged-batch lattice.

Regret is the picked config's measured median time over the fastest measured
legal config for that cell, minus one. A pick with no measurement is reported
as a failure and is never given a percentage.

Usage:
    uv run python benchmarks/linear_attention/score_kda_varlen.py \
        --results /tmp/kda_varlen_heldout_out \
        --predictions results/kda_heuristic/varlen_heldout_predictions.json \
        --out results/kda_heuristic/varlen_heldout_summary.json
"""

from __future__ import annotations

import argparse
import glob
import json
import pathlib
import re
import statistics

# measure_kda_varlen names each output `<cell>-t<tile>c<chunk>`; the pick is
# joined to the base cell, so strip that suffix when grouping.
SUFFIX = re.compile(r"-t\d+c\d+$")


def load_measured(results: pathlib.Path) -> dict[str, dict]:
    cells: dict[str, dict] = {}
    for path in glob.glob(str(results / "*.jsonl")):
        for line in open(path):
            record = json.loads(line)
            if record.get("status") != "ok":
                continue
            if record.get("median_ms") is None:
                continue
            config = record.get("config") or {}
            if "tile" not in config:
                continue
            key = (int(config["tile"]), int(config["chunk"]))
            cells.setdefault(SUFFIX.sub("", record["cell"]), {})[key] = float(
                record["median_ms"]
            )
    return cells


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=pathlib.Path, required=True)
    parser.add_argument("--predictions", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()

    measured = load_measured(args.results)
    frozen = json.loads(args.predictions.read_text())
    predictions = {item["cell"]: item for item in frozen["predictions"]}

    rows = []
    failures = []
    for cell, predicted in predictions.items():
        lattice = measured.get(cell)
        if not lattice:
            failures.append({"cell": cell, "reason": "no measurements"})
            continue
        pick = tuple(int(value) for value in predicted["pick"])
        if pick not in lattice:
            failures.append(
                {"cell": cell, "reason": f"pick {pick} was not measured"}
            )
            continue
        oracle_config = min(lattice, key=lattice.get)
        oracle_ms = lattice[oracle_config]
        pick_ms = lattice[pick]
        rows.append(
            {
                "cell": cell,
                "pick": list(pick),
                "pick_ms": pick_ms,
                "oracle": list(oracle_config),
                "oracle_ms": oracle_ms,
                "regret": pick_ms / oracle_ms - 1.0,
                "lattice": sorted([list(key) for key in lattice]),
            }
        )

    regrets = [row["regret"] for row in rows]
    payload = {
        "cells": len(rows),
        "exact": sum(1 for value in regrets if value <= 1e-12),
        "mean_regret": statistics.fmean(regrets) if regrets else None,
        "max_regret": max(regrets) if regrets else None,
        "failures": failures,
        "rows": sorted(rows, key=lambda row: -row["regret"]),
    }
    args.out.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"cells {payload['cells']}  exact {payload['exact']}")
    if regrets:
        print(
            f"mean regret {100 * payload['mean_regret']:.3f}%  "
            f"max regret {100 * payload['max_regret']:.3f}%"
        )
    if failures:
        print(f"failures: {len(failures)}")
        for failure in failures:
            print(f"  {failure['cell']}: {failure['reason']}")
    for row in payload["rows"][:10]:
        print(
            f"  {100 * row['regret']:7.3f}%  {row['cell']}  "
            f"pick {row['pick']}  oracle {row['oracle']}"
        )


if __name__ == "__main__":
    main()
