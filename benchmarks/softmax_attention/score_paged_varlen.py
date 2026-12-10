"""Score frozen paged-varlen picks against the measured held-out lattice.

Regret is the picked build's measured median over the fastest measured legal
build of that cell, minus one.  A pick with no measurement is a failure and is
never given a percentage.
"""

from __future__ import annotations

import argparse
import glob
import json
import pathlib
import statistics

KEYS = ("block_q", "block_kv", "block_q_compute", "block_kv_compute")


def load_measured(results: pathlib.Path) -> dict[str, dict[tuple, float]]:
    measured: dict[str, dict[tuple, float]] = {}
    for path in sorted(glob.glob(str(results / "*.jsonl"))):
        for line in open(path):
            record = json.loads(line)
            if record.get("status") != "ok" or record.get("median_ms") is None:
                continue
            config = record["config"]
            key = tuple(int(config[name]) for name in KEYS)
            spec = record["cell"]
            name = spec["name"] if isinstance(spec, dict) else spec
            measured.setdefault(name, {})[key] = float(
                record["median_ms"]
            )
    return measured


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=pathlib.Path, required=True)
    parser.add_argument("--predictions", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()

    measured = load_measured(args.results)
    frozen = json.loads(args.predictions.read_text())
    rows, failures = [], []
    for item in frozen["predictions"]:
        cell = item["cell"]
        lattice = measured.get(cell)
        if not lattice:
            failures.append({"cell": cell, "reason": "no measurements"})
            continue
        pick = tuple(int(value) for value in item["pick"])
        if pick not in lattice:
            failures.append({"cell": cell, "reason": f"pick {pick} not measured"})
            continue
        oracle = min(lattice, key=lattice.get)
        rows.append(
            {
                "cell": cell,
                "pick": list(pick),
                "pick_ms": lattice[pick],
                "oracle": list(oracle),
                "oracle_ms": lattice[oracle],
                "regret": lattice[pick] / lattice[oracle] - 1.0,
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
        "frozen_payload_sha256": frozen.get("payload_sha256"),
        "rows": sorted(rows, key=lambda row: -row["regret"]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"cells {payload['cells']} exact {payload['exact']}")
    if regrets:
        print(
            f"mean regret {100 * payload['mean_regret']:.3f}%  "
            f"max regret {100 * payload['max_regret']:.3f}%"
        )
    for failure in failures:
        print(f"  FAILURE {failure['cell']}: {failure['reason']}")
    for row in payload["rows"][:8]:
        print(
            f"  {100 * row['regret']:7.3f}%  {row['cell']}  "
            f"pick {row['pick']}  oracle {row['oracle']}"
        )


if __name__ == "__main__":
    main()
