"""Score the fitted KDA model on a ragged-batch lattice that was measured.

Unlike freeze + score (which pins one pick per cell before a held-out run),
this evaluates fit cells, where every legal config was measured. It reports
regret under the three feature paths the model supports:

  expected  the deployment rule: average the terms over the length prior
  exact     price the realized lengths (the fit's own view)
  legacy    collapse the batch to its mean sequence length

Usage:
    uv run python benchmarks/linear_attention/evaluate_kda_varlen.py \
        --cells /tmp/kda_varlen_fit_cells.jsonl \
        --measurements /tmp/kda_varlen_fit_measurements.jsonl \
        --model results/kda_heuristic/model.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import re
import statistics

from flywheel_tpu.linear_attention import kda_block_heuristic as kda
from flywheel_tpu.linear_attention import kda_varlen_offline as offline

SUFFIX = re.compile(r"-t(\d+)c(\d+)$")


def load_measured(paths) -> dict[str, dict[tuple[int, int], float]]:
    measured: dict[str, dict[tuple[int, int], float]] = {}
    for path in paths:
        for line in pathlib.Path(path).read_text().splitlines():
            record = json.loads(line)
            if record.get("status") != "ok" or record.get("median_ms") is None:
                continue
            config = record["config"]
            key = (int(config["tile"]), int(config["chunk"]))
            name = SUFFIX.sub("", record["cell"])
            measured.setdefault(name, {})[key] = float(record["median_ms"])
    return measured


def priced_model(weights) -> kda.KdaBlockHeuristic:
    keys = {field.name for field in dataclasses.fields(kda.KdaBlockHeuristic)}
    return dataclasses.replace(
        kda.TPU_V6_BF16,
        **{key: float(value) for key, value in weights.items() if key in keys},
    )


def pick(model, shape, configs, mode):
    kwargs = dict(
        num_tokens=sum(shape["lengths"]),
        nseqs=shape["nseqs"],
        n_kq=shape["n_kq"],
        n_v=shape["n_v"],
        d_k=shape["d_k"],
        d_v=shape["d_v"],
        kernel_size=shape["kernel_size"],
    )
    keys = (
        "const", "program", "tiles", "dma", "state", "conv", "math", "pad"
    )
    scored = []
    for config in configs:
        tile, chunk = int(config["tile"]), int(config["chunk"])
        if mode == "exact":
            # Offline exact pricing takes the realized lengths and derives the
            # token count from them, so `num_tokens` is not an argument.
            exact_kwargs = {
                key: value
                for key, value in kwargs.items()
                if key != "num_tokens"
            }
            terms = offline.feature_terms_for_lengths(
                lengths=shape["lengths"], tile=tile, chunk=chunk,
                **exact_kwargs,
            )
        elif mode == "expected":
            # Static path: the shared prior scaled to this batch mean.
            terms = kda.expected_feature_terms(
                **kwargs, tile=tile, chunk=chunk
            )
        else:
            # Historical diagnostic: collapse the batch to its mean length.
            terms = offline.mean_collapsed_feature_terms(
                **kwargs, tile=tile, chunk=chunk
            )
        cost = sum(getattr(model, key) * terms[key] for key in keys)
        # The deployed cost() applies the serialized-pipeline cliff.
        if kda.explicit_bytes(
            n_kq=shape["n_kq"],
            n_v=shape["n_v"],
            d_k=shape["d_k"],
            d_v=shape["d_v"],
            kernel_size=shape["kernel_size"],
            tile=tile,
        ) > kda.TILE_STREAM_LIMIT:
            cost *= kda.SERIALIZED_FACTOR
        scored.append((cost, tile, chunk))
    scored.sort()
    return scored[0][1], scored[0][2]


def evaluate(cells, measured, model, mode):
    rows = []
    for cell in cells:
        name = cell["cell"]
        lattice = measured.get(name)
        if not lattice:
            continue
        tile, chunk = pick(model, cell["shape"], cell["configs"], mode)
        if (tile, chunk) not in lattice:
            rows.append({"cell": name, "unmeasured": [tile, chunk]})
            continue
        oracle = min(lattice, key=lattice.get)
        rows.append(
            {
                "cell": name,
                "pick": [tile, chunk],
                "pick_ms": lattice[(tile, chunk)],
                "oracle": list(oracle),
                "oracle_ms": lattice[oracle],
                "regret": lattice[(tile, chunk)] / lattice[oracle] - 1.0,
            }
        )
    return rows


def summarize(rows):
    regrets = [row["regret"] for row in rows if "regret" in row]
    return {
        "cells": len(regrets),
        "exact": sum(1 for value in regrets if value <= 1e-12),
        "unmeasured": sum(1 for row in rows if "unmeasured" in row),
        "mean": statistics.fmean(regrets) if regrets else None,
        "max": max(regrets) if regrets else None,
        "rows": sorted(rows, key=lambda row: -row.get("regret", 1.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", type=pathlib.Path, required=True)
    parser.add_argument("--measurements", type=pathlib.Path, nargs="+", required=True)
    parser.add_argument("--model", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args()

    cells = [
        json.loads(line)
        for line in args.cells.read_text().splitlines()
        if line.strip()
    ]
    measured = load_measured(args.measurements)
    model = priced_model(json.loads(args.model.read_text())["weights"])

    payload = {}
    for mode in ("expected", "exact", "legacy"):
        summary = summarize(evaluate(cells, measured, model, mode))
        payload[mode] = summary
        print(
            f"{mode:10s} cells {summary['cells']:3d} "
            f"unmeasured {summary['unmeasured']} exact {summary['exact']:3d}  "
            f"mean {100 * (summary['mean'] or 0):6.3f}%  "
            f"max {100 * (summary['max'] or 0):6.3f}%"
        )
        for row in summary["rows"][:5]:
            if "regret" in row:
                print(
                    f"   {100 * row['regret']:7.3f}%  {row['cell']}  "
                    f"pick {row['pick']}  oracle {row['oracle']}"
                )
    if args.out:
        args.out.write_text(json.dumps(payload, indent=1) + "\n")


if __name__ == "__main__":
    main()
