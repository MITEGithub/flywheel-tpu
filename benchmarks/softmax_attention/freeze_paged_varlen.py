"""Freeze the paged-varlen picks of a held-out cell set before measuring it.

The model is installed into `paged_block_heuristic.HEURISTICS` from the fit
file, every cell's pick is computed from static inputs only, and the payload
is written with its sha256.  Run this before the held-out measurements; never
re-run it after seeing them.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import pathlib
import sys
from datetime import datetime, timezone

from flywheel_tpu.softmax_attention import paged_block_heuristic as h


def payload_sha(payload: dict) -> str:
    body = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", type=pathlib.Path, required=True)
    parser.add_argument("--model", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()

    model_json = json.loads(args.model.read_text())
    weights = model_json["weights"]
    fields = {field.name for field in dataclasses.fields(h.PagedBlockHeuristic)}
    model = h.PagedBlockHeuristic(
        device="TPU v6",
        dtype="bfloat16",
        **{key: float(value) for key, value in weights.items() if key in fields},
    )
    h.HEURISTICS[("TPU v6", "bfloat16")] = model

    cells = [
        json.loads(line)
        for line in args.cells.read_text().splitlines()
        if line.strip()
    ]
    predictions = []
    for cell in cells:
        spec = cell["cell"]
        name = spec["name"] if isinstance(spec, dict) else spec
        shape = cell["shape"]
        static = dict(
            total_q=shape["total_q"],
            nseqs=shape["nseqs"],
            max_seqlen_q=shape["max_seqlen_q"],
            max_seqlen_k=shape["max_seqlen_k"],
            page_size=shape["page_size"],
            num_q_heads=shape["num_q_heads"],
            num_kv_heads=shape["num_kv_heads"],
            head_dim=shape["head_dim"],
            has_window=False,
            capacity=shape["capacity"],
        )
        causal = bool(spec.get("causal", True)) if isinstance(spec, dict) else True
        points = h.candidates(**static)
        if not points:
            raise SystemExit(f"{name}: no legal build")
        costs = []
        for block in points:
            terms = h.expected_feature_terms(
                block=block, causal=causal, **static
            )
            costs.append(
                (
                    model.cost(terms),
                    [
                        block.block_q,
                        block.block_kv,
                        block.block_q_compute,
                        block.block_kv_compute,
                    ],
                )
            )
        costs.sort()
        predictions.append(
            {
                "cell": name,
                "pick": costs[0][1],
                "cost": costs[0][0],
                "lattice": [config for _, config in costs],
            }
        )

    payload = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "predictions": predictions,
    }
    payload["payload_sha256"] = payload_sha(payload["predictions"])
    args.out.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"froze {len(predictions)} cells -> {args.out}")
    print(f"payload_sha256 {payload['payload_sha256']}")
    for item in predictions:
        print(f"  {item['cell']}: pick {item['pick']}")


if __name__ == "__main__":
    main()
