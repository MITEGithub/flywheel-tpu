"""Freeze KDA picks for a ragged-batch held-out set before measuring it.

The pick is the deployed static rule: the candidate list is the prior-q99
capped lattice (the runtime cannot see the per-sequence split), and cost comes
from the expected length distribution. The output records the model hash and a
timestamp, so the measurement that follows cannot be used to tune the pick.

Usage:
    uv run python benchmarks/linear_attention/freeze_kda_varlen.py \
        --cells /tmp/kda_varlen_heldout_cells.jsonl \
        --model results/kda_heuristic/model.json \
        --out results/kda_heuristic/varlen_heldout_predictions.json
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import pathlib

from flywheel_tpu.linear_attention import kda_block_heuristic as kda


FEATURE_KEYS = (
    "const", "program", "tiles", "dma", "state", "conv", "math", "pad"
)


def predicted_pick(shape: dict, configs: list[dict], weights: dict) -> dict:
    priced = dataclasses.replace(
        kda.TPU_V6_BF16,
        **{key: float(weights[key]) for key in FEATURE_KEYS},
    )
    scored = []
    for config in configs:
        terms = kda.expected_feature_terms(
            num_tokens=sum(shape["lengths"]),
            nseqs=shape["nseqs"],
            n_kq=shape["n_kq"],
            n_v=shape["n_v"],
            d_k=shape["d_k"],
            d_v=shape["d_v"],
            kernel_size=shape["kernel_size"],
            tile=int(config["tile"]),
            chunk=int(config["chunk"]),
        )
        cost = sum(getattr(priced, key) * terms[key] for key in FEATURE_KEYS)
        # The deployed cost() also applies the serialized-pipeline cliff.
        explicit = kda.explicit_bytes(
            n_kq=shape["n_kq"],
            n_v=shape["n_v"],
            d_k=shape["d_k"],
            d_v=shape["d_v"],
            kernel_size=shape["kernel_size"],
            tile=int(config["tile"]),
        )
        if explicit > kda.TILE_STREAM_LIMIT:
            cost *= kda.SERIALIZED_FACTOR
        scored.append((cost, int(config["tile"]), int(config["chunk"])))
    if not scored:
        raise SystemExit(f"no candidates for {shape}")
    scored.sort()
    cost, tile, chunk = scored[0]
    return {
        "pick": [tile, chunk],
        "cost": cost,
        "lattice": [[tile, chunk] for _, tile, chunk in sorted(scored)],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", type=pathlib.Path, required=True)
    parser.add_argument("--model", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()

    model_bytes = args.model.read_bytes()
    model = json.loads(model_bytes)
    weights = model["weights"]
    cells = [
        json.loads(line)
        for line in args.cells.read_text().splitlines()
        if line.strip()
    ]
    predictions = []
    for cell in cells:
        pick = predicted_pick(cell["shape"], cell["configs"], weights)
        predictions.append({"cell": cell["cell"], **pick})
    payload = {
        "frozen_at_utc": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
        "predictions": predictions,
    }
    text = json.dumps(payload, indent=1) + "\n"
    args.out.write_text(text)
    print(f"wrote {args.out}")
    print(f"sha256 {hashlib.sha256(text.encode()).hexdigest()}")
    for item in predictions:
        print(f"  {item['cell']}: {item['pick']}")


if __name__ == "__main__":
    main()
