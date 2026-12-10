"""Freeze the KDA prefill block heuristic's picks for a held-out cell list.

The held-out protocol is: every pick is written here, before any of the cells is
measured, and only then is the measurement run and scored by
evaluate_kda_heldout.py. This script therefore never measures anything; it
joins each cell's exact shape with the fitted cost model, walks the kernel's
legal lattice, and records the pick (plus the whole lattice, so the reader can
see what the measured oracle will be compared against).

The pick comes from kda_block_heuristic.choose_kda_block_config. That function
reads the module's HEURISTICS table, so when a fitted model.json is loaded the
weights are installed there for the duration of the call and restored after.

A cell whose shape is outside the fitted domain, or whose pick is not on its
own lattice, is a hard error: silently skipping it would let the held-out
measurement start with an unsound prediction. A cell whose head count has no
feasible tile at all is recorded as infeasible with a null pick -- there is no
config to measure, and the production wrapper falls back to the kernel
defaults there.

Usage:
  uv run --with numpy --with jax python \
      benchmarks/linear_attention/freeze_kda_heldout.py \
      [--cells benchmarks/linear_attention/results/kda_tune_20261118/cells_heldout.jsonl] \
      [--out benchmarks/linear_attention/results/kda_heuristic/heldout_predictions.json] \
      [--model results/kda_heuristic/model.json]
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import json
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from flywheel_tpu.linear_attention import kda_block_heuristic as kda  # noqa: E402

DEFAULT_CELLS = (
    REPO
    / "benchmarks/linear_attention/results/kda_tune_20261118/cells_heldout.jsonl"
)
DEFAULT_OUT = (
    REPO
    / "benchmarks/linear_attention/results/kda_heuristic/heldout_predictions.json"
)
DEFAULT_MODEL = REPO / "results/kda_heuristic/model.json"

# The same order as distill_kda_block_heuristic.py and model.json's weights.
FEATURE_KEYS = ("const", "program", "tiles", "dma", "state", "conv", "math")
SHAPE_KEYS = (
    "n_kq", "n_v", "d_k", "d_v", "kernel_size", "nseqs", "seq",
)
DTYPE_TAGS = {
    "bfloat16": "bf16", "float32": "f32", "float8_e4m3fn": "fp8",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=pathlib.Path, default=DEFAULT_CELLS)
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--model", type=pathlib.Path, default=DEFAULT_MODEL)
    return parser.parse_args(argv)


def dtype_tag(dtype: str) -> str:
    return DTYPE_TAGS.get(dtype, dtype)


def cell_key(row: dict) -> str:
    """The tuner's `kda-kq<N>v<M>-d<K>x<V>-k<KS>-n<NSEQ>-s<SEQ>-bf16` key."""
    return (
        f"{row['op']}-kq{row['n_kq']}v{row['n_v']}"
        f"-d{row['d_k']}x{row['d_v']}-k{row['kernel_size']}"
        f"-n{row['nseqs']}-s{row['seq']}-{dtype_tag(row['dtype'])}"
    )


def shape_from_cell(cell: str) -> dict:
    """The inverse of cell_key for the shape fields."""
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


def load_cells(path: pathlib.Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{line_number}: {exc}") from None
        missing = [key for key in ("op", *SHAPE_KEYS, "dtype") if key not in row]
        if missing:
            raise SystemExit(f"{path}:{line_number}: missing {missing}")
        rows.append(row)
    return rows


def load_model(path: pathlib.Path | None):
    """(model, cliff factor, source). model.json wins over the module table."""
    base = kda.TPU_V6_BF16
    if path is not None and path.exists():
        payload = json.loads(path.read_text())
        weights = payload.get("weights")
        if not isinstance(weights, dict):
            raise SystemExit(f"{path}: no weights mapping")
        missing = [key for key in FEATURE_KEYS if key not in weights]
        if missing:
            raise SystemExit(f"{path}: missing weights {missing}")
        model = kda.KdaBlockHeuristic(
            device=payload.get("device", base.device),
            dtype=payload.get("dtype", base.dtype),
            **{key: float(weights[key]) for key in FEATURE_KEYS},
        )
        factor = float(
            payload.get("lattice", {}).get(
                "serialized_factor", kda.SERIALIZED_FACTOR
            )
        )
        return model, factor, str(path)
    return (
        base,
        kda.SERIALIZED_FACTOR,
        f"module {base.device} {base.dtype} (unfitted placeholder)",
    )


@contextlib.contextmanager
def installed(model: kda.KdaBlockHeuristic, factor: float):
    """Make the chooser and cost() use `model` and `factor`, then restore."""
    key = (model.device, model.dtype)
    had = key in kda.HEURISTICS
    previous = kda.HEURISTICS.get(key)
    previous_factor = kda.SERIALIZED_FACTOR
    kda.HEURISTICS[key] = model
    kda.SERIALIZED_FACTOR = factor
    try:
        yield
    finally:
        kda.SERIALIZED_FACTOR = previous_factor
        if had:
            kda.HEURISTICS[key] = previous
        else:
            del kda.HEURISTICS[key]


def pick_for(
    model: kda.KdaBlockHeuristic, factor: float, shape: dict
) -> tuple[int, int] | None:
    num_tokens = shape["nseqs"] * shape["seq"]
    with installed(model, factor):
        return kda.choose_kda_block_config(
            num_tokens=num_tokens,
            nseqs=shape["nseqs"],
            n_kq=shape["n_kq"],
            n_v=shape["n_v"],
            d_k=shape["d_k"],
            d_v=shape["d_v"],
            kernel_size=shape["kernel_size"],
            device_name=model.device,
            dtype=model.dtype,
        )


def shape_of(row: dict) -> dict:
    return {key: row[key] for key in SHAPE_KEYS}


def freeze(
    rows: list[dict], model: kda.KdaBlockHeuristic, factor: float, source: str
) -> dict:
    entries: dict[str, dict] = {}
    predictions: dict[str, list[int] | None] = {}
    for row in rows:
        key = cell_key(row)
        shape = shape_of(row)
        num_tokens = shape["nseqs"] * shape["seq"]
        lattice = kda.candidates(
            num_tokens=num_tokens,
            nseqs=shape["nseqs"],
            n_kq=shape["n_kq"],
            n_v=shape["n_v"],
            d_k=shape["d_k"],
            d_v=shape["d_v"],
            kernel_size=shape["kernel_size"],
        )
        if not lattice:
            # No tile compiles for this head count; the chooser declines and the
            # kernel defaults are the only launchable answer. Recorded, not
            # scored: there is no feasible config to measure.
            entries[key] = {
                "shape": shape,
                "num_tokens": num_tokens,
                "pick": None,
                "infeasible": True,
                "reason": "no tile compiles for this head count",
            }
            predictions[key] = None
            continue
        pick = pick_for(model, factor, shape)
        if pick is None:
            raise SystemExit(
                f"{key}: outside the fitted domain; fix the domain before "
                "measuring, do not skip it"
            )
        if pick not in lattice:
            raise SystemExit(
                f"{key}: pick {list(pick)} is not on its lattice {lattice}"
            )
        with installed(model, factor):
            cost = {
                (tile, chunk): model.cost(
                    num_tokens=num_tokens,
                    nseqs=shape["nseqs"],
                    n_kq=shape["n_kq"],
                    n_v=shape["n_v"],
                    d_k=shape["d_k"],
                    d_v=shape["d_v"],
                    kernel_size=shape["kernel_size"],
                    tile=tile,
                    chunk=chunk,
                )
                for tile, chunk in lattice
            }
        # Stable sort, so equal-cost points keep the lattice's own order.
        ranking = sorted(lattice, key=cost.__getitem__)
        entries[key] = {
            "shape": shape,
            "num_tokens": num_tokens,
            "pick": [pick[0], pick[1]],
            "lattice": [[tile, chunk] for tile, chunk in lattice],
            "costs": {
                f"{tile}x{chunk}": cost[(tile, chunk)]
                for tile, chunk in ranking
            },
            "ranking": [[tile, chunk] for tile, chunk in ranking],
        }
        predictions[key] = [pick[0], pick[1]]
    return {
        "frozen_at_utc": datetime.datetime.now(
            datetime.timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": {
            "weights": {key: float(getattr(model, key)) for key in FEATURE_KEYS},
            "source": source,
            "device": model.device,
            "dtype": model.dtype,
            "serialized_factor": factor,
        },
        "predictions": predictions,
        "cells": entries,
    }


def write_payload(payload: dict, path: pathlib.Path) -> str:
    """Write the JSON with a trailing newline; return the sha256 of the bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2) + "\n"
    data = text.encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def main(argv=None):
    args = parse_args(argv)
    rows = load_cells(args.cells)
    model, factor, source = load_model(args.model)
    payload = freeze(rows, model, factor, source)
    digest = write_payload(payload, args.out)

    print(f"{'cell':<52} {'pick':>10} {'tokens':>8} {'lattice':>7}")
    for key, entry in payload["cells"].items():
        print(
            f"{key:<52} {str(entry['pick']):>10} "
            f"{entry['num_tokens']:>8} {len(entry.get('lattice', ())):>7}"
        )
    print(f"model: {source}")
    print(f"wrote {args.out}")
    print(f"sha256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
