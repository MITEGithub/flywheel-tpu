"""Measure dense varlen (ragged) prefill on packed batches of unequal lengths.

Each plan packs `nseqs` sequences of the given per-sequence `lengths` into one
ragged batch: q/k/v are the concatenation of every sequence's tokens, and
`cu_seqlens_q = cu_seqlens_k` describe the ragged layout. The kernel is built
with explicit block sizes and head fold, bypassing the block heuristic, so a
plan can probe any lattice point.

Usage on the TPU host:

    cd ~/flywheel-fwd-heuristic && PYTHONPATH=. ~/venv-flywheel-tpu/bin/python \
        benchmarks/softmax_attention/measure_fwd_varlen.py \
        --plan results/fwd_varlen/fit_plan.json \
        --out /tmp/fwd_varlen/fit --compile-only

Plan file: one JSON object `{"plans": [...]}` or JSONL. Each plan:

    {"cell": "h16d128-n16-m2048-spiky-b1024qc256kvc256f2",
     "shape": {"nseqs": 16, "lengths": [...], "num_heads": 16,
               "num_kv_heads": 16, "head_dim": 128, "causal": true},
     "config": {"block_q": 1024, "block_kv": 1024, "block_q_compute": 256,
                "block_kv_compute": 256, "num_stages": 2, "head_fold": 2}}

Each plan writes `OUT/<cell>.jsonl` with `start`, then `timing` or `error`.

Host-only validation, no JAX device is touched:

    python benchmarks/softmax_attention/measure_fwd_varlen.py \
        --check-plan results/fwd_varlen/fit_plan.json
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any

SHAPE_INT_FIELDS = ("nseqs", "num_heads", "num_kv_heads", "head_dim")
CONFIG_INT_FIELDS = (
    "block_q",
    "block_kv",
    "block_q_compute",
    "block_kv_compute",
    "num_stages",
    "head_fold",
)
TILE_ROWS = 8  # v6e HBM bf16 tile; the per-seq schedule aligns bases to it


def load_plans(path: Path) -> list[dict[str, Any]]:
    """Load a `{"plans": [...]}` document, a bare list, or JSONL."""
    text = path.read_text()
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        doc = None
    if isinstance(doc, dict) and "plans" in doc:
        plans = doc["plans"]
    elif isinstance(doc, list):
        plans = doc
    elif isinstance(doc, dict):
        plans = [doc]
    else:
        plans = []
        for lineno, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                plans.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}:{lineno}: not a JSON plan object: {exc}"
                ) from exc
    if not isinstance(plans, list):
        raise ValueError(f"{path}: plan collection is not a list")
    return plans


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_plan(plan: Any) -> list[str]:
    """Return the list of validation errors; empty means the plan is valid."""
    errors: list[str] = []
    if not isinstance(plan, dict):
        return [f"plan is {type(plan).__name__}, expected an object"]

    cell = plan.get("cell")
    if not isinstance(cell, str) or not cell:
        errors.append("cell must be a non-empty string")

    shape = plan.get("shape")
    if not isinstance(shape, dict):
        errors.append("shape must be an object")
        shape = {}
    for field in SHAPE_INT_FIELDS:
        value = shape.get(field)
        if not _is_int(value):
            errors.append(f"shape.{field} must be an integer")
        elif value <= 0:
            errors.append(f"shape.{field} must be > 0")
    if not isinstance(shape.get("causal"), bool):
        errors.append("shape.causal must be a bool")

    lengths = shape.get("lengths")
    if not isinstance(lengths, list):
        errors.append("shape.lengths must be a list")
        lengths = []
    elif not lengths:
        errors.append("shape.lengths must not be empty")
    else:
        bad = [
            i
            for i, length in enumerate(lengths)
            if not _is_int(length) or length < 0
        ]
        if bad:
            errors.append(
                "shape.lengths must be non-negative integers; "
                f"bad indices {bad[:8]}"
            )
        elif sum(lengths) <= 0:
            errors.append("shape.lengths must sum to > 0")
        nseqs = shape.get("nseqs")
        if _is_int(nseqs) and nseqs != len(lengths):
            errors.append(
                f"shape.nseqs={nseqs} but len(lengths)={len(lengths)}"
            )

    config = plan.get("config")
    if not isinstance(config, dict):
        errors.append("config must be an object")
        config = {}
    for field in CONFIG_INT_FIELDS:
        value = config.get(field)
        if not _is_int(value):
            errors.append(f"config.{field} must be an integer")
        elif value <= 0:
            errors.append(f"config.{field} must be > 0")

    bq = config.get("block_q")
    bkv = config.get("block_kv")
    qc = config.get("block_q_compute")
    kvc = config.get("block_kv_compute")
    fold = config.get("head_fold")
    stages = config.get("num_stages")
    heads = shape.get("num_heads")
    kv_heads = shape.get("num_kv_heads")
    if _is_int(bq) and _is_int(bkv):
        if bq != bkv:
            errors.append("the reduced lattice uses square blocks (bq == bkv)")
        if bq % TILE_ROWS or bkv % TILE_ROWS:
            errors.append(f"block_q/block_kv must be multiples of {TILE_ROWS}")
        total = sum(lengths) if lengths else 0
        padded = -(-total // 128) * 128
        if bq > padded:
            errors.append(f"block_q={bq} exceeds padded total {padded}")
    if _is_int(bq) and _is_int(qc):
        if 2 * qc > bq or bq % qc:
            errors.append(
                f"need 2*block_q_compute <= block_q and divisibility; "
                f"got bq={bq}, qc={qc}"
            )
    if _is_int(bkv) and _is_int(kvc) and bkv % kvc:
        errors.append(f"block_kv={bkv} not divisible by kvc={kvc}")
    if _is_int(stages) and stages < 2:
        errors.append(f"num_stages={stages} below the kernel minimum 2")
    if _is_int(fold) and _is_int(heads):
        if heads % fold:
            errors.append(f"head_fold={fold} does not divide heads={heads}")
        if fold > 1 and (_is_int(kv_heads) and kv_heads != heads):
            errors.append("head_fold > 1 requires MHA")
    return errors


def plan_summary(plan: dict[str, Any]) -> str:
    shape = plan["shape"]
    config = plan["config"]
    lengths = shape["lengths"]
    tokens = sum(lengths)
    mean = tokens / len(lengths) if lengths else 0.0
    return (
        f"len[min={min(lengths) if lengths else 0} mean={mean:.1f} "
        f"max={max(lengths) if lengths else 0}] tokens={tokens} "
        f"bq={config['block_q']} qc={config['block_q_compute']} "
        f"kvc={config['block_kv_compute']} f={config['head_fold']}"
    )


def check_plans(plans: list[dict[str, Any]]) -> int:
    """Print one line per plan; return a process exit code."""
    seen: set[str] = set()
    failures = 0
    for index, plan in enumerate(plans):
        errors = validate_plan(plan)
        cell = plan.get("cell") if isinstance(plan, dict) else None
        if isinstance(cell, str) and cell:
            if cell in seen:
                errors.append(f"duplicate cell {cell!r}")
            seen.add(cell)
        label = cell if isinstance(cell, str) and cell else f"<plan {index}>"
        if errors:
            failures += 1
            for error in errors:
                print(f"[FAIL] {label}: {error}")
        else:
            print(f"[ok]   {label}: {plan_summary(plan)}")
    print(f"{len(plans) - failures}/{len(plans)} plans valid")
    return 1 if failures else 0


# ---------------------------------------------------------------------------
# Benchmark (JAX only)
# ---------------------------------------------------------------------------


def make_inputs(shape: dict[str, Any], dtype):
    """Packed q/k/v (head-major), cu_seqlens, and the padded packed total."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    lengths = shape["lengths"]
    heads = shape["num_heads"]
    kv_heads = shape["num_kv_heads"]
    head_dim = shape["head_dim"]
    total = sum(lengths)
    padded = -(-total // 128) * 128
    keys = jax.random.split(jax.random.PRNGKey(0), 3)
    q = jax.random.normal(keys[0], (heads, total, head_dim), dtype)
    k = jax.random.normal(keys[1], (kv_heads, total, head_dim), dtype)
    v = jax.random.normal(keys[2], (kv_heads, total, head_dim), dtype)
    pad = padded - total
    if pad:
        q = jnp.pad(q, ((0, 0), (0, pad), (0, 0)))
        k = jnp.pad(k, ((0, 0), (0, pad), (0, 0)))
        v = jnp.pad(v, ((0, 0), (0, pad), (0, 0)))
    cu = np.zeros(len(lengths) + 1, np.int32)
    cu[1:] = np.cumsum(lengths)
    cu = jnp.asarray(cu)
    return jax.block_until_ready((q, k, v, cu, cu)), padded


def make_step(shape: dict[str, Any], config: dict[str, Any]):
    """(step, time_call) for one pinned build."""
    import math

    import jax

    from flywheel_tpu.softmax_attention.config import (
        BlockSizes,
        QKVLayout,
        next_pow2,
    )
    from flywheel_tpu.softmax_attention.dispatch import make_flash_attn_mha
    from flywheel_tpu.softmax_attention.variant import Variant
    from benchmarks.common.timing import time_call

    lengths = shape["lengths"]
    max_seqlen = max(lengths)
    operands, padded_total = make_inputs(shape, jax.numpy.bfloat16)
    bucket = min(padded_total, next_pow2(max_seqlen))
    kernel = make_flash_attn_mha(
        shape["num_heads"],
        padded_total,
        padded_total,
        variant=Variant(
            softmax_scale=1.0 / math.sqrt(shape["head_dim"]),
            causal=bool(shape["causal"]),
        ),
        block_sizes=BlockSizes(
            block_q=config["block_q"],
            block_kv=config["block_kv"],
            block_q_compute=config["block_q_compute"],
            block_kv_compute=config["block_kv_compute"],
            num_stages=config["num_stages"],
            qkv_layout=QKVLayout.HEAD_DIM_MINOR,
        ),
        head_dim=shape["head_dim"],
        num_kv_heads=shape["num_kv_heads"],
        head_fold=config["head_fold"],
        transposed_pv=False,
        varlen_max_seqlen_kv=bucket,
    )
    call = jax.jit(kernel)
    q, k, v, cu_q, cu_k = operands

    def step(state):
        return call(q, k, v, cu_q, cu_k), state

    return step, time_call


def _write_event(path: Path, event: dict[str, Any]) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(event) + "\n")


def _event(kind, plan, status, **extra):
    event = {
        "event": kind,
        "cell": plan["cell"],
        "shape": plan["shape"],
        "config": plan["config"],
        "median_ms": None,
        "samples_ms": [],
        "status": status,
        "error": None,
    }
    event.update(extra)
    return event


def _completed(path: Path) -> str | None:
    """The last recorded status if this cell already finished, else None."""
    status = None
    try:
        for line in path.read_text().splitlines():
            if line.strip():
                status = json.loads(line).get("status")
    except (OSError, json.JSONDecodeError):
        return None
    return status if status in ("ok", "compiled") else None


def run_plans(args) -> int:
    import jax
    import jax.numpy as jnp

    plans = load_plans(args.plan)
    args.out.mkdir(parents=True, exist_ok=True)
    device = jax.devices()[0].device_kind
    print(f"device: {device}  dtype=bfloat16")
    print("compile-only" if args.compile_only else "timing")

    failures = 0
    for plan in plans:
        errors = validate_plan(plan)
        if errors:
            failures += 1
            cell = plan.get("cell") if isinstance(plan, dict) else "invalid"
            for error in errors:
                print(f"[skip] {cell}: {error}")
            continue

        cell = plan["cell"]
        shape = plan["shape"]
        path = args.out / f"{cell}.jsonl"
        if path.exists() and not args.force:
            completed = _completed(path)
            if completed is not None:
                print(f"[done] {cell}: {completed}, skipping")
                continue
        if path.exists():
            path.unlink()
        _write_event(path, _event("start", plan, "running"))
        try:
            step, time_call = make_step(shape, plan["config"])
            total = sum(shape["lengths"])
            padded = -(-total // 128) * 128
            if args.compile_only:
                import jax as _jax

                out, _ = _jax.block_until_ready(step(0))
                timing = {"compile_s": None, "median_ms": None,
                          "samples_ms": []}
                status = "compiled"
            else:
                timing, out = time_call(step, 0)
                status = "ok"
            out = jnp.asarray(out)
            if not bool(jnp.isfinite(out.astype(jnp.float32)).all()):
                raise RuntimeError("non-finite output")
            _write_event(
                path,
                _event(
                    "timing",
                    plan,
                    status,
                    median_ms=timing["median_ms"],
                    samples_ms=timing["samples_ms"],
                    compile_s=timing["compile_s"],
                    num_tokens=total,
                    padded_total=padded,
                    device=device,
                    dtype="bfloat16",
                ),
            )
            shown = (
                "compiled"
                if args.compile_only
                else f"median {timing['median_ms']:.3f} ms"
            )
            print(f"[ok] {cell}: {shown}")
        except Exception as exc:  # noqa: BLE001 - report every failure
            failures += 1
            _write_event(
                path,
                _event(
                    "error",
                    plan,
                    "error",
                    error=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc(),
                ),
            )
            print(f"[error] {cell}: {type(exc).__name__}: {exc}")

    print(f"done: {len(plans) - failures}/{len(plans)} plans succeeded")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure dense varlen prefill on unequal-length batches."
    )
    parser.add_argument("--plan", type=Path, help="plan JSON or JSONL")
    parser.add_argument("--out", type=Path, help="output directory")
    parser.add_argument(
        "--compile-only",
        action="store_true",
        help="compile and run one call per plan, skip the timing loop",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-measure cells whose last event already succeeded",
    )
    parser.add_argument(
        "--check-plan",
        type=Path,
        metavar="PATH",
        help="validate a plan on the host only; touches no device",
    )
    args = parser.parse_args()

    if args.check_plan is not None:
        return check_plans(load_plans(args.check_plan))
    if args.plan is None or args.out is None:
        parser.error("--plan and --out are required unless --check-plan is used")
    return run_plans(args)


if __name__ == "__main__":
    sys.exit(main())
