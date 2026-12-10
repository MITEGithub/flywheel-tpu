#!/usr/bin/env python3
"""Time or compile a GDN fused-conv1d plan on this machine.

The script imports this repository's kernel, not the heuristic tool. Run it
on the machine that has the TPU:

  python3 gdn_local_runner.py --plan plan.json --out out --warmup 3 --iters 10 --rounds 5

Add ``--compile-only`` to compile each config once and skip the timing loop.

Plan format:

  {"plans": [
    {"cell": "nseqs16-...",
     "shape": {"nseqs": 16,
               "lengths": [8192, 1, 1, ...],
               "n_kq": 4, "n_v": 4, "d_k": 128, "d_v": 128,
               "kernel_size": 4},
     "config": {"tile": 128, "chunk": 64}}          # or [128, 64]
  ]}

Each distinct cell writes ``OUT/<cell>.jsonl`` with an ``event="start"`` line
and then an ``event="timing"`` or ``event="error"`` line. Every line carries
``cell, config, shape, median_ms, samples_ms, compile_s, status, error``.

Validate a plan without touching a device:

  python3 gdn_local_runner.py --check-plan plan.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any

PARAM_SCALE = 0.1

SHAPE_INT_FIELDS = ("nseqs", "n_kq", "n_v", "d_k", "d_v", "kernel_size")

# Kernel constraints (see flywheel_tpu.linear_attention.gdn.wrapper).
TILE_MIN = 128
TILE_MAX = 16383
CHUNK_MULTIPLE = 16


# ---------------------------------------------------------------------------
# Plan parsing and validation (no JAX import)
# ---------------------------------------------------------------------------


def load_plans(path: Path) -> list[dict[str, Any]]:
    """Load a ``{"plans": [...]}`` document, a bare list, or JSONL."""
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
        # Fall back to JSONL: one plan object per non-blank line.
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


def normalize_config(config: Any) -> tuple[int | None, int | None]:
    """Accept ``{"tile":..,"chunk":..}`` or ``[tile, chunk]``; else (None, None)."""
    if isinstance(config, dict):
        return config.get("tile"), config.get("chunk")
    if isinstance(config, (list, tuple)):
        if len(config) == 2:
            return config[0], config[1]
    return None, None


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

    lengths = shape.get("lengths")
    if not isinstance(lengths, list):
        errors.append("shape.lengths must be a list")
        lengths = []
    else:
        if not lengths:
            errors.append("shape.lengths must not be empty")
        bad = [
            i
            for i, length in enumerate(lengths)
            if not _is_int(length) or length < 1
        ]
        if bad:
            errors.append(
                "shape.lengths must be integers >= 1; "
                f"bad indices {bad[:8]}"
            )
        elif lengths and sum(lengths) <= 0:
            errors.append("shape.lengths must sum to > 0")
        nseqs = shape.get("nseqs")
        if _is_int(nseqs) and nseqs != len(lengths):
            errors.append(
                f"shape.nseqs={nseqs} but len(lengths)={len(lengths)}"
            )

    tile, chunk = normalize_config(plan.get("config"))
    if not _is_int(tile):
        errors.append("config.tile must be an integer")
    elif not TILE_MIN <= tile <= TILE_MAX:
        errors.append(f"config.tile={tile} outside [{TILE_MIN}, {TILE_MAX}]")
    if not _is_int(chunk):
        errors.append("config.chunk must be an integer")
    elif chunk <= 0:
        errors.append(f"config.chunk={chunk} must be > 0")
    else:
        if chunk % CHUNK_MULTIPLE:
            errors.append(
                f"config.chunk={chunk} must be a multiple of {CHUNK_MULTIPLE}"
            )
        if _is_int(tile) and chunk > 0 and tile % chunk:
            errors.append(f"config.tile={tile} not divisible by chunk={chunk}")

    return errors


def resolve_cells(plans: list[dict[str, Any]]) -> list[str]:
    """Return a unique output cell per plan.

    A repeated ``cell`` gets ``-t<tile>c<chunk>`` appended; if that suffix is
    still taken (same cell + same config appearing twice) ``-<index>`` is
    appended so no plan overwrites another's ``OUT/<cell>.jsonl``.
    """
    seen: set[str] = set()
    resolved: list[str] = []
    for index, plan in enumerate(plans, 1):
        base = plan.get("cell") if isinstance(plan, dict) else None
        cell = base if isinstance(base, str) and base else f"plan-{index}"
        if cell in seen:
            tile, chunk = normalize_config(plan.get("config"))
            candidate = f"{cell}-t{tile}c{chunk}"
            if candidate in seen:
                candidate = f"{candidate}-{index}"
            cell = candidate
        seen.add(cell)
        resolved.append(cell)
    return resolved


def plan_summary(plan: dict[str, Any]) -> str:
    shape = plan["shape"]
    tile, chunk = normalize_config(plan["config"])
    lengths = shape["lengths"]
    tokens = sum(lengths)
    mean = tokens / len(lengths) if lengths else 0.0
    return (
        f"nseqs={shape['nseqs']} tokens={tokens} "
        f"len[min={min(lengths) if lengths else 0} "
        f"mean={mean:.1f} max={max(lengths) if lengths else 0}] "
        f"tile={tile} chunk={chunk}"
    )


def check_plans(plans: list[dict[str, Any]]) -> int:
    """Print a summary per plan; return a process exit code."""
    seen: set[str] = set()
    failures = 0
    for index, plan in enumerate(plans):
        errors = validate_plan(plan)
        cell = plan.get("cell") if isinstance(plan, dict) else None
        if isinstance(cell, str) and cell:
            if cell in seen:
                # Duplicates are legal (the runner suffixes them), warn only.
                print(f"[note] duplicate cell {cell!r}; will be suffixed")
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


def make_inputs(
    key,
    lengths: list[int],
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    dtype,
):
    """Fresh-prefill inputs of fused_conv1d_gdn for a ragged batch.

    Mirrors benchmarks/linear_attention/measure_gdn_varlen.py: qkv/b/a stay
    raw (the kernel l2-normalizes q/k and handles the gating); conv_weight,
    a_log and dt_bias are scaled by PARAM_SCALE.
    """
    import jax
    import jax.numpy as jnp

    num_tokens = sum(lengths)
    num_seqs = len(lengths)
    dim = n_kq * d_k * 2 + n_v * d_v
    (qkv_key, b_key, a_key, weight_key, a_log_key, dt_bias_key) = (
        jax.random.split(key, 6)
    )
    qkv = jax.random.normal(qkv_key, (num_tokens, dim), dtype)
    b = jax.random.normal(b_key, (num_tokens, n_v), dtype)
    a = jax.random.normal(a_key, (num_tokens, n_v), dtype)
    conv_weight = (
        jax.random.normal(weight_key, (dim, 1, kernel_size), jnp.float32)
        * PARAM_SCALE
    )
    a_log = jax.random.normal(a_log_key, (n_v,), jnp.float32) * PARAM_SCALE
    dt_bias = jax.random.normal(dt_bias_key, (n_v,), jnp.float32) * PARAM_SCALE

    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)
    query_start_loc = jnp.array(starts, jnp.int32)
    seq_lens = jnp.array(lengths, jnp.int32)
    state_indices = jnp.arange(1, num_seqs + 1, dtype=jnp.int32)
    distribution = jnp.array([0, num_seqs, num_seqs], jnp.int32)

    conv_state = jnp.zeros((num_seqs + 1, kernel_size - 1, dim), jnp.float32)
    recurrent_state = jnp.zeros((num_seqs + 1, n_v, d_k, d_v), jnp.float32)
    fixed_inputs = {
        "qkv": qkv,
        "b": b,
        "a": a,
        "conv_weight": conv_weight,
        "conv_bias": None,
        "a_log": a_log,
        "dt_bias": dt_bias,
        "query_start_loc": query_start_loc,
        "state_indices": state_indices,
        "distribution": distribution,
        "seq_lens": seq_lens,
        "read_state_indices": state_indices,
    }
    return fixed_inputs, (conv_state, recurrent_state), num_tokens


def _make_step(
    kernel, fixed_inputs, n_kq, n_v, d_k, d_v, kernel_size, tile, chunk
):
    def _step(conv_state, recurrent_state):
        return kernel(
            fixed_inputs["qkv"],
            fixed_inputs["b"],
            fixed_inputs["a"],
            conv_state,
            recurrent_state,
            fixed_inputs["conv_weight"],
            fixed_inputs["conv_bias"],
            fixed_inputs["a_log"],
            fixed_inputs["dt_bias"],
            fixed_inputs["query_start_loc"],
            fixed_inputs["state_indices"],
            fixed_inputs["distribution"],
            fixed_inputs["seq_lens"],
            fixed_inputs["read_state_indices"],
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            mixed_tile_size=tile,
            compute_chunk_size=chunk,
        )

    return _step


def _time_stateful(step, state, warmup, iters, rounds):
    """Same protocol as measure_gdn_varlen.py's ``_time_stateful``.

    Donated state buffers chain across calls. Returns
    ``(median_ms, samples_ms, compile_s, out)``.
    """
    import jax

    channel = tuple(state)
    start = time.perf_counter()
    channel, out = step(*channel)
    jax.block_until_ready((channel, out))
    compile_s = time.perf_counter() - start

    for _ in range(max(0, warmup)):
        channel, out = step(*channel)
    jax.block_until_ready((channel, out))

    samples = []
    for _ in range(max(1, rounds)):
        start = time.perf_counter()
        for _ in range(max(1, iters)):
            channel, out = step(*channel)
        jax.block_until_ready((channel, out))
        samples.append(
            (time.perf_counter() - start) / max(1, iters) * 1e3
        )
    return statistics.median(samples), samples, compile_s, out


def _compile_only(step, state):
    """Compile and run one call so a smoke plan proves the shape is legal."""
    import jax

    start = time.perf_counter()
    channel, out = step(*state)
    jax.block_until_ready((channel, out))
    return time.perf_counter() - start, out


def classify(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}".lower()
    if "oom" in text or "out of memory" in text or "resource exhausted" in text:
        return "oom"
    return "error"


def _write_event(path: Path, event: dict[str, Any]) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(event) + "\n")


def _event(kind, cell, plan, status, **extra):
    event = {
        "event": kind,
        "cell": cell,
        "shape": plan["shape"],
        "config": plan["config"],
        "median_ms": None,
        "samples_ms": [],
        "compile_s": None,
        "status": status,
        "error": None,
    }
    event.update(extra)
    return event


def run_plans(args) -> int:
    import jax
    import jax.numpy as jnp

    from flywheel_tpu.linear_attention.gdn.wrapper import fused_conv1d_gdn

    plans = load_plans(args.plan)
    cells = resolve_cells(plans)
    args.out.mkdir(parents=True, exist_ok=True)
    device = jax.devices()[0].device_kind
    dtype = jnp.dtype(args.dtype)
    print(f"device: {device}  dtype={args.dtype}")
    print(
        f"timing: warmup={args.warmup} iters={args.iters} "
        f"rounds={args.rounds}"
        + ("  (compile-only)" if args.compile_only else "")
    )

    invalid = 0
    failed = 0
    for index, plan in enumerate(plans):
        errors = validate_plan(plan)
        if errors:
            # A plan the tool produced but validation rejects is a contract
            # bug, not data, so it is the only condition that fails the run.
            invalid += 1
            for error in errors:
                print(f"[skip] {cells[index]}: {error}")
            continue

        cell = cells[index]
        shape = plan["shape"]
        tile, chunk = normalize_config(plan["config"])
        path = args.out / f"{cell}.jsonl"
        if path.exists():
            path.unlink()
        _write_event(path, _event("start", cell, plan, "running"))

        try:
            fixed_inputs, zero_state, num_tokens = make_inputs(
                jax.random.PRNGKey(0),
                shape["lengths"],
                shape["n_kq"],
                shape["n_v"],
                shape["d_k"],
                shape["d_v"],
                shape["kernel_size"],
                dtype,
            )
            step = _make_step(
                fused_conv1d_gdn,
                fixed_inputs,
                shape["n_kq"],
                shape["n_v"],
                shape["d_k"],
                shape["d_v"],
                shape["kernel_size"],
                tile,
                chunk,
            )
            fresh_state = tuple(jnp.zeros_like(x) for x in zero_state)

            if args.compile_only:
                compile_s, out = _compile_only(step, fresh_state)
                median_ms = None
                samples = []
            else:
                median_ms, samples, compile_s, out = _time_stateful(
                    step,
                    fresh_state,
                    args.warmup,
                    args.iters,
                    args.rounds,
                )
            if not bool(jnp.isfinite(out.astype(jnp.float32)).all()):
                raise RuntimeError("non-finite output")

            _write_event(
                path,
                _event(
                    "timing",
                    cell,
                    plan,
                    "compiled" if args.compile_only else "ok",
                    median_ms=median_ms,
                    samples_ms=samples,
                    compile_s=compile_s,
                    num_tokens=num_tokens,
                    device=device,
                    dtype=args.dtype,
                ),
            )
            timing = (
                f"compile {compile_s:.2f}s"
                if args.compile_only
                else f"median {median_ms:.3f} ms"
            )
            print(
                f"[{'compile' if args.compile_only else 'ok'}] {cell}: "
                f"{timing}  tokens={num_tokens}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - report every failure as data
            failed += 1
            _write_event(
                path,
                _event(
                    "error",
                    cell,
                    plan,
                    classify(exc),
                    error=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc(),
                ),
            )
            print(f"[error] {cell}: {type(exc).__name__}: {exc}", flush=True)

    print(
        f"done: {len(plans) - invalid}/{len(plans)} plans ran "
        f"({failed} per-config failures recorded)"
    )
    # Per-config OOM/compile failures are data the tool reads back, so only a
    # validation failure makes the process itself fail.
    return 1 if invalid else 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, help="plan JSON or JSONL")
    parser.add_argument("--out", type=Path, help="output directory")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument(
        "--compile-only",
        action="store_true",
        help="compile and run one call per plan, skip the timing loop",
    )
    parser.add_argument(
        "--check-plan",
        type=Path,
        metavar="PATH",
        help="validate a plan without touching a device",
    )
    parser.add_argument("--dtype", default="bfloat16")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.check_plan is not None:
        return check_plans(load_plans(args.check_plan))
    if args.plan is None or args.out is None:
        print(
            "--plan and --out are required unless --check-plan is used",
            file=sys.stderr,
        )
        return 2
    return run_plans(args)


if __name__ == "__main__":
    sys.exit(main())
