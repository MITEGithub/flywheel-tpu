"""Measure fused_conv1d_kda on packed batches of unequal sequence lengths.

Each plan packs `nseqs` sequences of the given per-sequence `lengths` into one
ragged batch: `qkv` / `b` / `g` are the concatenation of every sequence's
tokens, and `query_start_loc` / `seq_lens` describe the ragged layout. The
kernel's PER_SEQ metadata cuts tiles from `query_start_loc`, so no kernel
change is needed.

The kernel is called with explicit `mixed_tile_size` and `compute_chunk_size`,
bypassing the block heuristic, so a plan can probe any legal configuration.

Usage on the TPU host:

    cd <repo> && PYTHONPATH=. python \\
        benchmarks/linear_attention/measure_kda_varlen.py \\
        --plan plans.json --out results/varlen \\
        --warmup 3 --iters 10 --rounds 5

Plan file: either one JSON object `{"plans": [...]}` or JSONL (one plan object
per line):

    {"plans": [
      {"cell": "kq16v16-k4-n16-m2048-spiky-t128c64",
       "shape": {"nseqs": 16,
                 "lengths": [8192, 1, 1, 1, 1, 1, 1, 1,
                             1, 1, 1, 1, 1, 1, 1, 1],
                 "n_kq": 16, "n_v": 16, "d_k": 128, "d_v": 128,
                 "kernel_size": 4},
       "config": {"tile": 128, "chunk": 64}}
    ]}

Each plan writes `OUT/<cell>.jsonl` with `start`, `timing` (or `error`) events.
Every line carries `event`, `cell`, `shape`, `config`, `median_ms`,
`samples_ms`, `status` and `error`.

Host-only validation, no JAX device is touched:

    python benchmarks/linear_attention/measure_kda_varlen.py \\
        --check-plan plans.json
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

# Kernel constraints (see flywheel_tpu.linear_attention.kda.wrapper and
# kda/config.py). compute_chunk_size is a multiple of BF16_TILE_ROWS = 16, must
# exceed the conv history, and every inverse level below it must divide it.
CHUNK_MULTIPLE = 16
INVERSE_BLOCK = 64  # BF16_TILE_ROWS * BLOCKS_PER_LEVEL


# ---------------------------------------------------------------------------
# Plan parsing and validation (host-only, no JAX import)
# ---------------------------------------------------------------------------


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


def _chunk_legal(chunk: int, kernel_size: int) -> bool:
    """The wrapper's launch checks on compute_chunk_size."""
    if chunk <= 0 or chunk % CHUNK_MULTIPLE or chunk <= kernel_size - 1:
        return False
    block = INVERSE_BLOCK
    while block < chunk:
        if chunk % block:
            return False
        block *= 4
    return True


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
            i for i, length in enumerate(lengths)
            if not _is_int(length) or length < 1
        ]
        if bad:
            errors.append(
                "shape.lengths must be integers >= 1; "
                f"bad indices {bad[:8]}"
            )
        elif sum(lengths) <= 0:
            errors.append("shape.lengths must sum to > 0")
        nseqs = shape.get("nseqs")
        if _is_int(nseqs) and nseqs != len(lengths):
            errors.append(
                f"shape.nseqs={nseqs} but len(lengths)={len(lengths)}"
            )
        if _is_int(shape.get("d_k")) and shape["d_k"] != 128:
            errors.append(f"shape.d_k={shape['d_k']} outside the KDA sweep (128)")
        if _is_int(shape.get("d_v")) and shape["d_v"] != 128:
            errors.append(f"shape.d_v={shape['d_v']} outside the KDA sweep (128)")
        kernel_size = shape.get("kernel_size")
        if _is_int(kernel_size) and not 2 <= kernel_size <= 17:
            errors.append(f"shape.kernel_size={kernel_size} outside [2, 17]")

    config = plan.get("config")
    if not isinstance(config, dict):
        errors.append("config must be an object")
        config = {}
    tile = config.get("tile")
    chunk = config.get("chunk")
    if not _is_int(tile):
        errors.append("config.tile must be an integer")
    elif tile <= 0:
        errors.append(f"config.tile={tile} must be > 0")
    if not _is_int(chunk):
        errors.append("config.chunk must be an integer")
    elif not _chunk_legal(chunk, shape.get("kernel_size", 0)
                          if _is_int(shape.get("kernel_size")) else 0):
        errors.append(
            f"config.chunk={chunk} is not a legal KDA compute chunk "
            f"(multiple of {CHUNK_MULTIPLE}, greater than the conv history, "
            "and divisible by every inverse level)"
        )
    if _is_int(tile) and _is_int(chunk) and chunk > 0 and tile % chunk:
        errors.append(f"config.tile={tile} not divisible by chunk={chunk}")

    return errors


def plan_summary(plan: dict[str, Any]) -> str:
    shape = plan["shape"]
    config = plan["config"]
    lengths = shape["lengths"]
    tokens = sum(lengths)
    mean = tokens / len(lengths) if lengths else 0.0
    return (
        f"nseqs={shape['nseqs']} tokens={tokens} "
        f"len[min={min(lengths) if lengths else 0} "
        f"mean={mean:.1f} max={max(lengths) if lengths else 0}] "
        f"tile={config['tile']} chunk={config['chunk']}"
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
    """Fresh-prefill inputs of fused_conv1d_kda for a ragged batch."""
    import jax
    import jax.numpy as jnp

    num_tokens = sum(lengths)
    num_seqs = len(lengths)
    dim = n_kq * d_k * 2 + n_v * d_v
    gate_dim = n_v * d_k
    (qkv_key, b_key, g_key, weight_key, a_log_key, dt_bias_key) = (
        jax.random.split(key, 6)
    )
    # Note: activations stay raw; the kernel l2-normalizes q/k and applies the
    # sigmoid(b) / softplus gating itself.
    qkv = jax.random.normal(qkv_key, (num_tokens, dim), dtype)
    b = jax.random.normal(b_key, (num_tokens, n_v), dtype)
    # Note: KDA gates one value per key channel, so g and dt_bias are d_k wide
    # per value head.
    g = jax.random.normal(g_key, (num_tokens, gate_dim), dtype)
    conv_weight = (
        jax.random.normal(weight_key, (dim, 1, kernel_size), jnp.float32)
        * PARAM_SCALE
    )
    a_log = jax.random.normal(a_log_key, (n_v,), jnp.float32) * PARAM_SCALE
    dt_bias = (
        jax.random.normal(dt_bias_key, (gate_dim,), jnp.float32) * PARAM_SCALE
    )

    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)
    query_start_loc = jnp.array(starts, jnp.int32)
    seq_lens = jnp.array(lengths, jnp.int32)
    state_indices = jnp.arange(1, num_seqs + 1, dtype=jnp.int32)
    distribution = jnp.array([0, num_seqs, num_seqs], jnp.int32)

    conv_state = jnp.zeros(
        (num_seqs + 1, kernel_size - 1, dim), jnp.float32
    )
    recurrent_state = jnp.zeros(
        (num_seqs + 1, n_v, d_k, d_v), jnp.float32
    )
    fixed_inputs = {
        "qkv": qkv,
        "b": b,
        "g": g,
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


def _make_step(kernel, fixed_inputs, n_kq, n_v, d_k, d_v, kernel_size, tile,
               chunk):
    def _step(conv_state, recurrent_state):
        return kernel(
            fixed_inputs["qkv"],
            fixed_inputs["b"],
            fixed_inputs["g"],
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
    """Same protocol as benchmarks.common.timing.time_stateful, plus samples.

    Donated state buffers chain across calls. Returns (median_ms, samples_ms,
    compile_s, out).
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


def run_plans(args) -> int:
    import jax
    import jax.numpy as jnp

    from flywheel_tpu.linear_attention.kda.wrapper import fused_conv1d_kda

    plans = load_plans(args.plan)
    args.out.mkdir(parents=True, exist_ok=True)
    device = jax.devices()[0].device_kind
    dtype = jnp.dtype(args.dtype)
    print(f"device: {device}  dtype={args.dtype}")
    print(
        f"timing: warmup={args.warmup} iters={args.iters} "
        f"rounds={args.rounds}"
        + ("  (compile-only)" if args.compile_only else "")
    )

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
        config = plan["config"]
        path = args.out / f"{cell}.jsonl"
        if path.exists():
            path.unlink()
        _write_event(path, _event("start", plan, "running"))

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
                fused_conv1d_kda,
                fixed_inputs,
                shape["n_kq"],
                shape["n_v"],
                shape["d_k"],
                shape["d_v"],
                shape["kernel_size"],
                config["tile"],
                config["chunk"],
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

            event = _event(
                "timing",
                plan,
                "compiled" if args.compile_only else "ok",
                median_ms=median_ms,
                samples_ms=samples,
                compile_s=compile_s,
                num_tokens=num_tokens,
                device=device,
                dtype=args.dtype,
            )
            _write_event(path, event)
            timing = (
                f"compile {compile_s:.2f}s"
                if args.compile_only
                else f"median {median_ms:.3f} ms"
            )
            print(f"[ok] {cell}: {timing}  tokens={num_tokens}")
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
        description="Measure fused_conv1d_kda on unequal-length packed batches."
    )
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
        help="validate a plan on the host only; touches no device",
    )
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args()

    if args.check_plan is not None:
        return check_plans(load_plans(args.check_plan))
    if args.plan is None or args.out is None:
        parser.error("--plan and --out are required unless --check-plan is used")
    return run_plans(args)


if __name__ == "__main__":
    sys.exit(main())
