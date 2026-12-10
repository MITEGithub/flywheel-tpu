#!/usr/bin/env python3
"""Time a KDA plan on this machine.

Reads ``--plan plan.json`` (``{"plans": [{cell, shape, config}, ...]}``) and
writes ``--out/<cell>.jsonl``. It imports this repository's kernel, not the
heuristic tool. Run it on the machine that has the TPU:

  python3 kda_local_runner.py --plan plan.json --out out --warmup 3 --iters 5 --rounds 5
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=5)
    return parser.parse_args(argv)


def classify(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}".lower()
    if "oom" in text or "out of memory" in text or "resource exhausted" in text:
        return "oom"
    return "error"


def normalize_config(config):
    """Accept ``{"tile":..,"chunk":..}`` or ``[tile, chunk]``."""
    if isinstance(config, dict):
        return int(config["tile"]), int(config["chunk"])
    return int(config[0]), int(config[1])


def shape_lengths(shape) -> list[int]:
    """Ragged lengths; a legacy nseqs+seq shape becomes equal lengths."""
    if shape.get("lengths") is not None:
        return [int(length) for length in shape["lengths"]]
    return [int(shape["seq"])] * int(shape["nseqs"])


def make_inputs(key, lengths, n_kq, n_v, d_k, d_v, kernel_size, dtype):
    """Fresh-prefill fused_conv1d_kda inputs for a ragged batch."""
    import jax
    import jax.numpy as jnp

    num_tokens = sum(lengths)
    num_seqs = len(lengths)
    dim = n_kq * d_k * 2 + n_v * d_v
    gate_dim = n_v * d_k
    (qkv_key, b_key, g_key, weight_key, a_log_key, dt_bias_key) = (
        jax.random.split(key, 6)
    )
    qkv = jax.random.normal(qkv_key, (num_tokens, dim), dtype)
    b = jax.random.normal(b_key, (num_tokens, n_v), dtype)
    g = jax.random.normal(g_key, (num_tokens, gate_dim), dtype)
    conv_weight = (
        jax.random.normal(weight_key, (dim, 1, kernel_size), jnp.float32)
        * 0.1
    )
    a_log = jax.random.normal(a_log_key, (n_v,), jnp.float32) * 0.1
    dt_bias = jax.random.normal(dt_bias_key, (gate_dim,), jnp.float32) * 0.1

    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)
    query_start_loc = jnp.array(starts, jnp.int32)
    seq_lens = jnp.array(lengths, jnp.int32)
    state_indices = jnp.arange(1, num_seqs + 1, dtype=jnp.int32)
    distribution = jnp.array([0, num_seqs, num_seqs], jnp.int32)

    conv_state = jnp.zeros((num_seqs + 1, kernel_size - 1, dim), jnp.float32)
    recurrent_state = jnp.zeros((num_seqs + 1, n_v, d_k, d_v), jnp.float32)
    fixed = {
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
    return fixed, (conv_state, recurrent_state)


def main(argv=None) -> int:
    import jax
    import jax.numpy as jnp

    from benchmarks.common.timing import time_stateful
    from flywheel_tpu.linear_attention.kda import wrapper

    args = parse_args(argv)
    plans = json.loads(args.plan.read_text())["plans"]
    args.out.mkdir(parents=True, exist_ok=True)
    by_cell: dict[str, list[dict]] = {}

    for index, plan in enumerate(plans, 1):
        shape, config = plan["shape"], plan["config"]
        tile, chunk = normalize_config(config)
        lengths = shape_lengths(shape)
        record = {
            "cell": plan["cell"],
            "config": config,
            "shape": shape,
            "status": "ok",
            "median_ms": None,
            "error": "",
            "kind": "measure",
        }
        try:
            fixed, zero_state = make_inputs(
                jax.random.PRNGKey(0),
                lengths,
                int(shape["n_kq"]),
                int(shape["n_v"]),
                int(shape["d_k"]),
                int(shape["d_v"]),
                int(shape["kernel_size"]),
                jnp.bfloat16,
            )
            knobs = dict(
                n_kq=int(shape["n_kq"]),
                n_v=int(shape["n_v"]),
                d_k=int(shape["d_k"]),
                d_v=int(shape["d_v"]),
                kernel_size=int(shape["kernel_size"]),
                mixed_tile_size=tile,
                compute_chunk_size=chunk,
            )

            def step(conv_state, recurrent_state):
                return wrapper.fused_conv1d_kda(
                    fixed["qkv"],
                    fixed["b"],
                    fixed["g"],
                    conv_state,
                    recurrent_state,
                    fixed["conv_weight"],
                    fixed["conv_bias"],
                    fixed["a_log"],
                    fixed["dt_bias"],
                    fixed["query_start_loc"],
                    fixed["state_indices"],
                    fixed["distribution"],
                    fixed["seq_lens"],
                    fixed["read_state_indices"],
                    **knobs,
                )

            state = tuple(jnp.zeros_like(buffer) for buffer in zero_state)
            state, out = step(*state)
            jax.block_until_ready((state, out))
            median_ms, _ = time_stateful(
                step, state, args.warmup, args.iters, args.rounds
            )
            record["median_ms"] = float(median_ms)
        except Exception as exc:  # noqa: BLE001 - a failed timing is data
            record["status"] = classify(exc)
            record["error"] = f"{type(exc).__name__}: {exc}"[:200]
        by_cell.setdefault(plan["cell"], []).append(record)
        print(
            f"measure [{index}/{len(plans)}] {record['cell']} {config} "
            f"{record['status']} {record['median_ms']}",
            flush=True,
        )

    for cell, rows in by_cell.items():
        path = args.out / f"{cell}.jsonl"
        path.write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
