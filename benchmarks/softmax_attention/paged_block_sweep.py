#!/usr/bin/env python3
"""Measure a paged-varlen block-size plan on one TPU.

    PYTHONPATH=. python benchmarks/softmax_attention/paged_block_sweep.py \\
        --plans /tmp/paged_plans/plans.json \\
        --out results/benchmark/paged_block_sweep

Every (cell, config) pair of the plans file is one timed point: q is packed
head-major (num_q_heads, total_q, head_dim), the KV cache is one merged
(npages, page_size, 2 * num_kv_heads, head_dim) bf16 pool whose token rows
interleave each kv head's K and V row, and the page table gives every sequence
its next_pow2(max k length) / page_size slots over a pool that holds only the
pages it needs.  The cache is filled once per cell and reused across configs;
configs only change the tiles pinned with ``block_sizes=``.

The call is timed with benchmarks/common/timing.py:time_call (queued calls,
one block per round, median of the rounds).  One JSONL record is written per
config; a config that raises is recorded with status=error and the sweep
continues.  A run has only a cheap sanity check, ``jnp.isfinite(out).all()``
(recorded as ``finite``); it does not compare against a reference, which the
tests do.  A record already present with status=ok is skipped.

--compile-only runs each config once and records its compile time without
timing it.  --warmup / --iters / --rounds override time_call's protocol for
a config (by default its adaptive warmup / iterations / repeats are used).
"""

# jax loads only where a TPU run needs it, so the host-only paths never
# claim the TPU.
# pylint: disable=import-outside-toplevel

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import statistics
import sys
import time
import zlib

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.common.records import recorded, write_record
from benchmarks.common.timing import REPEATS, WARMUP_CALLS, time_call
from benchmarks.softmax_attention.make_paged_plans import cell_lengths
from flywheel_tpu import flash_attn_varlen_func

RESULTS_NAME = "results.jsonl"


@dataclasses.dataclass
class Inputs:
    """One cell's packed q, merged paged cache and ragged metadata."""

    q: jax.Array
    cache: jax.Array
    cu_q_lens: jax.Array
    seqused_k: jax.Array
    block_table: jax.Array
    q_lengths: list[int]
    k_lengths: list[int]


def draw(generator: np.random.Generator, dtype: str, *shape) -> jax.Array:
    """Unit-normal values drawn on the host, in dtype."""
    block = generator.standard_normal(shape, dtype=np.float32)
    return jnp.asarray(block.astype(jnp.dtype(dtype)))


def page_table(
    generator: np.random.Generator,
    k_lengths: list[int],
    pages_per_seq: int,
    page_size: int,
) -> tuple[np.ndarray, int]:
    """(table, num_pages): every sequence's ``pages_per_seq`` slots over a
    shuffled pool of the pages its own length needs, its slots past its own
    pages repeating its last page."""
    own_pages = [-(-length // page_size) for length in k_lengths]
    num_pages = sum(own_pages)
    pool = generator.permutation(num_pages).astype(np.int32)
    table = np.empty((len(k_lengths), pages_per_seq), np.int32)
    start = 0
    for index, count in enumerate(own_pages):
        table[index, :count] = pool[start : start + count]
        table[index, count:] = pool[start + count - 1]
        start += count
    return table, num_pages


def cell_seed(cell: dict) -> int:
    return zlib.crc32(cell["name"].encode()) & 0x7FFFFFFF


def build_inputs(cell: dict, lengths: dict) -> Inputs:
    """q, the filled merged cache, and the ragged metadata of one cell."""
    num_q_heads = cell["num_q_heads"]
    num_kv_heads = cell["num_kv_heads"]
    head_dim = cell["head_dim"]
    page_size = cell["page_size"]
    nseqs = cell["nseqs"]
    q_lengths = list(lengths["q"])
    k_lengths = list(lengths["k"])
    total_q = sum(q_lengths)
    total_k = sum(k_lengths)
    generator = np.random.default_rng(cell_seed(cell))
    q = draw(generator, "bfloat16", num_q_heads, total_q, head_dim)
    k = draw(generator, "bfloat16", total_k, num_kv_heads, head_dim)
    v = draw(generator, "bfloat16", total_k, num_kv_heads, head_dim)
    # Note (david): the table row is ceil(next_pow2(max k) / page_size) slots,
    # as a server sized for that length allocates it.
    pages_per_seq = -(-cell["capacity"] // page_size)
    table, num_pages = page_table(generator, k_lengths, pages_per_seq, page_size)
    token_rows = np.concatenate([
        table[index, np.arange(length) // page_size] * page_size
        + np.arange(length) % page_size
        for index, length in enumerate(k_lengths)
    ])
    merged_heads = 2 * num_kv_heads

    @jax.jit
    def fill(k, v):
        # Note (david): the merged cache interleaves each kv head's K row and
        # V row, [k0, v0, k1, v1, ...].
        rows = jnp.stack([k, v], axis=2).reshape(
            total_k, merged_heads, head_dim
        )
        pool = jnp.zeros(
            (num_pages * page_size, merged_heads, head_dim), jnp.bfloat16
        )
        return (
            pool.at[token_rows]
            .set(rows)
            .reshape(num_pages, page_size, merged_heads, head_dim)
        )

    cache = fill(k, v)
    cu_q_lens = np.zeros(nseqs + 1, np.int32)
    cu_q_lens[1:] = np.cumsum(q_lengths)
    return jax.block_until_ready(
        Inputs(
            q=q,
            cache=cache,
            cu_q_lens=jnp.asarray(cu_q_lens),
            seqused_k=jnp.asarray(np.asarray(k_lengths, np.int32)),
            block_table=jnp.asarray(table),
            q_lengths=q_lengths,
            k_lengths=k_lengths,
        )
    )


def timed_fixed(kernel, state, *, warmup, iters, repeats):
    """time_call's protocol with the warmup / iterations / repeats fixed."""
    start = time.perf_counter()
    out, state = jax.block_until_ready(kernel(state))
    compile_s = time.perf_counter() - start
    for _ in range(max(warmup - 1, 0)):
        out, state = kernel(state)
    jax.block_until_ready((out, state))
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(iters):
            out, state = kernel(state)
        jax.block_until_ready(out)
        samples.append((time.perf_counter() - start) * 1e3 / iters)
    return {
        "compile_s": compile_s,
        "warmup_calls": warmup,
        "iters": iters,
        "samples_ms": samples,
        "median_ms": statistics.median(samples),
    }, out


def timed_plan(kernel, state, args):
    if args.warmup is None and args.iters is None and args.rounds is None:
        return time_call(kernel, state)
    return timed_fixed(
        kernel,
        state,
        warmup=WARMUP_CALLS if args.warmup is None else args.warmup,
        iters=1 if args.iters is None else args.iters,
        repeats=REPEATS if args.rounds is None else args.rounds,
    )


def plan_key(cell: dict, config: tuple[int, int, int, int]) -> str:
    block_q, block_kv, block_q_compute, block_kv_compute = config
    return (
        f"{cell['name']}|bq{block_q}-bkv{block_kv}"
        f"-bqc{block_q_compute}-bkvc{block_kv_compute}"
    )


def config_dict(config: tuple[int, int, int, int]) -> dict[str, int]:
    block_q, block_kv, block_q_compute, block_kv_compute = config
    return {
        "block_q": block_q,
        "block_kv": block_kv,
        "block_q_compute": block_q_compute,
        "block_kv_compute": block_kv_compute,
    }


def run_plan(plan: dict, inputs: Inputs, args: argparse.Namespace) -> dict:
    """Compile (and unless --compile-only, time) one config; never raises."""
    cell = plan["cell"]
    shape = plan["shape"]
    config = tuple(plan["config"])
    record = {
        "key": plan_key(cell, config),
        "cell": cell,
        "shape": shape,
        "config": config_dict(config),
        "lengths": {
            "q": inputs.q_lengths,
            "k": inputs.k_lengths,
        },
        "error": None,
    }
    causal = bool(cell["causal"])
    num_kv_heads = cell["num_kv_heads"]

    def call(cache):
        out = flash_attn_varlen_func(
            inputs.q,
            cache,
            None,
            inputs.cu_q_lens,
            None,
            int(shape["max_seqlen_q"]),
            int(shape["max_seqlen_k"]),
            causal=causal,
            block_table=inputs.block_table,
            seqused_k=inputs.seqused_k,
            nheads_k=num_kv_heads,
            block_sizes=config,
        )
        return out, cache

    kernel = jax.jit(call)
    try:
        if args.compile_only:
            start = time.perf_counter()
            out, _ = jax.block_until_ready(kernel(inputs.cache))
            timing = {
                "compile_s": time.perf_counter() - start,
                "median_ms": None,
                "samples_ms": [],
            }
        else:
            timing, out = timed_plan(kernel, inputs.cache, args)
        finite = bool(np.asarray(jnp.isfinite(out).all()))
        status = "ok" if finite else "check_failed"
    except Exception as error:  # pylint: disable=broad-exception-caught
        record.update(
            status="error",
            finite=None,
            error=f"{type(error).__name__}: {str(error)[:400]}",
        )
        return record
    record.update(timing, status=status, finite=finite)
    return record


def load_plans(path: pathlib.Path) -> tuple[list[dict], dict]:
    payload = json.loads(path.read_text())
    return payload["plans"], payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--plans", type=pathlib.Path, required=True, help="plans.json"
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        required=True,
        help="directory for results.jsonl",
    )
    parser.add_argument(
        "--limit", type=int, help="run at most this many (cell, config) plans"
    )
    parser.add_argument(
        "--compile-only",
        action="store_true",
        help="compile each config once; record compile_s without timing",
    )
    parser.add_argument(
        "--warmup", type=int, help="override time_call's warmup calls"
    )
    parser.add_argument(
        "--iters", type=int, help="override time_call's per-round iterations"
    )
    parser.add_argument(
        "--rounds", type=int, help="override time_call's timed rounds"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # test its conftest does this; JAX also reads the env var on its own.
    cache_dir = os.environ.get("JAX_COMPILATION_CACHE_DIR")
    if cache_dir and jax.config.jax_compilation_cache_dir is None:
        jax.config.update("jax_compilation_cache_dir", cache_dir)

    plans, payload = load_plans(args.plans)
    if args.limit is not None:
        plans = plans[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    results_path = args.out / RESULTS_NAME

    inputs_by_cell: dict[str, object] = {}
    failures = 0
    ran = 0
    for plan in plans:
        cell = plan["cell"]
        config = tuple(plan["config"])
        key = plan_key(cell, config)
        if recorded(results_path, key) and not args.compile_only:
            print(f"{key}: already recorded in {results_path}")
            continue
        if cell["name"] not in inputs_by_cell:
            try:
                lengths = plan.get("lengths") or {
                    "q": cell_lengths(cell)[0],
                    "k": cell_lengths(cell)[1],
                }
                inputs_by_cell[cell["name"]] = build_inputs(cell, lengths)
            except Exception as error:  # pylint: disable=broad-exception-caught
                inputs_by_cell[cell["name"]] = error
        inputs = inputs_by_cell[cell["name"]]
        if isinstance(inputs, Exception):
            record = {
                "key": key,
                "cell": cell,
                "shape": plan["shape"],
                "config": config_dict(config),
                "lengths": plan.get("lengths"),
                "status": "error",
                "finite": None,
                "error": (
                    "input build failed: "
                    f"{type(inputs).__name__}: {str(inputs)[:400]}"
                ),
            }
        else:
            record = run_plan(plan, inputs, args)
        write_record(results_path, record)
        ran += 1
        if record["status"] != "ok":
            failures += 1
        if record["status"] == "error":
            print(
                f"{key}: error: {record.get('error')}",
                file=sys.stderr,
            )
        else:
            median = record.get("median_ms")
            print(
                f"{key}: {record['status']}"
                + (f" median {median:.3f} ms" if median is not None else "")
                + f" compile {record.get('compile_s', 0.0):.2f} s"
                + ("" if record.get("finite", True) else " NON-FINITE")
            )
    ok = ran - failures
    print(
        f"{payload.get('split', '?')}: ran {ran} plans, {ok} ok,"
        f" {failures} non-ok -> {results_path}"
    )
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
