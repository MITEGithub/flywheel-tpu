#!/usr/bin/env python3
"""Round-robin held-out measurement for contiguous KV-cache decode.

The v6e shows minute-scale throughput drift: the same (cell, config,
workload) measured twice minutes apart can differ by 10-30%, while the five
samples inside one measurement are tight. A sweep that finishes config A
before starting config B therefore compares them under different machine
states, and regret below ~2% is unmeasurable.

This script removes that source of error. For one cell it draws the cache
buffers once (the buffers depend on the cell, not the config), compiles every
legal config against them, then measures all (config, workload) pairs in
rounds: every round visits every pair once, so a drift between rounds moves
all configs together. Each config's median over all samples is its cost.

Output rows keep the v2 sweep schema (cell, config, workload, median_ms,
samples_ms, compile_s), plus round_medians, so `score` reads them unchanged.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
import time

from benchmarks.softmax_attention.calibrate_contiguous_kvcache_decode import (
    Cell,
    Config,
    Harness,
    cells_from_spec,
    read_jsonl,
    stateful_step,
)
from benchmarks.softmax_attention.calibrate_contiguous_kvcache_decode_v2 import (
    ACCEPTANCE_WORKLOAD,
    HELDOUT_CELLS,
    lattice,
    cell_cases,
)
from benchmarks.common.timing import time_call


def _call_builder(cell: Cell, config: Config):
    """The kernel call closure for one config, as in Harness.build."""
    import jax
    import jax.numpy as jnp

    from flywheel_tpu.softmax_attention.kernels.decode import (
        flash_attn_kvcache_pallas,
    )
    from flywheel_tpu.softmax_attention.variant import Variant, fused_q_scale

    variant = Variant(
        softmax_scale=float(1.0 / math.sqrt(cell.head_dim)),
        causal=True,
        window_size=(-1, -1),
        has_kv_scales=True,
    )
    scale = fused_q_scale(1.0 / math.sqrt(cell.head_dim), 0.0)
    kernel_config = (config.block, config.compute, config.stages, 1)

    def call(
        k_cache,
        v_cache,
        q_scaled,
        k_new,
        v_new,
        cache_seqlens,
        cache_batch_idx,
    ):
        out, k_out, v_out = flash_attn_kvcache_pallas(
            q_scaled,
            k_cache,
            v_cache,
            k_new,
            v_new,
            cache_seqlens,
            cache_batch_idx,
            has_new=True,
            variant=variant,
            interpret=False,
            kv_config=kernel_config,
            block_table=None,
            num_active=jnp.full((1,), cell.batch, jnp.int32),
            merged_cache=False,
            nheads_k=None,
            v_scale=jnp.float32(1.0),
            sinks=None,
        )
        return out, (k_out, v_out)

    return jax.jit(call, donate_argnums=(0, 1)), scale


def measure_cell(cell: Cell, rounds: int) -> list[dict]:
    import jax
    import jax.numpy as jnp

    harness = Harness()
    cases = list(cell_cases(cell))
    configs = list(lattice(cell))

    # Buffers depend only on the cell; one set is reused by every config.
    k_cache = harness.draw(
        (cell.batch, cell.capacity, cell.heads_k, cell.head_dim), 1
    )
    v_cache = harness.draw(
        (cell.batch, cell.capacity, cell.heads_k, cell.head_dim), 2
    )
    k_new = harness.draw((cell.batch, cell.heads_k, cell.head_dim), 4)
    v_new = harness.draw((cell.batch, cell.heads_k, cell.head_dim), 5)
    q = harness.draw((cell.batch, cell.heads, cell.head_dim), 3)
    idx = jnp.arange(cell.batch, dtype=jnp.int32)

    compiled = {}
    compile_s = {}
    for config in configs:
        jit_fn, qscale = _call_builder(cell, config)
        q_scaled = (q.astype(jnp.float32) * qscale).astype(q.dtype)
        operands = lambda lengths, qs=q_scaled: (
            qs,
            k_new,
            v_new,
            jnp.asarray(lengths, jnp.int32) - 1,
            idx,
        )
        start = time.perf_counter()
        compiled[config.key] = (
            jit_fn.lower(
                k_cache, v_cache, *operands(cases[0][2])
            ).compile(),
            operands,
        )
        compile_s[config.key] = time.perf_counter() - start
        print(
            f"{cell.name} compiled {config.key} in {compile_s[config.key]:.1f}s",
            flush=True,
        )

    box = {"state": (k_cache, v_cache)}
    # Warm every config once so its write-back position settles.
    for config in configs:
        fn, operands = compiled[config.key]
        out, new_state = fn(*box["state"], *operands(cases[0][2]))
        jax.block_until_ready(out)
        box["state"] = new_state

    samples = {}
    round_medians = {}
    for round_index in range(rounds):
        for config in configs:
            fn, operands = compiled[config.key]
            for pattern, sc, lengths in cases:
                if f"{pattern}@{sc}" != ACCEPTANCE_WORKLOAD and round_index:
                    continue
                key = (config.key, f"{pattern}@{sc}")
                step = stateful_step(fn, operands(lengths), box)
                timing, _ = time_call(step, box["state"])
                samples.setdefault(key, []).extend(timing["samples_ms"])
                round_medians.setdefault(key, []).append(timing["median_ms"])
        print(f"{cell.name} round {round_index + 1}/{rounds} done", flush=True)

    records = []
    for config in configs:
        for pattern, sc, lengths in cases:
            key = (config.key, f"{pattern}@{sc}")
            values = samples[key]
            records.append({
                "schedule": "contiguous",
                "cell": cell.name,
                "hq": cell.heads,
                "hk": cell.heads_k,
                "head_dim": cell.head_dim,
                "batch": cell.batch,
                "capacity": cell.capacity,
                "config": list(config.key),
                "key": f"{cell.name}|{pattern}@{sc}|"
                       f"{config.block}:{config.compute}:{config.stages}",
                "pattern": pattern,
                "scale": sc,
                "workload": f"{pattern}@{sc}",
                "lengths_vector": list(lengths),
                "status": "ok",
                "median_ms": statistics.median(values),
                "samples_ms": values,
                "round_medians": round_medians[key],
                "compile_s": compile_s[config.key],
                "rounds": rounds,
            })
    jax.clear_caches()
    return records


def sweep(args) -> None:
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.group}.jsonl"
    done = read_jsonl(path)
    cells = cells_from_spec(
        HELDOUT_CELLS if args.group == "heldout" else None
    ) if args.group == "heldout" else None
    if cells is None:
        raise SystemExit("only the heldout group is supported")
    if args.cells:
        wanted = set(args.cells.split(","))
        cells = tuple(cell for cell in cells if cell.name in wanted)
    for cell in cells:
        expected = len(lattice(cell)) * len(cell_cases(cell))
        have = sum(
            1 for record in done.values() if record.get("cell") == cell.name
        )
        if have >= expected:
            print(f"{cell.name} already complete ({have})", flush=True)
            continue
        records = measure_cell(cell, args.rounds)
        for record in records:
            with path.open("a", encoding="utf-8") as sink:
                sink.write(json.dumps(record) + "\n")
        print(f"{cell.name} wrote {len(records)} records", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("sweep")
    p.add_argument("--group", choices=("heldout",), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--cells", default="")
    p.set_defaults(func=sweep)
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
