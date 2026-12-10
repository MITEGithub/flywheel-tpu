"""Round-robin timing for ragged dense-forward plans (one cell at a time).

The sequential per-plan sweep compares configs under different machine states;
on v6e the same config can differ by 10-30% minutes apart. This script builds
one cell's operands and all its kernels, then measures every config once per
round and interleaves the rounds, so within-cell comparisons see a shared
machine state.

Usage on the TPU host:

    cd ~/flywheel-fwd-heuristic && PYTHONPATH=. ~/venv-flywheel-tpu/bin/python \
        benchmarks/softmax_attention/measure_fwd_varlen_roundrobin.py \
        --plan results/fwd_varlen/agentG_rr_plan.json \
        --out /tmp/fwd_varlen/round6_rr --rounds 5

One jsonl per plan, with `round_medians_ms` and the median over rounds.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from measure_fwd_varlen import (
    _event,
    _write_event,
    load_plans,
    make_inputs,
    validate_plan,
)


def build_call(shape, config):
    import jax

    from benchmarks.common.timing import time_call
    from flywheel_tpu.softmax_attention.config import (
        BlockSizes,
        QKVLayout,
        next_pow2,
    )
    from flywheel_tpu.softmax_attention.dispatch import make_flash_attn_mha
    from flywheel_tpu.softmax_attention.variant import Variant

    lengths = shape["lengths"]
    max_seqlen = max(lengths)
    bucket = min(
        -(-sum(lengths) // 128) * 128, next_pow2(max_seqlen)
    )
    kernel = make_flash_attn_mha(
        shape["num_heads"],
        -(-sum(lengths) // 128) * 128,
        -(-sum(lengths) // 128) * 128,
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
    return jax.jit(kernel), time_call


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()

    import jax
    import jax.numpy as jnp

    plans = load_plans(args.plan)
    args.out.mkdir(parents=True, exist_ok=True)
    device = jax.devices()[0].device_kind
    print(f"device: {device}  rounds={args.rounds}")

    cells: dict[str, list[dict]] = {}
    for plan in plans:
        errors = validate_plan(plan)
        if errors:
            print(f"[skip] {plan.get('cell')}: {errors[0]}")
            continue
        cell = plan["cell"].rsplit("-b", 1)[0]
        cells.setdefault(cell, []).append(plan)

    failures = 0
    for cell, cell_plans in cells.items():
        shape = cell_plans[0]["shape"]
        for plan in cell_plans[1:]:
            if plan["shape"] != shape:
                raise SystemExit(
                    f"cell {cell} mixes different shapes; split the plan"
                )
        operands, _padded = make_inputs(shape, jnp.bfloat16)
        q, k, v, cu_q, cu_k = operands
        builds = []
        for plan in cell_plans:
            try:
                call, time_call = build_call(shape, plan["config"])
                builds.append((plan, call, time_call))
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"[error] {plan['cell']}: {type(exc).__name__}: {exc}")

        # Compile once per config before the rounds.
        for plan, call, _ in builds:
            step = lambda state, call=call: (call(q, k, v, cu_q, cu_k), state)
            jax.block_until_ready(step(0)[0])

        samples: dict[str, list[float]] = {p["cell"]: [] for p, _, _ in builds}
        for round_index in range(args.rounds):
            for plan, call, time_call in builds:
                step = lambda state, call=call: (
                    call(q, k, v, cu_q, cu_k), state
                )
                try:
                    timing, _ = time_call(step, 0)
                    samples[plan["cell"]].append(timing["median_ms"])
                except Exception as exc:  # noqa: BLE001
                    failures += 1
                    print(
                        f"[error] {plan['cell']} round {round_index}: "
                        f"{type(exc).__name__}: {exc}"
                    )
            print(f"[round] {cell} {round_index + 1}/{args.rounds}")

        for plan, _, _ in builds:
            values = samples[plan["cell"]]
            path = args.out / f"{plan['cell']}.jsonl"
            if not values:
                _write_event(
                    path,
                    _event("error", plan, "error", error="no samples"),
                )
                continue
            _write_event(
                path,
                _event(
                    "timing",
                    plan,
                    "ok",
                    median_ms=statistics.median(values),
                    round_medians_ms=values,
                    num_tokens=sum(shape["lengths"]),
                    device=device,
                    dtype="bfloat16",
                    rounds=args.rounds,
                ),
            )
            print(
                f"[ok] {plan['cell']}: median {statistics.median(values):.3f} "
                f"ms rounds {[round(x, 3) for x in values]}"
            )

    print(f"done: {len(plans) - failures}/{len(plans)} plans")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
