#!/usr/bin/env python3
"""Time or compile a dense-forward plan on this machine.

The script imports this repository's benchmark harness and kernel, not the
heuristic tool. Run it on the machine that has the TPU.

  python3 fwd_local_runner.py --plan plan.json --out out --warmup 3 --iters 5 --rounds 5

Compile each config once:

  python3 fwd_local_runner.py --plan plan.json --out out --compile-only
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
    parser.add_argument(
        "--compile-only",
        action="store_true",
        help="compile each config once and write a smoke-shaped record",
    )
    return parser.parse_args(argv)


def classify(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}".lower()
    if "oom" in text or "out of memory" in text or "resource exhausted" in text:
        return "oom"
    return "error"


def main(argv=None) -> int:
    import jax

    from benchmarks.softmax_attention.distill_fwd_block_heuristic import (
        Config,
        Shape,
        build_step,
        make_qkv,
        measure,
    )

    args = parse_args(argv)
    plans = json.loads(args.plan.read_text())["plans"]
    args.out.mkdir(parents=True, exist_ok=True)
    by_cell: dict[str, list[dict]] = {}

    for index, plan in enumerate(plans, 1):
        shape_dict, config_list = plan["shape"], plan["config"]
        record = {
            "cell": plan["cell"],
            "config": config_list,
            "shape": shape_dict,
            "status": "ok",
            "median_ms": None,
            "samples_ms": [],
            "compile_s": None,
            "repeat": int(plan.get("repeat", 0)),
            "error": "",
            "kind": "compile" if args.compile_only else "measure",
        }
        try:
            shape = Shape(**shape_dict)
            config = (
                Config(**config_list)
                if isinstance(config_list, dict)
                else Config(*config_list)
            )
            if args.compile_only:
                step, fresh = build_step(shape, config, make_qkv(shape))
                out, _ = step(fresh())
                jax.block_until_ready(out)
            else:
                result = measure(shape, config)
                record["median_ms"] = float(result["median_ms"])
                record["samples_ms"] = [
                    float(x) for x in result.get("samples_ms", [])
                ]
                record["compile_s"] = (
                    float(result["compile_s"])
                    if result.get("compile_s") is not None else None
                )
        except Exception as exc:  # noqa: BLE001 - a failed build is data
            record["status"] = classify(exc)
            record["error"] = f"{type(exc).__name__}: {exc}"[:200]
        by_cell.setdefault(plan["cell"], []).append(record)
        print(
            f"{'compile' if args.compile_only else 'measure'} "
            f"[{index}/{len(plans)}] {record['cell']} {config_list} "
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
