"""Tune the flywheel GDN / KDA fused prefill kernel's tile and math chunk.

One cell is one packed-prefill shape (op, heads, head dims, kernel size,
num_seqs, tokens per sequence, dtype) built by the same input constructor as
bench_gdn_fwd.py / bench_kda_fwd.py. For each cell the candidates are
(mixed_tile_size, compute_chunk_size) pairs; the wrapper caps
mixed_tile_size at round_up(num_tokens, compute_chunk_size) and passes both
to the kernel as jax.jit static arguments, so every distinct actual config
gets its own trace and executable (no __wrapped__ hack is needed, unlike the
MLA tuner whose kernel jitted on shapes alone).

Protocol mirrors tune_mla_blocks.py:
  * screening: one compile call, then short rounds (target --max-screen-s per
    round, --max-screen-repeats rounds, median), deduplicated by the actual
    (tile, chunk) the wrapper built;
  * finalists: the --top fastest screening candidates plus the package
    default (128, 64) are re-measured with the benchmark's full protocol
    (3 warmup calls, 0.5 s rounds, 5 repeats, median);
  * the GDN cell also times the vendored gdn_v3 baseline at its benchmark
    tile (64) with the same full protocol.

Every candidate and finalist is written to <out>/<cell>.jsonl as it is
measured; one summary per cell goes to <out>/summary.jsonl, so a killed run
resumes by skipping cells whose summary is ok. The tune table is never
modified.

Usage, on the TPU:
  PYTHONPATH=. ~/venv-flywheel-tpu/bin/python \
      benchmarks/linear_attention/tune_gdn_blocks.py \
      --cells benchmarks/linear_attention/results/gdn_tune_20261118/cells.jsonl \
      --out benchmarks/linear_attention/results/gdn_tune_20261118
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
import sys
import time
import traceback

DEVICE = "TPU v6"
REPO = pathlib.Path(__file__).resolve().parents[2]
BASELINE_DIR = REPO / "benchmarks" / "linear_attention" / "baseline_kernel"
SUBLANE = 16
BLOCKS_PER_LEVEL = 4
F32_BYTES = 4
BF16_BYTES = 2


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=pathlib.Path, default=None)
    parser.add_argument(
        "--out", type=pathlib.Path,
        default=pathlib.Path("benchmarks/linear_attention/results/linear_tune"),
    )
    parser.add_argument(
        "--op", choices=("gdn", "kda"), default=None,
        help="override the cells' op field (all cells must agree when set).",
    )
    parser.add_argument(
        "--pairs",
        default="64:32,128:32,256:32,64:64,128:64,256:64,512:64,1024:64,"
        "128:128,256:128,512:128,1024:128,256:256,512:256,1024:256",
        help="comma-separated mixed_tile_size:compute_chunk_size candidates.",
    )
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-screen-s", type=float, default=0.25)
    parser.add_argument("--max-screen-repeats", type=int, default=3)
    parser.add_argument(
        "--v3-tile", type=int, default=64,
        help="gdn_v3 baseline mixed_tile_size (benchmark default 64).",
    )
    parser.add_argument(
        "--no-baseline", action="store_true", help="skip the gdn_v3 baseline."
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def round_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


def chunk_allowed(chunk: int, kernel_size: int) -> bool:
    """The wrapper's launch checks (see launch_fused_conv1d_gdn)."""
    if chunk <= 0 or chunk % SUBLANE or chunk <= kernel_size - 1:
        return False
    block = SUBLANE * BLOCKS_PER_LEVEL
    while block < chunk:
        if chunk % block:
            return False
        block *= BLOCKS_PER_LEVEL
    return True


def parse_pairs(text: str):
    pairs = []
    for item in text.split(","):
        tile, chunk = item.split(":")
        pairs.append((int(tile), int(chunk)))
    return pairs


def dtype_tag(dtype: str) -> str:
    return {"bfloat16": "bf16", "float32": "f32", "float8_e4m3fn": "fp8"}.get(
        dtype, dtype
    )


def cell_key(row) -> str:
    return (
        f"{row['op']}-kq{row['n_kq']}v{row['n_v']}"
        f"-d{row['d_k']}x{row['d_v']}-k{row['kernel_size']}"
        f"-n{row['nseqs']}-s{row['seq']}-{dtype_tag(row['dtype'])}"
    )


def actual_config(row, tile: int, chunk: int):
    """What launch_fused_conv1d_* actually builds: the tile is capped at
    round_up(num_tokens, compute_chunk_size)."""
    num_tokens = row["nseqs"] * row["seq"]
    return min(tile, round_up(num_tokens, chunk)), chunk


def max_tile_for(row, chunk):
    """Observed v6e CompileTimeScopedVmemOom ceiling.

    The smoke pass and the first coarse cells measured:
      * n_v=16, dim 6144: tile 1024 at chunk 64, 512 at chunk 128/256;
      * 16 kq / 32 v (dim 8192): tile 512 at chunk 64 compiles, but 512:128
        OOMs, so chunk 128 caps at 256;
      * 32 kq / 32 v (dim 12288): 512:64 OOMs, 256 compiles;
      * n_v=64 (dim 12288-16384): tile 256 OOMs even at chunk 64.
    Staying under these avoids multi-minute OOM compiles.
    """
    n_v = row["n_v"]
    dim = row["n_kq"] * row["d_k"] * 2 + n_v * row["d_v"]
    if n_v >= 64:
        return 128
    if dim >= 12288:
        return 256 if chunk <= 64 else 128
    if dim >= 8192:
        return 512 if chunk <= 64 else 256
    return 1024 if chunk <= 64 else 512


def kda_vmem_ok(row, tile, chunk):
    """The KDA heuristic's measured PER_SEQ VMEM ceiling for one config."""
    from flywheel_tpu.linear_attention import kda_block_heuristic as kda

    dim = row["n_kq"] * row["d_k"] * 2 + row["n_v"] * row["d_v"]
    return tile <= kda.vmem_tile_cap(
        dim=dim, n_v=row["n_v"], chunk=chunk
    )


def candidate_pairs(row, pairs, max_tile=None, op=None):
    seen = set()
    out = []
    for tile, chunk in pairs:
        if not chunk_allowed(chunk, row["kernel_size"]):
            continue
        if tile <= 0 or tile % chunk:
            continue
        actual = actual_config(row, tile, chunk)
        if op == "kda":
            # Note (david): the KDA lattice is set by the kernel's own VMEM
            # scratch layout, not by a measured ceiling.
            if not kda_vmem_ok(row, actual[0], actual[1]):
                continue
        else:
            cap = max_tile_for(row, chunk) if max_tile is None else max_tile
            if actual[0] > cap:
                continue
        if actual in seen:
            continue
        seen.add(actual)
        out.append(actual)
    return out


def load_cells(path, op_override):
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if op_override:
            row["op"] = op_override
        row.setdefault("dtype", "bfloat16")
        row.setdefault("d_k", 128)
        row.setdefault("d_v", 128)
        rows.append(row)
    ops = {row["op"] for row in rows}
    if len(ops) != 1:
        raise SystemExit(f"cells mix ops: {sorted(ops)}; pass --op")
    return rows


class Tuner:
    def __init__(self, args, op):
        import jax

        self.jax = jax
        self.args = args
        self.op = op
        if str(BASELINE_DIR) not in sys.path:
            sys.path.insert(0, str(BASELINE_DIR))
        if op == "gdn":
            import benchmarks.linear_attention.benchmark.bench_gdn_fwd as bench
            import flywheel_tpu.linear_attention.gdn.wrapper as wrapper

            self.bench = bench
            self.wrapper = wrapper
            self.kernel = wrapper.fused_conv1d_gdn
            self.activation_key = "a"
            self.activation_arg = "a"
        else:
            import benchmarks.linear_attention.benchmark.bench_kda_fwd as bench
            import flywheel_tpu.linear_attention.kda.wrapper as wrapper

            self.bench = bench
            self.wrapper = wrapper
            self.kernel = wrapper.fused_conv1d_kda
            self.activation_key = "g"
            self.activation_arg = "g"
        self.v3 = None
        if op == "gdn" and not args.no_baseline:
            import gdn_v3.wrapper as v3

            self.v3 = v3
        self.hbm = jax.devices()[0].memory_stats().get("bytes_limit")

    def make_inputs(self, row):
        import jax.numpy as jnp

        num_tokens = row["nseqs"] * row["seq"]
        if self.op == "kda":
            # Note (david): KDA's fused entry takes the packed [tokens, dim]
            # qkv layout and returns (fixed inputs, zero conv/recurrent state);
            # bench_kda_fwd.make_inputs builds the older unpacked tensors.
            return self.bench.make_fused_inputs(
                self.jax.random.PRNGKey(0),
                num_tokens,
                row["n_kq"],
                row["n_v"],
                row["d_k"],
                row["d_v"],
                row["kernel_size"],
                row["nseqs"],
                jnp.dtype(row["dtype"]),
            )
        return self.bench.make_inputs(
            self.jax.random.PRNGKey(0),
            num_tokens,
            row["n_kq"],
            row["n_v"],
            row["d_k"],
            row["d_v"],
            row["kernel_size"],
            row["nseqs"],
            jnp.dtype(row["dtype"]),
        )

    def make_step(self, row, fixed, tile, chunk):
        qkv = fixed["qkv"]
        b = fixed["b"]
        act = fixed[self.activation_key]
        conv_weight = fixed["conv_weight"]
        conv_bias = fixed["conv_bias"]
        a_log = fixed["a_log"]
        dt_bias = fixed["dt_bias"]
        query_start_loc = fixed["query_start_loc"]
        state_indices = fixed["state_indices"]
        distribution = fixed["distribution"]
        seq_lens = fixed["seq_lens"]
        read_state_indices = fixed["read_state_indices"]
        kernel = self.kernel
        kwargs = dict(
            n_kq=row["n_kq"],
            n_v=row["n_v"],
            d_k=row["d_k"],
            d_v=row["d_v"],
            kernel_size=row["kernel_size"],
            mixed_tile_size=tile,
            compute_chunk_size=chunk,
        )

        def step(conv_state, recurrent_state):
            return kernel(
                qkv, b, act, conv_state, recurrent_state, conv_weight,
                conv_bias, a_log, dt_bias, query_start_loc, state_indices,
                distribution, seq_lens, read_state_indices, **kwargs,
            )

        return step

    def make_v3_step(self, row, fixed, tile):
        kernel = self.v3.fused_conv1d_gdn

        def step(conv_state, recurrent_state):
            return kernel(
                fixed["qkv"], fixed["b"], fixed["a"], conv_state,
                recurrent_state, fixed["conv_weight"], fixed["conv_bias"],
                fixed["a_log"], fixed["dt_bias"],
                fixed["query_start_loc"], fixed["state_indices"],
                fixed["distribution"], fixed["seq_lens"],
                fixed["read_state_indices"],
                n_kq=row["n_kq"], n_v=row["n_v"], d_k=row["d_k"],
                d_v=row["d_v"], kernel_size=row["kernel_size"],
                mixed_tile_size=tile,
            )

        return step

    def screen(self, step, zero_state):
        jax = self.jax
        import jax.numpy as jnp

        def fresh():
            return tuple(jnp.zeros_like(s) for s in zero_state)

        start = time.perf_counter()
        out = jax.block_until_ready(step(*fresh()))
        compile_s = time.perf_counter() - start
        state = fresh()
        start = time.perf_counter()
        out = jax.block_until_ready(step(*state))
        one_call_s = time.perf_counter() - start
        if one_call_s >= 5.0:
            iters, repeats, warmup = 1, 2, 0
        else:
            iters = max(1, math.ceil(self.args.max_screen_s / one_call_s))
            repeats, warmup = self.args.max_screen_repeats, 1
        state = fresh()
        for _ in range(warmup):
            state, out = step(*state)
        jax.block_until_ready((state, out))
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            for _ in range(iters):
                state, out = step(*state)
            jax.block_until_ready(out)
            samples.append((time.perf_counter() - start) * 1e3 / iters)
        return statistics.median(samples), compile_s, iters

    def full(self, step, zero_state):
        """The benchmark's time_stateful protocol, returning median ms."""
        from benchmarks.common.timing import (
            MIN_ROUND_S, REPEATS, WARMUP_CALLS, time_stateful,
        )
        import jax.numpy as jnp

        def fresh():
            return tuple(jnp.zeros_like(s) for s in zero_state)

        state = fresh()
        start = time.perf_counter()
        out = step(*state)
        self.jax.block_until_ready(out)
        one_call_s = time.perf_counter() - start
        iters = max(1, math.ceil(MIN_ROUND_S / one_call_s))
        median, _ = time_stateful(
            step, fresh(), WARMUP_CALLS, iters, REPEATS
        )
        return median, iters

    def run_cell(self, row, index, total, pairs):
        import jax.numpy as jnp

        key = cell_key(row)
        self.args.out.mkdir(parents=True, exist_ok=True)
        cell_path = self.args.out / (key + ".jsonl")
        rows = []

        def write(record):
            rows.append(record)
            with cell_path.open("a") as handle:
                handle.write(json.dumps(record) + "\n")

        # Restart a partially measured cell from scratch.
        if cell_path.exists():
            cell_path.unlink()
        num_tokens = row["nseqs"] * row["seq"]
        dim = row["n_kq"] * row["d_k"] * 2 + row["n_v"] * row["d_v"]
        qkv_bytes = num_tokens * dim * BF16_BYTES
        out_bytes = num_tokens * row["n_v"] * row["d_v"] * BF16_BYTES
        recurrent_bytes = (
            (row["nseqs"] + 1) * row["n_v"] * row["d_k"] * row["d_v"]
            * F32_BYTES
        )
        if self.hbm and qkv_bytes + out_bytes + 3 * recurrent_bytes > (
            0.6 * self.hbm
        ):
            summary = {
                "kind": "summary",
                "cell": key,
                "op": self.op,
                "cell_row": row,
                "status": "skipped_hbm",
                "qkv_gib": round(qkv_bytes / 2**30, 2),
            }
            write(summary)
            print(f"[{index}/{total}] {key}: skipped, inputs too large",
                  flush=True)
            return summary

        start_cell = time.perf_counter()
        try:
            fixed, zero_state = self.make_inputs(row)
        except Exception as error:  # pylint: disable=broad-except
            summary = {
                "kind": "summary", "cell": key, "op": self.op,
                "cell_row": row, "status": "input_error",
                "error": f"{type(error).__name__}: {error}"[:300],
            }
            write(summary)
            print(f"[{index}/{total}] {key}: input error {error}", flush=True)
            return summary

        measured = {}
        total_compile = 0.0
        for tile, chunk in candidate_pairs(row, pairs, op=self.op):
            actual = actual_config(row, tile, chunk)
            step = self.make_step(row, fixed, *actual)
            try:
                ms, compile_s, iters = self.screen(step, zero_state)
            except Exception as error:  # pylint: disable=broad-except
                write({
                    "kind": "candidate", "cell": key, "op": self.op,
                    "tile": actual[0], "chunk": actual[1],
                    "status": "run_error",
                    "error": f"{type(error).__name__}: {error}"[:300],
                })
                continue
            total_compile += compile_s
            measured[actual] = (ms, compile_s, step, iters)
            write({
                "kind": "candidate", "cell": key, "op": self.op,
                "tile": actual[0], "chunk": actual[1],
                "median_ms": ms, "compile_s": compile_s, "screen_iters": iters,
                "status": "ok",
            })

        if not measured:
            summary = {
                "kind": "summary", "cell": key, "op": self.op,
                "cell_row": row, "status": "no_candidate",
                "compile_s": round(total_compile, 2),
            }
            write(summary)
            print(f"[{index}/{total}] {key}: no candidate", flush=True)
            return summary

        ranked = sorted(measured, key=lambda config: measured[config][0])
        finalists = list(ranked[: self.args.top])
        default = actual_config(row, 128, 64)
        if default in measured and default not in finalists:
            finalists.append(default)
        final = {}
        for config in finalists:
            _, _, step, _ = measured[config]
            try:
                ms, iters = self.full(step, zero_state)
            except Exception as error:  # pylint: disable=broad-except
                write({
                    "kind": "finalist", "cell": key, "op": self.op,
                    "tile": config[0], "chunk": config[1],
                    "status": "run_error",
                    "error": f"{type(error).__name__}: {error}"[:300],
                })
                continue
            final[config] = ms
            write({
                "kind": "finalist", "cell": key, "op": self.op,
                "tile": config[0], "chunk": config[1],
                "median_ms": ms, "full_iters": iters,
                "default": config == default, "status": "ok",
            })
        if not final:
            summary = {
                "kind": "summary", "cell": key, "op": self.op,
                "cell_row": row, "status": "no_finalist",
                "compile_s": round(total_compile, 2),
            }
            write(summary)
            return summary

        best = min(final, key=final.get)
        ordered = sorted(final, key=final.get)
        second = ordered[1] if len(ordered) > 1 else None
        default_ms = final.get(default)

        baseline_ms = None
        baseline_compile = None
        if self.v3 is not None:
            v3_step = self.make_v3_step(row, fixed, self.args.v3_tile)
            try:
                start = time.perf_counter()
                out = self.jax.block_until_ready(
                    v3_step(*tuple(jnp.zeros_like(s) for s in zero_state))
                )
                baseline_compile = time.perf_counter() - start
                baseline_ms, _ = self.full(v3_step, zero_state)
            except Exception as error:  # pylint: disable=broad-except
                write({
                    "kind": "baseline", "cell": key, "op": self.op,
                    "pkg": "gdn_v3", "tile": self.args.v3_tile,
                    "status": "run_error",
                    "error": f"{type(error).__name__}: {error}"[:300],
                })
            else:
                write({
                    "kind": "baseline", "cell": key, "op": self.op,
                    "pkg": "gdn_v3", "tile": self.args.v3_tile,
                    "median_ms": baseline_ms, "compile_s": baseline_compile,
                    "status": "ok",
                })

        summary = {
            "kind": "summary",
            "cell": key,
            "op": self.op,
            "cell_row": row,
            "num_tokens": num_tokens,
            "best_actual": list(best),
            "best_ms": final[best],
            "second_actual": None if second is None else list(second),
            "second_ms": None if second is None else final[second],
            "margin": None
            if second is None
            else round(final[second] / final[best] - 1, 6),
            "default_actual": list(default),
            "default_ms": default_ms,
            "speedup_vs_default": None
            if default_ms is None
            else round(default_ms / final[best], 4),
            "baseline_pkg": None if self.v3 is None else "gdn_v3",
            "baseline_tile": None if self.v3 is None else self.args.v3_tile,
            "baseline_ms": baseline_ms,
            "speedup_vs_baseline": None
            if not baseline_ms
            else round(baseline_ms / final[best], 4),
            "tested": len(measured),
            "errors": sum(
                1 for record in rows
                if record["kind"] == "candidate"
                and record["status"] != "ok"
            ),
            "compile_s": round(
                total_compile + (baseline_compile or 0.0), 2
            ),
            "elapsed_s": round(time.perf_counter() - start_cell, 2),
            "status": "ok",
        }
        write(summary)
        print(
            f"[{index}/{total}] {key}: best {best} ({final[best]:.4f} ms) "
            f"default {default} ({default_ms}) v3 ({baseline_ms}) "
            f"tested {len(measured)} margin "
            f"{summary['margin']} compile {summary['compile_s']}s",
            flush=True,
        )
        return summary


def row_pairs(row, pairs):
    if isinstance(row.get("pairs"), list) and row["pairs"]:
        return [(int(tile), int(chunk)) for tile, chunk in row["pairs"]]
    return pairs


def main(argv=None):
    args = parse_args(argv)
    if args.cells is None:
        raise SystemExit("--cells is required to run the tuner")
    rows = load_cells(args.cells, args.op)
    pairs = parse_pairs(args.pairs)
    op = rows[0]["op"] if rows else (args.op or "gdn")
    if args.dry_run:
        from collections import Counter

        counts = Counter()
        for row in rows:
            counts[len(candidate_pairs(
                row, row_pairs(row, pairs)
            ))] += 1
        print(f"{len(rows)} cells, op={op}, candidates per cell: {dict(counts)}")
        for row in rows[:5]:
            print(cell_key(row), candidate_pairs(
                row, row_pairs(row, pairs)
            ))
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    done = set()
    summary_path = args.out / "summary.jsonl"
    if not args.force and summary_path.exists():
        for line in summary_path.read_text().splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("kind") == "summary" and record.get("status") in (
                "ok", "skipped_hbm"
            ):
                done.add(record["cell"])
    tuner = Tuner(args, op)
    ran = 0
    try:
        for index, row in enumerate(rows, 1):
            key = cell_key(row)
            if key in done:
                print(f"[{index}/{len(rows)}] {key}: already done", flush=True)
                continue
            if args.limit is not None and ran >= args.limit:
                break
            try:
                summary = tuner.run_cell(
                    row, index, len(rows), row_pairs(row, pairs)
                )
            except Exception:  # pylint: disable=broad-except
                print(f"[{index}/{len(rows)}] {key}: CRASH", flush=True)
                traceback.print_exc()
                summary = {
                    "kind": "summary", "cell": key, "op": op,
                    "cell_row": row, "status": "error",
                    "error": traceback.format_exc()[-1000:],
                }
            with summary_path.open("a") as handle:
                handle.write(json.dumps(summary) + "\n")
            ran += 1
            # Per-cell compiles are not reused by the next shape; drop them so
            # host memory and the jit caches stay bounded.
            if summary.get("status") == "ok":
                tuner.jax.clear_caches()
    finally:
        tuner.jax.clear_caches()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
