"""Smoke the KDA prefill block heuristic against an explicit pick.

For each shape it builds fresh fused inputs, then times `fused_conv1d_kda`
three ways with the benchmark's full protocol:

  heuristic   the pick of choose_kda_block_config, passed as knobs;
  explicit    the same pick passed by hand (must match within noise);
  default     the kernel's fallback (128, 64).

The wrapper now resolves the heuristic itself for plain prefill, so leaving the
knobs unset (mixed_tile_size=compute_chunk_size=None) is the heuristic path on
TPU v6 bf16. Here the heuristic and explicit arms still pass their picks
explicitly, and `explicit` is the independent check that the chooser's numbers
launch the same executable.

Each timed config gets fresh inputs (the wrapper donates its buffers), and the
state handed back by the compile-triggering call is chained into the timed
call.

Run on the TPU:
  PYTHONPATH=. ~/venv-flywheel-tpu/bin/python \
      benchmarks/linear_attention/smoke_kda_heuristic.py --limit 2
"""

import argparse
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
BENCH = REPO / "benchmarks/linear_attention/benchmark"
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

SHAPES = (
    dict(name="kq16v32-s8192",
         n_kq=16, n_v=32, d_k=128, d_v=128, kernel_size=4, nseqs=1, seq=8192),
    dict(name="kq8v16-s32768",
         n_kq=8, n_v=16, d_k=128, d_v=128, kernel_size=4, nseqs=1, seq=32768),
    dict(name="kq32v64-s4096",
         n_kq=32, n_v=64, d_k=128, d_v=128, kernel_size=4, nseqs=1, seq=4096),
    dict(name="kq16v16-n8-s4096",
         n_kq=16, n_v=16, d_k=128, d_v=128, kernel_size=4, nseqs=8, seq=4096),
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument(
        "--shapes",
        default="all",
        help="comma-separated shape names or indices (default: all).",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="keep at most this many shapes."
    )
    return parser.parse_args(argv)


def selected_shapes(args):
    if args.shapes == "all":
        shapes = list(SHAPES)
    else:
        shapes = []
        for token in args.shapes.split(","):
            token = token.strip()
            match = next(
                (s for s in SHAPES if token == s["name"]), None
            )
            if match is None and token.isdigit():
                index = int(token)
                if 0 <= index < len(SHAPES):
                    match = SHAPES[index]
            if match is None:
                raise SystemExit(f"unknown shape {token!r}")
            shapes.append(match)
    if args.limit is not None:
        shapes = shapes[: args.limit]
    return shapes


def main(argv=None):
    import jax
    import jax.numpy as jnp

    import bench_kda_fwd as bench
    from benchmarks.common.timing import time_stateful
    from flywheel_tpu.linear_attention import kda_block_heuristic as heuristic
    from flywheel_tpu.linear_attention.kda import wrapper

    args = parse_args(argv)
    for shape in selected_shapes(args):
        num_tokens = shape["nseqs"] * shape["seq"]
        pick = heuristic.choose_kda_block_config(
            num_tokens=num_tokens,
            nseqs=shape["nseqs"],
            n_kq=shape["n_kq"],
            n_v=shape["n_v"],
            d_k=shape["d_k"],
            d_v=shape["d_v"],
            kernel_size=shape["kernel_size"],
        )
        if pick is None:
            print(f"{shape['name']}: outside the fitted domain, skipping")
            continue

        def make_step(tile, chunk):
            # The wrapper donates its input buffers, so every timed config
            # needs its own copies of the activations and the zero state.
            fixed, zero_state = bench.make_fused_inputs(
                jax.random.PRNGKey(0),
                num_tokens,
                shape["n_kq"],
                shape["n_v"],
                shape["d_k"],
                shape["d_v"],
                shape["kernel_size"],
                shape["nseqs"],
                jnp.bfloat16,
            )
            kwargs = dict(
                n_kq=shape["n_kq"],
                n_v=shape["n_v"],
                d_k=shape["d_k"],
                d_v=shape["d_v"],
                kernel_size=shape["kernel_size"],
            )
            if tile is not None:
                kwargs.update(mixed_tile_size=tile, compute_chunk_size=chunk)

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
                    **kwargs,
                )

            return step, zero_state

        results = {}
        for name, config in (
            ("heuristic", pick),
            ("explicit", pick),
            ("default", (heuristic.DEFAULT_TILE, heuristic.DEFAULT_CHUNK)),
        ):
            step, zero_state = make_step(*config)
            state = tuple(jnp.zeros_like(s) for s in zero_state)
            # The state buffers are donated too, so keep the fresh state the
            # compile-triggering call hands back.
            state, out = step(*state)
            out.block_until_ready()
            median, _ = time_stateful(
                step, state, args.warmup, args.iters, args.rounds
            )
            results[name] = median
            print(f"{name:>9} {median*1e3:9.1f} us")
        print(
            f"{shape['name']}: heuristic {pick} "
            f"{results['heuristic']*1e3:.1f} us, "
            f"explicit {results['explicit']*1e3:.1f} us, "
            f"default {results['default']*1e3:.1f} us, "
            f"speedup {results['default'] / results['heuristic']:.2f}x"
        )


if __name__ == "__main__":
    main()
