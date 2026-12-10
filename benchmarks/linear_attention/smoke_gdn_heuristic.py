"""Smoke the wired-in GDN prefill heuristic against explicit knobs.

For each shape it builds the benchmark inputs, then times the public
`fused_conv1d_gdn` three ways with the benchmark's full protocol:

  heuristic   the default (None) knobs, resolved inside the wrapper;
  explicit    the heuristic's pick passed by hand (must match within noise);
  default     the kernel's fallback (128, 64).

Run on the TPU:
  PYTHONPATH=. ~/venv-flywheel-tpu/bin/python \
      benchmarks/linear_attention/smoke_gdn_heuristic.py
"""

import argparse
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
BENCH = REPO / "benchmarks/linear_attention/benchmark"
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

SHAPES = (
    dict(n_kq=16, n_v=32, d_k=128, d_v=128, kernel_size=4, nseqs=1, seq=8192),
    dict(n_kq=8, n_v=8, d_k=128, d_v=128, kernel_size=4, nseqs=1, seq=32768),
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=5)
    return parser.parse_args(argv)


def main(argv=None):
    import jax
    import jax.numpy as jnp

    import bench_gdn_fwd as bench
    from benchmarks.common.timing import time_stateful
    from flywheel_tpu.linear_attention import gdn_block_heuristic as heuristic
    from flywheel_tpu.linear_attention.gdn import wrapper

    args = parse_args(argv)
    for shape in SHAPES:
        num_tokens = shape["nseqs"] * shape["seq"]
        pick = heuristic.choose_gdn_block_config(
            num_tokens=num_tokens,
            nseqs=shape["nseqs"],
            n_kq=shape["n_kq"],
            n_v=shape["n_v"],
            d_k=shape["d_k"],
            d_v=shape["d_v"],
            kernel_size=shape["kernel_size"],
        )

        def make_step(tile, chunk):
            # The wrapper donates its input buffers, so every timed config
            # needs its own copies of the activations and the zero state.
            inputs, zero_state = bench.make_inputs(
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
                return wrapper.fused_conv1d_gdn(
                    inputs["qkv"],
                    inputs["b"],
                    inputs["a"],
                    conv_state,
                    recurrent_state,
                    inputs["conv_weight"],
                    inputs["conv_bias"],
                    inputs["a_log"],
                    inputs["dt_bias"],
                    inputs["query_start_loc"],
                    inputs["state_indices"],
                    inputs["distribution"],
                    inputs["seq_lens"],
                    inputs["read_state_indices"],
                    **kwargs,
                )

            return step, zero_state

        results = {}
        for name, config in (
            ("heuristic", None),
            ("explicit", pick),
            ("default", (128, 64)),
        ):
            step, zero_state = make_step(*(config if config else (None, None)))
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
            f"kq{shape['n_kq']}/v{shape['n_v']} n{shape['nseqs']} "
            f"s{shape['seq']}: heuristic {pick} {results['heuristic']*1e3:.1f} us, "
            f"explicit {results['explicit']*1e3:.1f} us, "
            f"default {results['default']*1e3:.1f} us, "
            f"speedup {results['default'] / results['heuristic']:.2f}x"
        )


if __name__ == "__main__":
    main()
