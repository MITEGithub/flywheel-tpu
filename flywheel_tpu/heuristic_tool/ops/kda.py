"""KDA prefill as a heuristic-tool operator.

The KDA module already carries the three pieces the tool needs, so this file
only adapts them:

  legal            <- ``candidates(**static)`` (static only)
  features         <- ``kda_varlen_offline.feature_terms_for_lengths(...)``
  predict_features <- ``expected_feature_terms(**static, ...)``
  default_config   <- ``(DEFAULT_TILE, DEFAULT_CHUNK)``
  price_source     <- the ``TPU_V6_BF16`` literal between the two markers

The production heuristic may only read compile-time constants: the tile / chunk
it returns fixes the kernel's compiled shape, so it is chosen before JAX
traces the call. Its lattice is therefore capped by the batch mean and its
cost is the expectation over the fixed internal length prior; it never accepts
``lengths``, ``max_len`` or caller-supplied ``bases``. This adapter never
passes any of those to the production entry points.

The realized per-sequence split is an offline fact: it is used by the fit and
measurement grids (``features``), not by deployment. ``features`` prices the
measured ``lengths`` exactly through
``kda_varlen_offline.feature_terms_for_lengths``; ``predict_features`` prices
the static-shape deployment path with the fixed internal prior at the batch
mean. The measured split never widens ``legal``: a runtime pick cannot see it,
so a measurement cell must not offer a config the runtime would never choose.
A legacy shape carrying only ``nseqs`` + ``seq`` is expanded to equal lengths,
which reproduces the old mean-length behaviour when the sequence length is a
multiple of the sublane grid.

The final KDA formula has eight terms (``const, program, tiles, dma, state,
conv, math, pad``), not the eleven of the design's first draft. The actual module
wins; the tool is agnostic about names and only follows ``feature_keys``.

The pipeline cliff is not a term and is not fitted. Above
``TILE_STREAM_LIMIT`` the compiler stops overlapping DMA with the chunk math
and every build is about ``SERIALIZED_FACTOR`` slower. That is a
multiplicative regime change, so ``structural_factor`` returns the constant
instead of a column in the least-squares system; ``fit`` drops those rows from
the linear solve and records the constant in model.json.
"""

from __future__ import annotations

import pathlib
import sys
from typing import Any

from flywheel_tpu.linear_attention import kda_block_heuristic as kda
from flywheel_tpu.linear_attention import kda_varlen_offline

from .. import contract

PRICE_FILE = "flywheel_tpu/linear_attention/kda_block_heuristic.py"
BEGIN = "# heuristic-tool:begin kda TPU v6 bfloat16"
END = "# heuristic-tool:end kda TPU v6 bfloat16"
FEATURE_KEYS = (
    "const",
    "program",
    "tiles",
    "dma",
    "state",
    "conv",
    "math",
    "pad",
)
DEFAULT_PRIOR = "WORKLOAD_PRIOR@mean"
SUPPORTED_PRIORS = frozenset({DEFAULT_PRIOR})


def _lengths(shape: dict) -> list[int]:
    """Ragged lengths; a legacy nseqs+seq shape becomes equal lengths."""
    if shape.get("lengths") is not None:
        return [int(length) for length in shape["lengths"]]
    return [int(shape["seq"])] * int(shape["nseqs"])


def _static_kwargs(shape: dict) -> dict:
    """The compile-time shape constants production may see."""
    lengths = _lengths(shape)
    return {
        "num_tokens": sum(lengths),
        "nseqs": len(lengths),
        "n_kq": int(shape["n_kq"]),
        "n_v": int(shape["n_v"]),
        "d_k": int(shape["d_k"]),
        "d_v": int(shape["d_v"]),
        "kernel_size": int(shape["kernel_size"]),
    }


def _feature_kwargs(shape: dict) -> dict:
    """The compile-time constants plus the offline-only measured split."""
    return {**_static_kwargs(shape), "lengths": _lengths(shape)}


def _tile_chunk(config: Any) -> tuple[int, int]:
    if isinstance(config, dict):
        return int(config["tile"]), int(config["chunk"])
    tile, chunk = config
    return int(tile), int(chunk)


def _prior(shape: dict) -> str:
    prior = shape.get("prior", DEFAULT_PRIOR)
    if prior not in SUPPORTED_PRIORS:
        raise contract.ToolError(
            f"unsupported KDA length prior {prior!r}; "
            f"supported: {', '.join(sorted(SUPPORTED_PRIORS))}",
            2,
        )
    return prior


def _make_fused_inputs(key, lengths, n_kq, n_v, d_k, d_v, kernel_size, dtype):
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


class KdaOp:
    name = "kda"
    chip_dtype_key = ("TPU v6", "bfloat16")
    default_config = (kda.DEFAULT_TILE, kda.DEFAULT_CHUNK)
    feature_keys = FEATURE_KEYS

    def legal(self, shape: dict) -> list[dict[str, int]]:
        _prior(shape)
        kwargs = _static_kwargs(shape)
        # The deployed heuristic cannot see the per-sequence split, so its
        # lattice is capped by the batch mean and prices the unknown split
        # with the internal prior. Use the deployment rule here; the measured
        # lengths must not widen the grid beyond what the runtime could pick.
        points = kda.candidates(**kwargs)
        return [{"tile": int(tile), "chunk": int(chunk)} for tile, chunk in points]

    def features(self, shape: dict, config: Any) -> dict[str, float]:
        kwargs = _feature_kwargs(shape)
        tile, chunk = _tile_chunk(config)
        return kda_varlen_offline.feature_terms_for_lengths(
            lengths=kwargs["lengths"],
            nseqs=kwargs["nseqs"],
            n_kq=kwargs["n_kq"],
            n_v=kwargs["n_v"],
            d_k=kwargs["d_k"],
            d_v=kwargs["d_v"],
            kernel_size=kwargs["kernel_size"],
            tile=tile,
            chunk=chunk,
        )

    def predict_features(self, shape: dict, config: Any) -> dict[str, float]:
        _prior(shape)
        kwargs = _static_kwargs(shape)
        tile, chunk = _tile_chunk(config)
        # The production entry point takes static constants only and fixes the
        # prior internally (bases_at_mean of the shared WORKLOAD_PRIOR), so no
        # `bases`/`lengths` may be passed here.
        return kda.expected_feature_terms(
            num_tokens=kwargs["num_tokens"],
            nseqs=kwargs["nseqs"],
            n_kq=kwargs["n_kq"],
            n_v=kwargs["n_v"],
            d_k=kwargs["d_k"],
            d_v=kwargs["d_v"],
            kernel_size=kwargs["kernel_size"],
            tile=tile,
            chunk=chunk,
        )

    def structural_factor(self, shape: dict, config: Any) -> float:
        tile, _ = _tile_chunk(config)
        explicit = kda.explicit_bytes(
            n_kq=int(shape["n_kq"]),
            n_v=int(shape["n_v"]),
            d_k=int(shape["d_k"]),
            d_v=int(shape["d_v"]),
            kernel_size=int(shape["kernel_size"]),
            tile=tile,
        )
        return (
            kda.SERIALIZED_FACTOR
            if explicit > kda.TILE_STREAM_LIMIT
            else 1.0
        )

    def structural_constants(self) -> dict[str, Any]:
        return {
            "tile_stream_limit": kda.TILE_STREAM_LIMIT,
            "serialized_factor": kda.SERIALIZED_FACTOR,
            "cost_scale": kda.COST_SCALE,
            "halo_rows": kda.HALO_ROWS,
            "default_tile": kda.DEFAULT_TILE,
            "default_chunk": kda.DEFAULT_CHUNK,
            "prefill_tiles": list(kda.PREFILL_TILES),
            "prefill_chunks": list(kda.PREFILL_CHUNKS),
        }

    def price_source(self) -> contract.PriceSource:
        return contract.PriceSource(
            path=PRICE_FILE, begin_marker=BEGIN, end_marker=END
        )

    def render_prices(
        self, weights: dict[str, float], structural: dict
    ) -> str:
        del structural  # Note (david): only the fitted prices are written.
        lines = [
            "TPU_V6_BF16 = KdaBlockHeuristic(",
            '    device="TPU v6",',
            '    dtype="bfloat16",',
        ]
        for key in self.feature_keys:
            lines.append(f"    {key}={float(weights[key])!r},")
        lines.append(")")
        return "\n".join(lines) + "\n"

    def existing_tests(self) -> tuple[str, ...]:
        return ("tests/linear_attention/test_kda_block_heuristic.py",)

    def local_runner_path(self) -> pathlib.Path:
        return pathlib.Path(__file__).with_name("kda_local_runner.py")

    # ---------------------------------------------------------------- TPU

    @staticmethod
    def _step(shape: dict, config: Any):
        """(step(conv_state, recurrent_state), zero_state) for one candidate.

        jax and the benchmark harness load only here, so importing the
        operator on a CPU host does not claim the TPU.
        """
        import jax
        import jax.numpy as jnp

        repo = str(_repo_root())
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from flywheel_tpu.linear_attention.kda import wrapper

        tile, chunk = _tile_chunk(config)
        kwargs = _feature_kwargs(shape)
        fixed, zero_state = _make_fused_inputs(
            jax.random.PRNGKey(0),
            kwargs["lengths"],
            kwargs["n_kq"],
            kwargs["n_v"],
            kwargs["d_k"],
            kwargs["d_v"],
            kwargs["kernel_size"],
            jnp.bfloat16,
        )
        knobs = dict(
            n_kq=kwargs["n_kq"],
            n_v=kwargs["n_v"],
            d_k=kwargs["d_k"],
            d_v=kwargs["d_v"],
            kernel_size=kwargs["kernel_size"],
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

        return step, zero_state

    def compile_probe(self, shape: dict, config: Any) -> None:
        import jax
        import jax.numpy as jnp

        step, zero_state = self._step(shape, config)
        state = tuple(jnp.zeros_like(buffer) for buffer in zero_state)
        state, out = step(*state)
        jax.block_until_ready((state, out))

    def measure_probe(
        self,
        shape: dict,
        config: Any,
        warmup: int,
        iters: int,
        rounds: int,
    ) -> float:
        import jax.numpy as jnp

        from benchmarks.common.timing import time_stateful

        step, zero_state = self._step(shape, config)
        state = tuple(jnp.zeros_like(buffer) for buffer in zero_state)
        median_ms, _ = time_stateful(step, state, warmup, iters, rounds)
        return float(median_ms)


def _repo_root() -> pathlib.Path:
    from .. import store

    return store.repo_root()


OP = KdaOp()
