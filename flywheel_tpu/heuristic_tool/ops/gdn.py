"""GDN prefill as a heuristic-tool operator.

The GDN module already carries the three pieces the tool needs, so this file
only adapts them:

  legal            <- ``candidates(num_tokens=..., nseqs=...)`` (static only)
  features         <- ``gdn_varlen_offline.feature_terms_for_lengths(...)``
  predict_features <- ``expected_feature_terms(num_tokens=..., ...)``
  default_config   <- ``(DEFAULT_TILE, DEFAULT_CHUNK)``
  price_source     <- the ``TPU_V6_BF16`` literal between the two markers

The production heuristic may only read compile-time constants: the tile / chunk
it returns fixes the kernel's compiled shape, so it is chosen before JAX
traces the call. Its lattice is therefore capped by the batch mean and its
cost is the expectation over the fixed internal length prior; it never accepts
``lengths``, ``max_len`` or caller-supplied ``bases``. This adapter never
passes any of those to the production entry points.

The realized per-sequence split is an offline fact: it is used by the fit and
measurement grids (``features`` and ``legal``'s measurement counterpart), not
by deployment. ``features`` prices the measured ``lengths`` exactly through
``gdn_varlen_offline.feature_terms_for_lengths``; ``predict_features`` prices
the static-shape deployment path with the fixed internal prior at the batch
mean. The measured split never widens ``legal``: a runtime pick cannot see it,
so a measurement cell must not offer a config the runtime would never choose.
"""

from __future__ import annotations

import pathlib
from typing import Any

from flywheel_tpu.linear_attention import gdn_block_heuristic as gdn
from flywheel_tpu.linear_attention import gdn_varlen_offline

from .. import contract

PRICE_FILE = "flywheel_tpu/linear_attention/gdn_block_heuristic.py"
BEGIN = "# heuristic-tool:begin gdn TPU v6 bfloat16"
END = "# heuristic-tool:end gdn TPU v6 bfloat16"
FEATURE_KEYS = (
    "const",
    "program",
    "step",
    "tile",
    "dma",
    "halo",
    "chunk_math",
    "state_math",
    "conv_math",
    "pad",
)
DEFAULT_PRIOR = "WORKLOAD_PRIOR@mean"
SUPPORTED_PRIORS = frozenset({DEFAULT_PRIOR})


def _lengths(shape: dict) -> list[int]:
    return [int(length) for length in shape["lengths"]]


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
            f"unsupported GDN length prior {prior!r}; the production heuristic "
            f"fixes it internally to the shared length prior "
            f"({', '.join(sorted(SUPPORTED_PRIORS))})",
            2,
        )
    return prior


class GdnOp:
    name = "gdn"
    chip_dtype_key = ("TPU v6", "bfloat16")
    default_config = [gdn.DEFAULT_TILE, gdn.DEFAULT_CHUNK]
    feature_keys = FEATURE_KEYS

    def legal(self, shape: dict) -> list[list[int]]:
        _prior(shape)
        kwargs = _static_kwargs(shape)
        # The deployed heuristic cannot see the per-sequence split, so its
        # lattice is capped by the batch mean and prices the unknown split
        # with the internal prior. Use the deployment rule here; the measured
        # lengths must not widen the grid beyond what the runtime could pick.
        points = gdn.candidates(**kwargs)
        return [{"tile": tile, "chunk": chunk} for tile, chunk in points]

    def features(self, shape: dict, config: Any) -> dict[str, float]:
        kwargs = _feature_kwargs(shape)
        tile, chunk = _tile_chunk(config)
        return gdn_varlen_offline.feature_terms_for_lengths(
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
        return gdn.expected_feature_terms(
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

    def price_source(self) -> contract.PriceSource:
        return contract.PriceSource(
            path=PRICE_FILE, begin_marker=BEGIN, end_marker=END
        )

    def render_prices(
        self, weights: dict[str, float], structural: dict
    ) -> str:
        del structural  # Note (david): only the fitted prices are written.
        lines = [
            "TPU_V6_BF16 = GdnBlockHeuristic(",
            f'    device={gdn.TPU_V6_BF16.device!r},',
            f'    dtype={gdn.TPU_V6_BF16.dtype!r},',
        ]
        for key in self.feature_keys:
            lines.append(f"    {key}={float(weights[key])!r},")
        lines.append(")")
        return "\n".join(lines) + "\n"

    def existing_tests(self) -> tuple[str, ...]:
        return ("tests/heuristic_tool/test_gdn_op.py",)

    def local_runner_path(self) -> pathlib.Path:
        return pathlib.Path(__file__).with_name("gdn_local_runner.py")


OP = GdnOp()
