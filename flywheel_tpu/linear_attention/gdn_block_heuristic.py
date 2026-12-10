"""A distilled tile / math-chunk heuristic for the fused GDN prefill kernel.

The fused conv1d + gated-delta-rule prefill kernel (`fused_conv1d_gdn`, the
PER_SEQ pass) moves tokens through the chip in DMA tiles of
`mixed_tile_size` rows and runs the recurrent math in `compute_chunk_size`
steps inside each tile. The two knobs trade DMA latency and metadata reads
(bigger tiles) against VMEM footprint and pipeline depth (smaller tiles), and
the measured optimum depends on the head widths, the sequence length and the
total token count.

The kernel's defaults (128, 64) are a conservative "no slower than 64" choice
from the first v6e sweep. This module chooses both knobs from static shapes
alone, with the same method as the dense-attention block heuristics: a
reduced legal lattice of discrete rules plus a linear cost model whose weights
are fitted on measured (shape, config, time) triples.

Reduced lattice, from the measured structure:

  * chunk: 64, except n_v * d_v <= 1024 (an 8-vector-wide value tile), where
    every measured cell takes the 128 chunk;
  * tiles: 128, 256, 512, 1024. A 1024-row tile needs seq >= 8192 and at
    least 16384 packed tokens. All tiles are capped by the measured PER_SEQ
    VMEM ceilings (n_v >= 64 -> 128; 32 value heads -> 256 at dim >= 12288 and
    512 below; 16 value heads -> 512 with an 8-tap conv, else 1024; 8 value
    heads -> 1024; the chunk-128 column caps 8/16 heads at 512 and 32 heads at
    256 above dim 8192), by one sequence's rows (a tile past seq only pads),
    and by the wrapper's round_up(num_tokens) cap;
  * the 8-query / 32-value build (dim 6144) keeps the 512 tile only from
    8192 packed tokens on;
  * wide-value builds (dim >= 8192) stay at tile <= 256 while the packed batch
    holds fewer than 8192 tokens, and when kernel_size >= 8: the measured
    512-row tile loses 5-23% at those shapes.

Only the tile is ranked on CPU by the cost model; the chunk rule is discrete.

The model prices the work the prefill does:

  programs   one fixed cost per sequence;
  steps      one fixed cost per compute chunk;
  tiles      one fixed cost per DMA tile (the double-buffered pipeline's
             fill and metadata read);
  dma        qkv loads, output stores and the state load/store;
  halo       the extra bf16 stage-tile row window every DMA tile moves;
  chunkmath  the intra-chunk attention matrices, tokens * chunk * n_v * d_k;
  statemath  the delta-rule state update, tokens * n_v * d_k * d_v;
  convmath   the causal conv, tokens * kernel_size * dim.

  pad        the rows a tile reserves past each sequence's own last row
             (see below).

A `pad` term is carried because a ragged batch makes it identifiable. On the
2026-11-18 equal-length sweep the tile never exceeded the mean sequence, so
`pad = nseqs * ceil(seq / tile) * tile - num_tokens` was collinear with the
tile count and the nonnegative fit gave it weight 0. On the 2026-11-28 ragged
sweep a tile larger than the sequences wastes rows on every one of them;
without the term the fit chose 1024 everywhere and lost up to 65%.

The lattice caps the tile at the batch mean (see `_cap_len`). A prior-q99 cap
was measured and rejected: on 91 ragged fit cells the fastest config never
used a tile above the batch mean (0/91), and admitting 1024-row tiles cost up
to 13.2% on bimodal batches (mean 512 or 2048), against max 6.3% under the
mean cap.

The kernel's tile boundaries are per sequence, not per packed batch: sequence
i starts at packed row `start_i`, carries `delta_i = start_i % SUBLANE_ALIGN`
rows of sublane misalignment, and needs
`ceil((l_i + delta_i) / tile)` tiles.

**Static inputs only (2026-11-30).** `mixed_tile_size` / `compute_chunk_size`
fix the kernel's compiled shape, so every choice is made before JAX traces the
call and only from compile-time constants: `num_tokens`, `nseqs`, the head
widths and `kernel_size`. The per-sequence split (`seq_lens` values) is device
data and is never read. The unknown split is priced by averaging over the
shared length prior in flywheel_tpu/length_prior.py scaled to the batch mean.
Exact per-length features live in `gdn_varlen_offline.py` and are used only by
offline fitting, measurement and scoring; no production entry point accepts
`lengths`, `max_len` or a caller-supplied distribution.

The weights are fitted by nonnegative relative-error least squares on the
2026-11-18 equal-length v6e bf16 sweep plus the 2026-11-28 ragged-batch
screens; the harness is benchmarks/linear_attention/distill_gdn_block_heuristic.py.
"""

import dataclasses
import math

from flywheel_tpu.length_prior import bases_at_mean
from flywheel_tpu.linear_attention.gdn.config import SUBLANE_ALIGN
from flywheel_tpu.softmax_attention.dispatch import get_device_name

# Note (david): the measured v6e lattice. 128 is the narrowest tile in the
# sweep; 64 and 32 were measured for short prompts and never won a cell.
PREFILL_TILES = (128, 256, 512, 1024)
# Note (david): the query/value head pairs the sweep measured; head counts
# outside this set are not covered by either the cost fit or the VMEM table.
HEAD_PAIRS = frozenset(
    {(8, 8), (8, 16), (8, 32), (16, 16), (16, 32), (16, 64), (32, 32), (32, 64)}
)
DEFAULT_TILE = 128
DEFAULT_CHUNK = 64
# Note (david): the chunk-128 regime: value tiles narrower than two sublane
# rows of 128-element vectors underfill the per-chunk math otherwise, so the
# 8-value-head build takes 128 chunks at every measured length (1024-65536,
# 7-12% at the 512 tile).
WIDE_CHUNK_NV_DV = 1024
# Note (david): a 1024-row tile unrolls 16 math chunks, which only pays off
# on a long sequence with a packed batch behind it: at seq 1024 (one
# unrolled tile) it measured 25% slower than the 512 tile, below 16384
# tokens it loses up to 5.4% (n1 s9216), and from seq 8192 on with 16384+
# tokens it ties or wins every measured cell.
TILE_1024_MIN_SEQ = 8192
TILE_1024_MIN_TOKENS = 16384
# Note (david): the 8-query / 32-value head build (dim 6144) is the one
# measured column where a 512-row tile needs the packed batch behind it: at
# 4096 tokens it measured 4.2% slower than 256, at 8192 it ties, and at
# 16384 it wins 2.7%.
V32_DIM6144_TILE512_TOKENS = 8192
# Note (david): the wide-value tile gate: a 512-row tile at dim 8192 measured
# 1.5-5% faster once the packed batch holds 8192 tokens, and 3-44% slower
# below; with an 8-tap conv it lost at every measured length.
WIDE_DIM = 8192
WIDE_TILE_TOKEN_FLOOR = 8192
WIDE_TILE_MAX = 256
HALO_ROWS = 16
COST_SCALE = 1e9
# Note (david): a sequence's start row is uniformly distributed modulo
# SUBLANE_ALIGN, so its expected misalignment `delta` is (ALIGN - 1) / 2 = 3.5
# rows. The runtime model has no per-sequence start, so the expected path adds
# this mean offset to every sampled length.
EXPECTED_ALIGN_OFFSET = (SUBLANE_ALIGN - 1) / 2


def _linear_terms(
    *,
    num_tokens: int,
    nseqs: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    chunk: int,
    tiles: float,
    steps: float,
    pad_rows: float,
) -> dict[str, float]:
    """The ten cost terms, given the tile, step and padding counts.

    Only `tiles`, `steps`, `halo` and `pad` depend on how the packed batch is
    cut; the rest are proportional to the token count, the sequence count or
    the shape. `pad_rows` is the rows inside partially used tiles: a 1024-row
    tile holding a 512-token sequence still pays for the other half. The old
    equal-length lattice never offered a tile larger than the mean sequence,
    so this term was unidentifiable (weight 0) there; a ragged batch and the
    prior-capped lattice make it both active and necessary.
    """
    dim = n_kq * d_k * 2 + n_v * d_v
    state_bytes = n_v * d_k * d_v * 4 + (kernel_size - 1) * dim * 4
    return {
        "const": 1.0,
        "program": nseqs,
        "step": steps,
        "tile": tiles,
        "dma": (
            num_tokens * (dim + n_v * d_v) * 2 + nseqs * state_bytes * 2
        )
        / COST_SCALE,
        "halo": tiles * HALO_ROWS * dim * 4 / COST_SCALE,
        "chunk_math": num_tokens * chunk * n_v * d_k / COST_SCALE,
        "state_math": num_tokens * n_v * d_k * d_v / COST_SCALE,
        "conv_math": num_tokens * kernel_size * dim / COST_SCALE,
        "pad": pad_rows * dim * 4 / COST_SCALE,
    }


def expected_feature_terms(
    *,
    num_tokens: int,
    nseqs: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    tile: int,
    chunk: int,
) -> dict[str, float]:
    """The cost-model terms averaged over the shared length prior.

    The batch mean is a compile-time constant, the per-sequence split is not,
    so each base of flywheel_tpu/length_prior is evaluated at that mean (with
    the expected sublane misalignment added) and the per-sequence tile / step
    counts are weighted by the base's traffic share, then scaled by the
    sequence count. The prior and its scaling are fixed here: a caller cannot
    substitute a different distribution.
    """
    if nseqs <= 0:
        raise ValueError(f"nseqs must be positive; got {nseqs}.")
    mean = num_tokens / nseqs
    bases = bases_at_mean(mean)
    expected_tiles = 0.0
    expected_steps = 0.0
    expected_pad = 0.0
    for base in bases:
        base_tiles, base_steps = base.expected_tile_and_step(
            tile,
            chunk,
            offset=EXPECTED_ALIGN_OFFSET,
            capacity=num_tokens,
        )
        expected_tiles += base.weight * base_tiles
        expected_steps += base.weight * base_steps
        # Rows reserved past the sequence's own rows: tile * E[tiles] minus the
        # rows actually occupied (the sampled length plus its misalignment).
        base_pad = max(0.0, tile * base_tiles - (mean + EXPECTED_ALIGN_OFFSET))
        expected_pad += base.weight * base_pad
    return _linear_terms(
        num_tokens=num_tokens,
        nseqs=nseqs,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        chunk=chunk,
        tiles=nseqs * expected_tiles,
        steps=nseqs * expected_steps,
        pad_rows=nseqs * expected_pad,
    )


@dataclasses.dataclass(frozen=True)
class GdnBlockHeuristic:
    """Frozen cost weights and domain limits of one (device, dtype) table."""

    device: str
    dtype: str
    const: float
    program: float
    step: float
    tile: float
    dma: float
    halo: float
    chunk_math: float
    state_math: float
    conv_math: float
    pad: float = 0.0

    def feature_terms(
        self,
        *,
        num_tokens: int,
        nseqs: int,
        n_kq: int,
        n_v: int,
        d_k: int,
        d_v: int,
        kernel_size: int,
        tile: int,
        chunk: int,
    ) -> dict[str, float]:
        """The cost-model terms of one candidate, before pricing.

        Prices the unknown split averaged over the shared length prior scaled
        to the batch mean. Exact per-length pricing is offline-only; see
        gdn_varlen_offline.feature_terms_for_lengths.
        """
        return expected_feature_terms(
            num_tokens=num_tokens,
            nseqs=nseqs,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            tile=tile,
            chunk=chunk,
        )

    def cost(self, **kwargs) -> float:
        """The time-unit cost of one candidate; lower is better."""
        terms = self.feature_terms(**kwargs)
        return (
            self.const * terms["const"]
            + self.program * terms["program"]
            + self.step * terms["step"]
            + self.tile * terms["tile"]
            + self.dma * terms["dma"]
            + self.halo * terms["halo"]
            + self.chunk_math * terms["chunk_math"]
            + self.state_math * terms["state_math"]
            + self.conv_math * terms["conv_math"]
            + self.pad * terms["pad"]
        )


# Note (david): refitted on TPU v6e bfloat16 GDN prefill on 2026-11-28 from
# 577 equal-length rows (the 2026-11-18 sweep) plus 282 ragged-batch rows over
# 91 cells, measured by benchmarks/linear_attention/measure_gdn_varlen.py, at
# benchmarks/linear_attention/distill_gdn_block_heuristic.py. Nonnegative
# relative-error fit; condition number 159; MAPE 4.4%; log-R2 0.998. These
# constants are results/gdn_heuristic/model.json's weights, the values every
# scored round used. With the batch-mean tile cap the expected-prior policy
# scores 0.119% mean / 6.311% max over the 91 ragged fit cells (89 exact). The
# one-shot held-out (16 cells, 2026-11-28, frozen before measuring) scored
# 0.542% mean / 6.161% max, 14 exact -- it does NOT meet the 2% max line. Both
# misses are the bimodal family at mean 512 (the optimum is 256), while the
# same static shape with a spiky or long-tail split prefers 512 / 1024, so no
# mean-only rule can separate them. The legacy equal-length splits repeat the
# measured argmin (258 fit / 60 validation / 56 held-back).
# heuristic-tool:begin gdn TPU v6 bfloat16
TPU_V6_BF16 = GdnBlockHeuristic(
    device="TPU v6",
    dtype="bfloat16",
    const=0.04395755946175585,
    program=0.0014398765098844934,
    step=0.0,
    tile=0.0014528942309953565,
    dma=0.19589781060804334,
    halo=0.9591496646051126,
    chunk_math=0.06276958748175385,
    state_math=0.04976304205169004,
    conv_math=0.23714612980919747,
    pad=0.3838682712033576,
)
# heuristic-tool:end gdn TPU v6 bfloat16

HEURISTICS: dict[tuple[str, str], GdnBlockHeuristic] = {
    (TPU_V6_BF16.device, TPU_V6_BF16.dtype): TPU_V6_BF16,
}


def _round_up(value: float, multiple: int) -> int:
    return int(math.ceil(value / multiple) * multiple)


def _vmem_tile_cap(dim: int, n_v: int, chunk: int, kernel_size: int) -> int:
    """The measured PER_SEQ VMEM ceiling for one DMA tile.

    The ceiling is set by the value-head count (the recurrent state lives in
    VMEM) more than by the row width: 32 value heads cap at the 512 tile,
    64 at 128. A 1024-row tile compiles for 8/16 value heads at kernel <= 4,
    but OOMs for 16 value heads at dim 6144 with an 8-tap conv and for 32
    value heads at dim 6144.
    """
    if n_v >= 64:
        return 128
    if chunk > 64:
        if n_v >= 32:
            return 256 if dim >= 8192 else 512
        return 512
    if n_v >= 32:
        return 256 if dim >= 12288 else 512
    if n_v >= 16 and kernel_size >= 8:
        return 512
    return 1024


def _cap_len(*, num_tokens: int, nseqs: int) -> float:
    """The sequence length that caps the tile lattice: the batch mean.

    Not the prior's 99th percentile. Measured on the 91 ragged cells
    (2026-11-28): the fastest config never used a tile above the batch mean
    (0/91 cells), and admitting tiles above it cost up to 13% on short-mean
    bimodal batches, because every short sequence then pays a full oversized
    tile. Offline grids that know the realized split may cap by `max(lengths)`
    instead (see gdn_varlen_offline.candidates_for_lengths).
    """
    return num_tokens / nseqs


def fits_domain(
    *,
    num_tokens: int,
    nseqs: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    device_name: str,
    dtype: str,
) -> bool:
    """Whether the measured sweep covers this prefill shape.

    Every argument is a compile-time constant. The sweep fixed d_k = d_v = 128,
    bf16, and measured only these query/value head pairs. Below seq 1024 the
    measured optimum is set by single-tile pipeline latency the cost model does
    not describe, so the heuristic declines there unless the packed batch is at
    least 4096 tokens.
    """
    if device_name not in {device for device, _ in HEURISTICS}:
        return False
    if dtype not in {dt for _, dt in HEURISTICS}:
        return False
    if d_k != 128 or d_v != 128:
        return False
    if (n_kq, n_v) not in HEAD_PAIRS:
        return False
    if kernel_size not in (2, 4, 8):
        return False
    if num_tokens <= 0 or nseqs <= 0:
        return False
    seq = num_tokens / nseqs
    if not (256 <= seq <= 131072 and (seq >= 1024 or num_tokens >= 4096)):
        return False
    return True


def _lattice(
    *,
    num_tokens: int,
    nseqs: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    cap_len: float,
) -> list[tuple[int, int]]:
    """The reduced lattice given the single-sequence length cap.

    `cap_len` is the only length input. Production always passes the batch
    mean (`candidates`); offline grids may pass the realized longest sequence
    or the prior's q99 (see gdn_varlen_offline).
    """
    dim = n_kq * d_k * 2 + n_v * d_v
    chunk = 128 if n_v * d_v <= WIDE_CHUNK_NV_DV else DEFAULT_CHUNK
    out: list[tuple[int, int]] = []
    for tile in PREFILL_TILES:
        if tile % chunk:
            continue
        if tile > 512 and (
            cap_len < TILE_1024_MIN_SEQ
            or num_tokens < TILE_1024_MIN_TOKENS
        ):
            continue
        actual = min(
            tile, _round_up(num_tokens, chunk), _round_up(cap_len, chunk)
        )
        if actual > _vmem_tile_cap(dim, n_v, chunk, kernel_size):
            continue
        if (
            n_v >= 32
            and dim == 6144
            and actual > 256
            and num_tokens < V32_DIM6144_TILE512_TOKENS
        ):
            continue
        if (
            dim >= WIDE_DIM
            and actual > WIDE_TILE_MAX
            and (num_tokens < WIDE_TILE_TOKEN_FLOOR or kernel_size >= 8)
        ):
            continue
        if (actual, chunk) not in out:
            out.append((actual, chunk))
    return out


def candidates(
    *,
    num_tokens: int,
    nseqs: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
) -> list[tuple[int, int]]:
    """The reduced lattice points production may choose from.

    Static inputs only: the cap is the batch mean. Offline measurement and
    fitting grids that know the realized split use
    gdn_varlen_offline.candidates_for_lengths / candidates_for_bases.
    """
    return _lattice(
        num_tokens=num_tokens,
        nseqs=nseqs,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        cap_len=_cap_len(num_tokens=num_tokens, nseqs=nseqs),
    )


def choose_gdn_block_config(
    *,
    num_tokens: int,
    nseqs: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    device_name: str | None = None,
    dtype: str = "bfloat16",
) -> tuple[int, int] | None:
    """The cheapest reduced-lattice (mixed_tile_size, compute_chunk_size).

    None means the prefill is outside the measured domain and the caller
    keeps the kernel's (128, 64) defaults. Only compile-time constants are
    accepted: the per-sequence split is device data and is priced as an
    expectation over the shared length prior scaled to the batch mean.
    """
    if device_name is None:
        device_name = get_device_name()
    if not fits_domain(
        num_tokens=num_tokens,
        nseqs=nseqs,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        device_name=device_name,
        dtype=dtype,
    ):
        return None
    points = candidates(
        num_tokens=num_tokens,
        nseqs=nseqs,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
    )
    if not points:
        return None
    model = HEURISTICS[(device_name, dtype)]
    best, best_cost = points[0], math.inf
    for tile, chunk in points:
        cost = model.cost(
            num_tokens=num_tokens,
            nseqs=nseqs,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            tile=tile,
            chunk=chunk,
        )
        if cost < best_cost:
            best, best_cost = (tile, chunk), cost
    return best


def resolve_gdn_block_sizes(
    *,
    num_tokens: int,
    nseqs: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    mixed_tile_size: int | None,
    compute_chunk_size: int | None,
    num_spec_tokens: int = 0,
    replay_window: int = 0,
    device_name: str | None = None,
    dtype: str = "bfloat16",
) -> tuple[int, int]:
    """The knobs the prefill kernel launches with.

    An explicit caller wins. Speculative-verify and replay builds keep the
    defaults: the sweep covers plain PER_SEQ prefill only. Otherwise the
    heuristic's pick is used, or the defaults when it declines. Every input is
    a compile-time constant; the split is priced from the shared prior.
    """
    tile = DEFAULT_TILE if mixed_tile_size is None else mixed_tile_size
    chunk = DEFAULT_CHUNK if compute_chunk_size is None else compute_chunk_size
    if mixed_tile_size is not None or compute_chunk_size is not None:
        return tile, chunk
    if num_spec_tokens or replay_window:
        return tile, chunk
    chosen = choose_gdn_block_config(
        num_tokens=num_tokens,
        nseqs=nseqs,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        device_name=device_name,
        dtype=dtype,
    )
    return chosen or (tile, chunk)
