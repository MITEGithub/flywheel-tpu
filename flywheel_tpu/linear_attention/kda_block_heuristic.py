"""A derived tile / math-chunk heuristic for the fused KDA prefill kernel.

Unlike the GDN heuristic, this one is not a table of measured rules. The legal
set comes from the kernel's own launch checks and its VMEM scratch layout, and
the cost model's terms come from the work the PER_SEQ body does. Measurements
only fix the weights and two resource limits.

The two knobs, from `flywheel_tpu.linear_attention.kda`:

  * `mixed_tile_size` (tile) is the DMA granularity. In PER_SEQ,
    `KDAConfig.chunk_size` is the tile, so one tile is one HBM->VMEM window of
    qkv / g and one VMEM->HBM window of out, plus one read and one write of the
    conv and recurrent checkpoints. A sequence of `seq` tokens costs
    `ceil(seq / tile)` of those, so the per-tile state traffic is the term that
    makes the tile big; the tail padding of the last tile and the 16-row output
    stage window are what make it not arbitrarily big.
  * `compute_chunk_size` (chunk) is the delta-rule math step. It does not move
    data: the tile is already in VMEM, the state is carried between chunks in
    `carry_recurrent_scratch`. It fixes the shape of the intra-chunk matrices
    `[heads, chunk, chunk]` and the length of the tile's unrolled chunk body.

So the tile is priced by data movement and the chunk by the O(chunk^2) math,
which is why the chunk has a genuine interior optimum and is ranked by the
model rather than pinned by a discrete rule.

Hard constraints, all read off the kernel (wrapper.launch_fused_conv1d_kda):

  * chunk is a positive multiple of 16 (`compute_chunk_size % sublane_rows`);
  * chunk exceeds the conv history, `chunk > kernel_size - 1`, and
    `2 <= kernel_size <= HALO_ROWS + 1` (HALO_ROWS = 16);
  * the triangular inverse combines 4 blocks per level from a base of 4, so
    every level below the chunk must divide it: chunk in {16, 32, 48, 64} or a
    multiple of 64 that is either <= 256 or a multiple of 256 (64, 128, 192,
    256, 512, 768, 1024, ...);
  * tile is a positive multiple of chunk (and therefore of 16);
  * the wrapper caps the tile at `round_up(num_tokens, chunk)`, and PER_SEQ
    never needs a tile longer than one padded sequence.

VMEM, from KDAConfig.get_scratch_shape_dict() (PER_SEQ, window_size = 1, no
replay, two slots), is derived exactly by `explicit_bytes` below: the
qkv / g / b / out double buffers plus the conv and recurrent carry buffers,
with dim = 2*n_kq*d_k + n_v*d_v, gdim = n_v*d_k, vdim = n_v*d_v,
C = (kernel_size - 1) * dim and S = n_v*d_k*d_v:

    qkv_buf   2 * tile * dim    * 2 B      out_buf   2 * (tile + 16) * vdim * 2 B
    g_buf     2 * tile * gdim   * 2 B      conv in/out/carry   20 * C B
    b_buf     2 * tile * 128    * 4 B      rec  in/out/carry   20 * S B

(the 20 is 5 f32 buffers: two input slots, two output slots, one carry.)

The compiler's own chunk-math temporaries are *not* in that layout, and they
are the binding constraint: an additive estimate `explicit + reserve +
c * n_v * chunk^2` cannot separate the measured outcomes (a build predicting
123.0 MiB compiled; one predicting 118.7 MiB ran out of memory), because the
frontier depends on dim and chunk as well. So the ceiling is taken from the
measurements instead, as `vmem_tile_cap` below: the largest tile each
(n_v, dim, chunk) family actually compiled at. Every measured cell at or
under the cap compiled; every measured cell above it ran out of memory.

There is a second, separate effect that is *not* a capacity limit: once the
per-tile explicit ring passes ~21.5 MiB the compiler stops overlapping the DMA
pipeline with the chunk math, and those builds come out slower than the
fast-regime model predicts. Measured as the geometric mean of 34 cliff builds'
wall-time over their fast-model prediction: 1.17 (per-build spread 0.95-1.38,
most of which is the cost model's own 5% error). It is applied as a multiplier
on the whole predicted time. The slowest fast build sits at 21.06 MiB and the
fastest cliff build at 21.9 MiB, so the threshold is between them.

The cost model prices, per candidate (all sizes in bytes or MACs, scaled):

    const       one fixed cost per kernel launch;
    program     one fixed cost per sequence (the kernel's flush / prologue);
    tiles       one fixed cost per DMA tile (semaphore waits, loop metadata);
    dma         tokens * (dim + gdim + vdim) * 2   (qkv, g, out traffic);
    state       tokens * n_v * d_k * d_v           (decay, update, read);
    conv        tokens * kernel_size * dim         (causal conv + silu);
    math        tokens * n_v * (chunk * (3*d_k + 2*d_v)
                                + chunk^2 * inverse_dots(chunk))
                                                   (Akk, Aqk, u/w, out, solve);
    pad         rows a per-sequence tile reserves past its sequence's last row,
                times dim (the DMA / store work those rows still pay).

The chunk's interior optimum, measured, sits at 32: it beats 64 by 5-11% and
16 by 17-29% at the tile each head family prefers. The math term alone would
keep shrinking the chunk, so the lattice's floor of 32 is a measured bound,
not a modelling one.

The weights are fitted by nonnegative relative-error least squares on the fast
regime of v6e bf16 measurements (benchmarks/linear_attention/
distill_kda_block_heuristic.py); the cliff factor is fitted separately on the
ratio of cliff rows to fast rows. On the calibration cells the fitted policy
repeats the measured argmin on 15/16 cells (mean 0.05%, max 0.72%), and
leave-one-cell-out refits keep the same regrets.

**Static inputs only (2026-11-30).** `mixed_tile_size` / `compute_chunk_size`
fix the kernel's compiled shape, so every choice is made before JAX traces the
call and only from compile-time constants: `num_tokens`, `nseqs`, the head
widths, `kernel_size` and the dtype / device. The per-sequence split
(`seq_lens` values) is device data and is never read. The unknown split is
priced by averaging over the shared length prior in
flywheel_tpu/length_prior.py scaled to the batch mean, and the tile lattice is
capped by that prior's 99th percentile. Exact per-length features live in
`kda_varlen_offline.py` and are used only by offline fitting, measurement and
scoring; no production entry point accepts `lengths`, `max_len` or a
caller-supplied distribution.

A `pad` term is carried for a ragged batch. On an equal-length batch it is
collinear with the tile count, but on a ragged one a 512-row tile wastes rows
on every short sequence, and nothing else in the token-proportional terms
charges for that; without it the cost model ranks "largest legal tile" first.
Its weight is fitted from the ragged TPU sweep (it came out 1.04). (An earlier
2026-11-28 note blamed a 19%-regret ragged held-out on the missing term; that
run turned out to be a CPU measurement and the claim is retracted -- see
flywheel-tpu-history/operators.md.)
"""

import dataclasses
import itertools
import math

from flywheel_tpu.core.tpu import F32_BYTES, NUM_LANES
from flywheel_tpu.length_prior import bases_at_mean
from flywheel_tpu.linear_attention.kda.config import SUBLANE_ALIGN
from flywheel_tpu.softmax_attention.dispatch import get_device_name

MIB = 2**20

# Note (david): the legal DMA tiles: multiples of the 16-row bf16 stage tile.
# 64 is the narrowest measured point and the only tile the 64-value-head build
# compiles at; 128 is the kernel default; 512 is the widest tile measured to
# compile. A 1024 tile ran out of VMEM at every measured head count.
PREFILL_TILES = (64, 128, 256, 512)
# Note (david): the chunk lattice. 64 is the widest chunk that packs heads side
# by side along lanes (pack = 128 // chunk); 32 is lane-padded and still wins
# measured, because the per-chunk math shrinks faster than the per-chunk
# barrier cost grows. 16 is the other side of that minimum: it measured 17-29%
# slower than 32 at every cell and tile measured, so it is left out rather than
# modelled -- an additive per-chunk term cannot rank it without also
# destabilising the tile ranking (leave-one-cell-out regret 0.72% -> 5.03%).
# 128 and 256 are single-head chunks.
PREFILL_CHUNKS = (32, 64, 128, 256)
DEFAULT_TILE = 128
DEFAULT_CHUNK = 64
# Note (david): the measured-precondition domain: d_k = d_v = 128, bf16, and
# the (n_kq, n_v) pairs KDA prefill is built for. The cost model itself is
# shape-generic; these bounds only say where a fitted weight table applies.
# The 64-query / 64-value build (dim 24576) is absent because no tile and chunk
# compiled for it -- the conv output alone is an 8192 x 8192 bf16 fused-conv,
# and every candidate ran out of VMEM.
HEAD_PAIRS = frozenset(
    {(8, 16), (16, 16), (16, 32), (32, 32), (32, 64)}
)
HALO_ROWS = 16
COST_SCALE = 1e9

# Note (david): the per-tile explicit footprint above which the DMA pipeline
# stops overlapping the chunk math. Measured: the slowest fast build sits at
# 21.06 MiB and the fastest cliff build at 21.9 MiB.
TILE_STREAM_LIMIT = int(21.5 * MIB)
# Note (david): the mean of the cliff builds' measured time over their
# fast-regime model prediction (38 builds, spread 0.95-1.38; the spread is
# mostly the cost model's own error). The chosen config is insensitive to it
# anywhere between 1.10 and 1.25.
SERIALIZED_FACTOR = 1.2063


def vmem_tile_cap(*, dim: int, n_v: int, chunk: int, kernel_size: int = 4) -> int:
    """The largest tile that compiled, for this (n_v, dim, kernel, chunk) family.

    Measured at d_k = d_v = 128, bf16 (and kernel 2 / 8 for the 16-query
    build), where VMEM depends only on (n_kq, n_v, kernel_size, tile, chunk)
    -- never on the sequence length or count. The value heads set the scale,
    because the recurrent state `[n_v, d_k, d_v]` and the inverse temporaries
    both live in VMEM; the linear width sets the rest. The conv history rows
    are the last term: kernel 8 on a wide value head OOMs where kernel 4 fits.

    Every measured config at or under the cap compiled; every one above it
    ended in `CompileTimeScopedVmemOom`.
    """
    if n_v >= 64:
        # dim 24576 (the 64-query build) fits no tile at any chunk. The dim
        # 16384 build compiles at 64 rows and, at chunk 32, at 128 rows too --
        # but the 128-row build measured 21% slower (3.26 ms against 2.69 ms),
        # so the ceiling stays at 64 rows.
        if dim > 16384:
            return 0
        return 64
    if n_v >= 32:
        # dim 12288 (32 q-heads) only fits the 256 tile at a 64 chunk or
        # narrower; the narrower 8192 build keeps 256 up to a 256 chunk.
        if chunk <= 64:
            return 256 if dim <= 12288 else 128
        # Kernel 8's conv history overflows the wide value head at a large
        # chunk: (16 q, 32 v, d 128, k8) compiled 256:64 but both 256:128 and
        # 256:256 hit CompileTimeScopedVmemOom, while kernel 4 fits all three.
        if kernel_size >= 8 and dim > 4096:
            return 128
        return 256 if dim <= 8192 else 128
    if chunk > 128:
        # (16,16) 512:256 was a 512-row build that failed; the narrow
        # 8-query / 16-value build (dim 4096) kept it.
        return 512 if dim <= 4096 else 256
    return 512


def round_up(value: float, multiple: int) -> int:
    # The length cap comes from the prior's q99 and is a float; the lattice
    # must still hand the kernel an integer tile.
    return int(-(-value // multiple) * multiple)


def inverse_dots(chunk: int) -> int:
    """Batched MXU dots of one invert_triangular_matrix call.

    Mirrors compute_kda.invert_triangular_matrix: base 4x4 blocks, then levels
    that combine BLOCKS_PER_LEVEL (= 4) blocks at a time, each level being one
    product chain of length ceil(log2(4)) = 2 plus the two setup dots.
    """
    blocks_per_level = 4
    base = 4
    if chunk % HALO_ROWS:
        return 1  # chunk < 16: one HIGHEST-precision level
    level_sizes = [base]
    while level_sizes[-1] < chunk:
        level_sizes.append(min(level_sizes[-1] * blocks_per_level, chunk))

    def chain_levels(size: int) -> int:
        return max((size - 1).bit_length() - 1, 0)

    dots = chain_levels(level_sizes[0])
    dots = dots + 1 if dots else 0
    for lo, hi in itertools.pairwise(level_sizes):
        dots += chain_levels(hi // lo) + 2
    return dots


def chunk_legal(chunk: int, kernel_size: int) -> bool:
    """The wrapper's launch checks on compute_chunk_size."""
    if chunk <= 0 or chunk % HALO_ROWS or chunk <= kernel_size - 1:
        return False
    block = HALO_ROWS * 4
    while block < chunk:
        if chunk % block:
            return False
        block *= 4
    return True


def explicit_bytes(
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    tile: int,
) -> int:
    """The exact PER_SEQ scratch rings of one tile, in bytes.

    qkv / g / b / out are two-slot double buffers; the conv and recurrent
    checkpoints are five f32 buffers each (two in, two out, one carry). The b
    buffer is one f32 sublane row per linear row.
    """
    dim = 2 * n_kq * d_k + n_v * d_v
    gdim = n_v * d_k
    slots = 2
    vdim = n_v * d_v
    conv = (kernel_size - 1) * dim
    state = n_v * d_k * d_v
    aligned_nv = round_up(n_v, NUM_LANES)
    out_rows = tile + HALO_ROWS
    return (
        slots * tile * dim * 2
        + slots * tile * gdim * 2
        + slots * tile * aligned_nv * F32_BYTES
        + slots * out_rows * vdim * 2
        + (2 * slots + 1) * conv * F32_BYTES
        + (2 * slots + 1) * state * F32_BYTES
    )


# Note (david): a sequence's start row is uniformly distributed modulo
# SUBLANE_ALIGN (the metadata's `seq_start & (SUBLANE_ALIGN - 1)`), so its
# expected start misalignment is (SUBLANE_ALIGN - 1) / 2 rows. The runtime
# model has no per-sequence start, so the expected path adds this mean offset
# to every sampled length.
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
    pad_rows: float = 0.0,
) -> dict[str, float]:
    """The cost terms, given the exact tile count.

    Only `tiles` depends on how the packed batch is cut; `program` counts
    sequences, and `dma`, `state`, `conv` and `math` are all proportional to
    the token count. `pad` prices the rows a per-sequence tile reserves past
    the sequence's own last row. On an equal-length batch it is collinear with
    `tiles`; on a ragged one a large tile wastes rows on every short sequence,
    and that waste is what separates 64 from 512 (exact counts are offline-only;
    see kda_varlen_offline.exact_tile_step_pad).
    """
    dim = 2 * n_kq * d_k + n_v * d_v
    gdim = n_v * d_k
    vdim = n_v * d_v
    macs = num_tokens * n_v * (
        chunk * (3 * d_k + 2 * d_v)
        + chunk * chunk * inverse_dots(chunk)
    )
    return {
        "const": 1.0,
        "program": nseqs / 1e3,
        "tiles": tiles / 1e3,
        "dma": num_tokens * (dim + gdim + vdim) * 2 / COST_SCALE,
        "state": num_tokens * n_v * d_k * d_v / 1e12,
        "conv": num_tokens * kernel_size * dim / COST_SCALE,
        "math": macs / 1e13,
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

    The batch mean is a compile-time constant but the per-sequence split is
    not, so each base of flywheel_tpu/length_prior is evaluated at that mean
    (with the expected sublane misalignment added) and the per-sequence tile
    count is weighted by the base's traffic share, then scaled by the sequence
    count. The prior and its scaling are fixed here: a caller cannot substitute
    a different distribution. Exact per-length pricing is offline-only; see
    kda_varlen_offline.feature_terms_for_lengths.
    """
    if nseqs <= 0:
        raise ValueError(f"nseqs must be positive; got {nseqs}.")
    mean = num_tokens / nseqs
    bases = bases_at_mean(mean)
    expected_tiles = 0.0
    expected_pad = 0.0
    for base in bases:
        base_tiles, _base_steps = base.expected_tile_and_step(
            tile,
            chunk,
            offset=EXPECTED_ALIGN_OFFSET,
            capacity=num_tokens,
        )
        expected_tiles += base.weight * base_tiles
        # Rows reserved past the sequence's own rows: tile * E[tiles] minus
        # the rows actually occupied (the sampled length plus misalignment).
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
        pad_rows=nseqs * expected_pad,
    )


def _cap_len(*, num_tokens: int, nseqs: int) -> float:
    """The sequence length that caps the tile lattice: the prior's 99th
    percentile, scaled to the batch mean.

    This preserves the deployed lattice exactly: production has always
    installed `bases_at_mean(num_tokens / nseqs)` and capped by its q99, so
    switching to a batch-mean tile cap would change frozen picks. The cap is a
    compile-time constant because both the mean and the shared prior are. An
    offline grid that knows the realized split may cap by `max(lengths)` or by
    explicit bases instead (see kda_varlen_offline).
    """
    mean = num_tokens / nseqs
    return max(
        base.quantile(0.99, capacity=num_tokens)
        for base in bases_at_mean(mean)
    )


@dataclasses.dataclass(frozen=True)
class KdaBlockHeuristic:
    """Frozen cost weights and domain limits of one (device, dtype) table."""

    device: str
    dtype: str
    const: float
    program: float
    tiles: float
    dma: float
    state: float
    conv: float
    math: float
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

        Static inputs only: prices the unknown split averaged over the shared
        length prior scaled to the batch mean. Exact per-length pricing is
        offline-only; see kda_varlen_offline.feature_terms_for_lengths.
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
        """The predicted time of one candidate; lower is better."""
        terms = self.feature_terms(**kwargs)
        total = (
            self.const * terms["const"]
            + self.program * terms["program"]
            + self.tiles * terms["tiles"]
            + self.dma * terms["dma"]
            + self.state * terms["state"]
            + self.conv * terms["conv"]
            + self.math * terms["math"]
            + self.pad * terms["pad"]
        )
        explicit = explicit_bytes(
            n_kq=kwargs["n_kq"],
            n_v=kwargs["n_v"],
            d_k=kwargs["d_k"],
            d_v=kwargs["d_v"],
            kernel_size=kwargs["kernel_size"],
            tile=kwargs["tile"],
        )
        if explicit > TILE_STREAM_LIMIT:
            total *= SERIALIZED_FACTOR
        return total


# Note (david): fitted on TPU v6e bfloat16 KDA prefill from the 2026-11-18
# sweep's calibration cells (119 equal-length rows) plus the 2026-11-28 ragged
# selection (144 rows over 36 unequal-length cells), 263 measurements in all at
# benchmarks/linear_attention/distill_kda_block_heuristic.py. Eight terms, with
# `pad` pricing the rows a per-sequence tile reserves past its sequence's last
# row. Absolute (not normalized) cost fitted on the fast-regime rows only
# (explicit <= 21.5 MiB), nonnegative relative-error least squares; the cliff
# factor is the mean cliff/fast ratio. Fast-row MAPE 5.7%, max 34.2%,
# log-R^2 0.989. Policy regret on all 52 measured cells: mean 0.16%, max 7.41%
# (50/52 exact; the miss is one spiky 512-mean cell where the tail wants a
# 64-row chunk). Leave-one-cell-out refits keep the same numbers.
# heuristic-tool:begin kda TPU v6 bfloat16
TPU_V6_BF16 = KdaBlockHeuristic(
    device="TPU v6",
    dtype="bfloat16",
    const=0.08049131811715315,
    program=6.443745397667113,
    tiles=1.5297503371774142,
    dma=0.5655031674281756,
    state=199.29326234969514,
    conv=0.33659729764881946,
    math=65.29130638687904,
    pad=1.0738466008184924,
)
# heuristic-tool:end kda TPU v6 bfloat16

HEURISTICS: dict[tuple[str, str], KdaBlockHeuristic] = {
    (TPU_V6_BF16.device, TPU_V6_BF16.dtype): TPU_V6_BF16,
}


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
    """Whether the fitted weight table covers this prefill shape.

    Static inputs only: every argument is a compile-time constant. The mean
    length must land in the measured 256..131072 band; the per-sequence split
    is device data and is not consulted.
    """
    if device_name not in {device for device, _ in HEURISTICS}:
        return False
    if dtype not in {dt for _, dt in HEURISTICS}:
        return False
    if d_k != 128 or d_v != 128:
        return False
    if (n_kq, n_v) not in HEAD_PAIRS:
        return False
    if not 2 <= kernel_size <= HALO_ROWS + 1:
        return False
    if num_tokens <= 0 or nseqs <= 0:
        return False
    seq = num_tokens / nseqs
    if not 256 <= seq <= 131072:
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
    """The legal, VMEM-feasible (tile, chunk) lattice given the length cap.

    `cap_len` is the only length input: the wrapper never needs a tile longer
    than one padded sequence. Production passes the prior's q99 scaled to the
    batch mean (`candidates`); offline grids may pass the realized longest
    sequence or explicit bases (see kda_varlen_offline).
    """
    dim = 2 * n_kq * d_k + n_v * d_v
    out: list[tuple[int, int]] = []
    for chunk in PREFILL_CHUNKS:
        if not chunk_legal(chunk, kernel_size):
            continue
        cap = vmem_tile_cap(
            dim=dim, n_v=n_v, chunk=chunk, kernel_size=kernel_size
        )
        for tile in PREFILL_TILES:
            if tile % chunk or tile > cap:
                continue
            actual = min(
                tile, round_up(num_tokens, chunk), round_up(cap_len, chunk)
            )
            if actual < chunk:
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
    """The legal, VMEM-feasible (tile, chunk) lattice of one shape.

    Static inputs only: the length cap is the prior's q99 scaled to the batch
    mean (see `_cap_len`). Offline measurement and scoring grids that know the
    realized split use kda_varlen_offline.candidates_for_lengths /
    candidates_for_bases.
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


def choose_kda_block_config(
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
    """The cheapest legal (mixed_tile_size, compute_chunk_size), or None.

    Static inputs only: the per-sequence split is device data and is priced as
    an expectation over the shared length prior scaled to the batch mean. The
    lattice is capped by that prior's q99. An offline caller that knows the
    realized split prices it with kda_varlen_offline instead.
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


def resolve_kda_block_sizes(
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
    device_name: str | None = None,
    dtype: str = "bfloat16",
) -> tuple[int, int]:
    """The knobs the prefill kernel launches with.

    An explicit caller wins; otherwise the heuristic's pick, or the kernel
    defaults when the shape is outside the fitted domain. Every input is a
    compile-time constant; the per-sequence split is never read, and the
    unknown split is priced from the shared prior.
    """
    if mixed_tile_size is not None or compute_chunk_size is not None:
        return (
            DEFAULT_TILE if mixed_tile_size is None else mixed_tile_size,
            DEFAULT_CHUNK if compute_chunk_size is None else compute_chunk_size,
        )
    chosen = choose_kda_block_config(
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
    return chosen or (DEFAULT_TILE, DEFAULT_CHUNK)
