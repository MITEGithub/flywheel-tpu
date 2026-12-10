"""A distilled block-config heuristic for the dense backward kernel.

The tuned table in tuned_configs.json holds one measured optimum per exact
shape, each selected at a single fixed sequence length. Those entries are used
here only as candidate ranges and shape coverage; they are not labels for the
best config at another sequence length. The heuristic chooses a config as a
function of the sequence length.

The reduced candidate set follows the measured structure:

  fold region   seq in {512, 1024}: the single-block folded kernel with
                block_q = block_kv = seq, block_q_compute = seq,
                block_kv_compute = 256, two stages, and head_fold 8 when
                heads is divisible by 8 (else 4 when divisible by 4, else no
                config). The folded kernel keeps one head's (seq, seq) score
                tile live, so its time and VMEM grow with seq^2; the s4096
                fold probes exceed VMEM, and the s2048 fit probes lose to the
                split kernel by 0.35-20%. The cutoff is derived from the fit
                cells at seq 512, 2048 and 4096 plus this VMEM argument, not
                from any held-out cell.
  general region seq >= 2048: block_q = block_kv = block_q_compute in
                {1024, 2048} that divides seq, two stages, head_fold 1, and
                the measured kv compute tile rule: 256 for head_dim <= 128,
                and the legal tile nearest one 1024 x 1024 score tile for
                head_dim 256 (1024 at block_q 1024, 512 at block_q 2048),
                except that a noncausal d256 build at block_q 2048 takes the
                1024 tile from D256_KVC_1024_SEQ on.

Only the general region's block size is ranked by the cost model below; the
fold, kv-tile and fallback choices are discrete rules. The model prices the
work the backward does:

  compute   the five matrix products per score element, scaled by head_dim;
  vector    the exp2, mask and ds work per score element;
  mask      the causal-mask passes on the block-diagonal tiles only;
  dma       Q/dO/lse/dI loads, K/V loads and dQ/dK/dV stores;
  steps     one fixed cost per (head group, kv block, q block) step;
  tiles     one fixed cost per kv compute tile inside a step.

The weights in HEURISTICS are fitted on measured (shape, config, time)
triples as a function of seq, one weight per term, by nonnegative
relative-error least squares. The harness is
benchmarks/softmax_attention/distill_bwd_block_heuristic.py; the design
diagnostics and the held-out oracle are printed by its fit and report modes.
"""

import dataclasses
import math

from flywheel_tpu.softmax_attention.config import BlockSizes, MIN_NUM_STAGES

# Note (david): the table's measured lattice. It is candidate-range and
# cross-check material only: each entry was selected at one fixed sequence
# length, so it is not a label for another sequence length.
BLOCKS = (512, 1024, 2048)
KV_COMPUTE_BLOCKS = (256, 512, 1024)
FOLDS = (2, 4, 8, 16, 32)
# Note (david): the reduced candidate set the heuristic chooses from. The fold
# region is short-sequence only: the single-block folded kernel stages a
# (seq, seq) score tile per head, so VMEM and time grow with seq^2; the s4096
# fold probes exceed VMEM and the s2048 fit probes lose to the split kernel.
GENERAL_BLOCKS = (1024, 2048)
FOLD_SEQS = (512, 1024)
# Note (david): preference order; fold 4 is the fallback when 8 does not
# divide the head count, and no config is returned when neither does.
FOLD_BLOCKS = (8, 4)
FOLD_KV_COMPUTE = 256
NUM_STAGES = MIN_NUM_STAGES
# Note (david): at block_q 2048 a d256 noncausal step's score tile is nearest
# one 1024 x 1024 unit at kv compute 512, but the measured optimum shifts to
# 1024 from the fit seqs 10240/12288 (at 6144 tile 512 still wins by 1.3%).
# 8192 is the midpoint of that measured bracket.
D256_KVC_1024_SEQ = 8192
# Note (david): the live score tile of every measured optimum is at most one
# 1024 x 1024 f32 tile, which is the efficiency model's size unit.
SCORE_TILE_ELEMENTS = 1024 * 1024
# Note (david): one cost unit is a million score-element-depth products
# (compute) or a million score elements (vector, mask), a billion DMA bytes or
# one schedule step; the weights below convert them to the same time unit.
COST_SCALE = 1e9


@dataclasses.dataclass(frozen=True)
class BwdBlockHeuristic:
    """Frozen cost weights and domain limits of one (device, dtype) table.

    underfill / overflow price a score tile below and above
    SCORE_TILE_ELEMENTS; fold_underfill / fold_overflow do the same for the
    single-block folded kernel, whose size unit is one staged fold-head slice
    (fold * seq * head_dim elements per stage). d64_overflow adds spill
    pressure to a d64 score tile past d64_threshold times the unit.
    compute, vector, mask, dma, step and tile are the per-unit prices.
    """

    device: str
    dtype: str
    underfill: float
    overflow: float
    fold_underfill: float
    fold_overflow: float
    d64_overflow: float
    d64_threshold: float
    vector: float
    mask: float
    dma: float
    step: float
    tile: float
    # Note (david): the compute term's price. It is 1.0 in the seeded units;
    # the measured-triple fit estimates it together with the other weights.
    compute: float = 1.0

    def feature_terms(
        self,
        *,
        num_heads: int,
        seq_len: int,
        head_dim: int,
        causal: bool,
        fold: int,
        block_q: int,
        block_kv: int,
        block_kv_compute: int,
    ) -> dict[str, float]:
        """The nine cost-model terms of one candidate, before pricing.

        The model is linear in these terms, so a measured-triple fit prices
        them by nonnegative least squares. The penalty terms are the compute
        term times its unweighted score-tile penalty, so each fitted weight
        is exactly the corresponding penalty price.
        """
        num_q_blocks = seq_len // block_q
        num_kv_blocks = seq_len // block_kv
        steps, masked_steps = 0, 0
        for kv_block in range(num_kv_blocks):
            first_q = _first_visible_q_block(
                kv_block, block_q, block_kv, causal
            )
            steps += num_q_blocks - first_q
            if causal:
                for q_block in range(first_q, num_q_blocks):
                    last_kv = min(
                        num_kv_blocks - 1,
                        (q_block * block_q + block_q - 1) // block_kv,
                    )
                    if q_block * block_q < kv_block * block_kv + block_kv - 1:
                        masked_steps += 1
        groups = num_heads // fold
        compute = (
            num_heads * steps * block_q * block_kv * head_dim / COST_SCALE
        )
        vector = (
            num_heads * steps * block_q * block_kv / COST_SCALE
        )
        mask = (
            num_heads * masked_steps * block_q * block_kv / COST_SCALE
        )
        underfill = overflow = d64_overflow = 0.0
        if fold > 1:
            # The single-block kernel stages fold heads of q, do, k and v,
            # then writes fold heads of dq, dk and dv, once per group.
            dma = (
                num_heads
                * (14 * seq_len * head_dim + 8 * seq_len)
                / COST_SCALE
            )
            schedule_steps = groups
            kv_tiles = groups
            size = fold * seq_len * head_dim / SCORE_TILE_ELEMENTS
            underfill = compute / size
            overflow = compute * max(0.0, size - 1.0) ** 2
        else:
            # Per step: q, do, lse and di; per kv block: k and v; per q block:
            # dq; per kv block: dk and dv.
            bytes_per_group = (
                steps * block_q * (4 * head_dim + 8)
                + 8 * num_kv_blocks * block_kv * head_dim
                + 2 * num_q_blocks * block_q * head_dim
            )
            dma = groups * bytes_per_group / COST_SCALE
            schedule_steps = groups * steps
            kv_tiles = groups * steps * (block_kv / block_kv_compute)
            size = block_q * block_kv_compute / SCORE_TILE_ELEMENTS
            underfill = compute / size
            overflow = compute * max(0.0, size - 1.0) ** 2
            if head_dim == 64:
                d64_overflow = (
                    compute
                    * max(0.0, size - self.d64_threshold) ** 2
                )
        return {
            "compute": compute,
            "compute_underfill": underfill,
            "compute_overflow": overflow,
            "compute_d64_overflow": d64_overflow,
            "vector": vector,
            "mask": mask,
            "dma": dma,
            "steps": schedule_steps,
            "tiles": kv_tiles,
        }

    def cost(
        self,
        *,
        num_heads: int,
        seq_len: int,
        head_dim: int,
        causal: bool,
        fold: int,
        block_q: int,
        block_kv: int,
        block_kv_compute: int,
    ) -> float:
        """The time-unit cost of one candidate; lower is better."""
        terms = self.feature_terms(
            num_heads=num_heads,
            seq_len=seq_len,
            head_dim=head_dim,
            causal=causal,
            fold=fold,
            block_q=block_q,
            block_kv=block_kv,
            block_kv_compute=block_kv_compute,
        )
        return (
            self.compute * terms["compute"]
            + self.underfill * terms["compute_underfill"]
            + self.overflow * terms["compute_overflow"]
            + self.d64_overflow * terms["compute_d64_overflow"]
            + self.vector * terms["vector"]
            + self.mask * terms["mask"]
            + self.dma * terms["dma"]
            + self.step * terms["steps"]
            + self.tile * terms["tiles"]
        )


# Note (david): fitted on TPU v6e bfloat16 dense backward on 2026-11-23 from
# 180 measured (shape, config, median_ms) triples on 30 cells at seq
# 512..12288 (benchmarks/softmax_attention/distill_bwd_block_heuristic.py
# fit). Nonnegative relative-error ridge fit, d64 threshold gridded by
# leave-one-cell-out argmin regret. Design condition number 24.4; LOG-R2
# 0.993; LOSO argmin regret mean 0.82%, max 4.06%. The fit prices the score-
# element work (vector, mask) and DMA, and prices compute at zero: measured
# backward time tracks score elements per head, not head_dim. The fold
# penalties and the d64 spill term are inactive on the reduced lattice: the
# fold region is a discrete rule and the fit found no d64 spill signal.
# heuristic-tool:begin bwd TPU v6 bfloat16
TPU_V6_BF16 = BwdBlockHeuristic(
    device="TPU v6",
    dtype="bfloat16",
    compute=0.0,
    underfill=0.0,
    overflow=8.20098e-05,
    fold_underfill=0.1400,
    fold_overflow=0.0001,
    d64_overflow=0.0,
    d64_threshold=2.0,
    vector=3.2063894,
    mask=0.32083615,
    dma=0.037903559,
    step=0.00041590239,
    tile=0.0,
)
# heuristic-tool:end bwd TPU v6 bfloat16

HEURISTICS: dict[tuple[str, str], BwdBlockHeuristic] = {
    (TPU_V6_BF16.device, TPU_V6_BF16.dtype): TPU_V6_BF16,
}


@dataclasses.dataclass(frozen=True)
class BwdBlockCandidate:
    """One point of the measured lattice: (blocks, fold) plus its cost."""

    block_sizes: BlockSizes
    head_fold: int


def _first_visible_q_block(
    kv_block: int, block_q: int, block_kv: int, causal: bool
) -> int:
    """Smallest q block whose last row sees kv block kv_block."""
    if not causal:
        return 0
    return max(0, -((-(kv_block * block_kv - block_q + 1)) // block_q))


def _fits_domain(
    *,
    num_heads: int,
    q_seq_len: int,
    kv_seq_len: int,
    head_dim: int,
    head_dim_v: int,
    causal_offset: int,
    token_major: bool,
    device_name: str,
    dtype: str,
) -> bool:
    """Whether the reduced lattice covers this backward build.

    The sequence length need not be a power of two; only the block
    divisibility rules matter. A seq with no legal reduced-lattice point, or
    a short-seq fold with heads not divisible by 4, is handled by candidates()
    returning an empty list and choose_bwd_config returning None.
    """
    supported_devices = {device for device, _ in HEURISTICS}
    supported_dtypes = {dt for _, dt in HEURISTICS}
    return (
        device_name in supported_devices
        and dtype in supported_dtypes
        and not token_major
        and q_seq_len == kv_seq_len
        and causal_offset == 0
        and head_dim == head_dim_v
        and head_dim in (64, 128, 256)
        and 512 <= q_seq_len <= 16384
        and 1 <= num_heads <= 1024
    )


def _kv_compute_for(
    head_dim: int, block_q: int, seq_len: int, causal: bool
) -> int:
    """The measured kv compute tile rule for the general kernel.

    d <= 128 uses the smallest measured tile (256). d256 uses the legal tile
    nearest one 1024 x 1024 score tile per step: 1024 at block_q 1024 and 512
    at block_q 2048. A long noncausal d256 build at block_q 2048 moves to the
    1024 tile, which the fit seqs place from D256_KVC_1024_SEQ on.
    """
    if head_dim != 256:
        return 256
    if block_q > 1024 and not causal and seq_len >= D256_KVC_1024_SEQ:
        return 1024 if block_q % 1024 == 0 else 512
    target = SCORE_TILE_ELEMENTS // block_q
    legal = [
        tile
        for tile in KV_COMPUTE_BLOCKS
        if tile <= block_q and block_q % tile == 0
    ]
    return min(legal, key=lambda tile: (abs(tile - target), tile))


def candidates(
    *, num_heads: int, seq_len: int, head_dim: int, causal: bool = True
) -> list[BwdBlockCandidate]:
    """The reduced legal lattice points that fit this square shape.

    The fold region returns at most one rule-selected candidate. The general
    region returns at most one candidate per legal block size, with the kv
    compute tile fixed by the measured rule; only those candidates are ranked
    by the cost model. An empty list means the shape is outside the reduced
    lattice and the caller keeps its analytic fallback.
    """
    if seq_len in FOLD_SEQS:
        for fold in FOLD_BLOCKS:
            if num_heads % fold:
                continue
            return [
                BwdBlockCandidate(
                    block_sizes=BlockSizes(
                        block_q=seq_len,
                        block_kv=seq_len,
                        block_kv_compute=FOLD_KV_COMPUTE,
                        block_q_compute=seq_len,
                        num_stages=NUM_STAGES,
                    ),
                    head_fold=fold,
                )
            ]
        return []
    out: list[BwdBlockCandidate] = []
    for block in GENERAL_BLOCKS:
        if seq_len % block or block % 128:
            continue
        out.append(
            BwdBlockCandidate(
                block_sizes=BlockSizes(
                    block_q=block,
                    block_kv=block,
                    block_kv_compute=_kv_compute_for(
                        head_dim, block, seq_len, causal
                    ),
                    block_q_compute=block,
                    num_stages=NUM_STAGES,
                ),
                head_fold=1,
            )
        )
    return out


def choose_bwd_config(
    *,
    num_heads: int,
    q_seq_len: int,
    kv_seq_len: int,
    head_dim: int,
    head_dim_v: int,
    causal: bool,
    causal_offset: int,
    token_major: bool,
    device_name: str,
    dtype: str,
) -> tuple[BlockSizes, int] | None:
    """The cheapest reduced-lattice (BlockSizes, head_fold), or None.

    None means the build is outside the reduced domain (another device, dtype
    or layout, a rectangular, GQA or offset build, an over-long seq, a seq
    without a legal block size, or a short-seq fold whose head count is not
    divisible by 4); the caller keeps its analytic fallback.
    """
    if not _fits_domain(
        num_heads=num_heads,
        q_seq_len=q_seq_len,
        kv_seq_len=kv_seq_len,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        causal_offset=causal_offset,
        token_major=token_major,
        device_name=device_name,
        dtype=dtype,
    ):
        return None
    points = candidates(
        num_heads=num_heads,
        seq_len=q_seq_len,
        head_dim=head_dim,
        causal=causal,
    )
    if not points:
        return None
    if len(points) == 1:
        # Note (david): the fold region, and a general seq with only one legal
        # block size, are discrete rules rather than cost rankings.
        only = points[0]
        return only.block_sizes, only.head_fold
    model = HEURISTICS[(device_name, dtype)]
    best: BwdBlockCandidate | None = None
    best_cost = math.inf
    for candidate in points:
        block_sizes = candidate.block_sizes
        cost = model.cost(
            num_heads=num_heads,
            seq_len=q_seq_len,
            head_dim=head_dim,
            causal=causal,
            fold=candidate.head_fold,
            block_q=block_sizes.block_q,
            block_kv=block_sizes.block_kv,
            block_kv_compute=block_sizes.block_kv_compute,
        )
        # Note (david): candidates are generated in a fixed order, so the
        # strict comparison makes the pick deterministic across runs.
        if cost < best_cost:
            best, best_cost = candidate, cost
    if best is None:
        return None
    return best.block_sizes, best.head_fold
