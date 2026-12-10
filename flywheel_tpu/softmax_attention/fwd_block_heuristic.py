"""Host-side block heuristic for the dense forward kernel.

Dense forward builds that miss the tuned table take their block sizes, head
fold, qkv layout and transposed-PV flag from here. The rule is calibrated on
TPU v6e bfloat16 dense square attention: 30 screened shapes over 512..16384
tokens, head_dim 64/128/256, head-major and token-major MHA, and a head-major
heads-outer GQA family at d256.

Head fold
---------
A fold groups head_fold heads into one physical query block. The folded
kernel stages fold * block_q rows of f32 accumulators, so the measured
compile-time envelopes are

    head-major:  fold * q_block * head_dim <= 2^20 (d64: 2^19)
    token-major: fold * seq_len * head_dim <= 2^19

and head-major folds fill that envelope below 1024 tokens: at d64, fold 8
at 1024 and fold 4 at 1536/2048 when causal. Above 1024 tokens only causal
d64 and d128 keep folding. Three measured cliffs bound the rule: noncausal
head-major d64 at seq 2048 measured fold 4 at 2.0x fold 1, d256 folds are
within noise at 1024 and 2.2% slower at 2048, and the d64 cap is fold 8.
Token-major d64 is held at fold 2 when non-causal and seq_len >= 2048, while
token-major causal d64 at 4096 measured fold 8 at 3.47x fold 2. Fold > 1
also keeps the kernel's structural rules: a non-lane-paired fold needs
q_block == kv_block == seq_len, GQA and heads-outer builds stay unfolded,
and the fold divides the per-row head count.

Cost model
----------
With the fold fixed by that rule the remaining knobs are the q and kv
compute tiles. The screen measured a per-family log-time factor for the
non-default tile:

    score = qc_log_efficiency[family]   if q_cblock == 512
          + kvc_log_efficiency[family]  if kv_cblock == 256

Both are relative to the q_cblock=256, kv_cblock=512 baseline, so a shape's
own intercept cancels and the least score wins. The block pair itself is the
analytic rule's: the whole sequence up to 2048 tokens, the largest dividing
block above it, halved for long causal token-major d64.

Calibration is required. A chip, dtype or family without an entry returns
None and the caller keeps its analytic fallback.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from collections.abc import Sequence

from ..core.tpu import NUM_LANES, NUM_SUBLANES
from flywheel_tpu.length_prior import (
    LengthBase,
    bases_at_mean,
    bases_at_mean_given_max,
)

# The analytic dense rule's largest q/kv block.
MAX_BLOCK = 2048
# The screened sequence domain, in padded tokens.
MIN_SEQ_LEN = 512
MAX_SEQ_LEN = 16384
# A head-major fold only paid off up to this sequence length; at 2048 the
# measured fold 8 was 1.74x fold 1.
HEAD_MAJOR_FOLD_MAX_SEQ = 1024
# Measured compile-time VMEM envelope on fold * rows * head_dim (d64 only;
# d128/d256 use the 2^20 head-major envelope in fold_elems_limit).
TOKEN_MAJOR_FOLD_ELEMS = 1 << 19
# The long causal token-major d64 build halves its q block.
TOKEN_MAJOR_D64_HALVE_SEQ = 4096
# d64 folds above 8 hit the accumulator envelope; token-major non-causal
# builds from 2048 tokens measured fold 4 at 2.10x fold 2.
TOKEN_MAJOR_D64_FOLD_CAP = 8
TOKEN_MAJOR_D64_NONCAUSAL_CAP = 2
TOKEN_MAJOR_NONCAUSAL_CAP_SEQ = 2048
# Head-major d64 uses the seq_minor layout with a transposed PV.
SEQ_MINOR_HEAD_DIM = 64
# The compute-tile lattice the screen left in play.
Q_CBLOCKS = (256, 512)
KV_CBLOCKS = (512,)
SMALL_KV_CBLOCKS = (256,)
SMALL_KV_FROM_HEAD_DIM = 128
NUM_STAGES = 2
FOLD_VALUES = (1, 2, 4, 8, 16)


@dataclasses.dataclass(frozen=True)
class FwdBlockConfig:
    """One dense forward build's tiles and physical layout."""

    block_q: int
    block_kv: int
    block_q_compute: int
    block_kv_compute: int
    num_stages: int
    head_fold: int
    qkv_layout: str
    transposed_pv: bool


@dataclasses.dataclass(frozen=True)
class FwdCostConstants:
    """The chip's fitted per-family compute-tile factors.

    qc_log_efficiency lists (family, log factor) for q_cblock=512 against
    q_cblock=256; kvc_log_efficiency lists (family, log factor) for
    kv_cblock=256 against kv_cblock=512. A family missing from the qc table
    is uncalibrated and the heuristic declines it; a d>=128 family also
    needs its kvc entry because the small kv tile is a candidate there.
    """

    qc_log_efficiency: tuple[tuple[str, float], ...]
    kvc_log_efficiency: tuple[tuple[str, float], ...] = ()
    calibrated_on: str = ""

    def qc_log_factor(self, family: str) -> float:
        return dict(self.qc_log_efficiency).get(family, 0.0)

    def kvc_log_factor(self, family: str) -> float:
        return dict(self.kvc_log_efficiency).get(family, 0.0)

    def is_calibrated(self, family: str, head_dim: int) -> bool:
        if not any(name == family for name, _ in self.qc_log_efficiency):
            return False
        if head_dim >= SMALL_KV_FROM_HEAD_DIM:
            return any(name == family for name, _ in self.kvc_log_efficiency)
        return True


# Shipped table: TPU v6e bfloat16 dense forward, screened 2026-11-22 and
# refitted on the rule-pruned lattice with the 1536/3072 interpolation cells
# on 2026-11-23.
CALIBRATION: dict[str, dict[str, FwdCostConstants]] = {
    "TPU v6e": {
        "bfloat16": FwdCostConstants(
            qc_log_efficiency=(
                ("hm_c0_d64", -0.055163),
                ("hm_c1_d64", -0.090619),
                ("hm_d128", 0.024860),
                ("hm_d256", 0.035403),
                ("tm_c0_d64", 0.016510),
                ("tm_c1_d64", -0.322153),
                ("tm_d128", -0.001033),
                ("tm_d256", 0.017224),
            ),
            kvc_log_efficiency=(
                ("hm_d128", -0.006390),
                ("hm_d256", -0.016501),
                ("tm_d128", -0.039844),
                ("tm_d256", -0.012316),
            ),
            calibrated_on=(
                "TPU v6e bfloat16 dense forward, screened 2026-11-22,"
                " refitted 2026-11-23"
            ),
        ),
    },
}
_WARNED: set[tuple[str, str]] = set()


def _warn_once(chip: str, dtype: str) -> None:
    key = (chip, dtype)
    if key in _WARNED:
        return
    _WARNED.add(key)
    warnings.warn(
        f"the dense forward block heuristic has no calibrated constants for"
        f" {chip} / {dtype}; the analytic block sizes pick the config."
        " See benchmarks/softmax_attention/distill_fwd_block_heuristic.py to"
        " measure and add an entry.",
        stacklevel=3,
    )


def get_fwd_cost_constants(
    chip: str, dtype: str
) -> FwdCostConstants | None:
    """The chip and dtype's fitted factors, or None for the analytic rule.

    No warning is issued while CALIBRATION is empty: that is the feature's
    dormant state, not a missing entry.
    """
    table = CALIBRATION.get(chip)
    constants = None if table is None else table.get(dtype)
    if constants is None and CALIBRATION:
        _warn_once(chip, dtype)
    return constants


def effect_family(token_major: bool, head_dim: int, causal: bool) -> str:
    """The config-effect family: causality at d64, dimension elsewhere.

    The d128/d256 non-causal families were never screened; the production
    domain declines them rather than share a causal family's factors.
    """
    if head_dim == SEQ_MINOR_HEAD_DIM:
        return (
            ("tm" if token_major else "hm")
            + ("_c1" if causal else "_c0")
            + "_d64"
        )
    return ("tm" if token_major else "hm") + f"_d{head_dim}"


def fold_elems_limit(head_dim: int) -> int:
    """The measured compile-time VMEM ceiling on fold * rows * head_dim."""
    return 1 << 19 if head_dim == SEQ_MINOR_HEAD_DIM else 1 << 20


def is_lane_paired(token_major: bool, head_dim: int) -> bool:
    """Token-major d64 pairs two heads on the 128-lane axis."""
    return token_major and head_dim % NUM_LANES != 0


def clamp_fold(value: int, heads: int) -> int:
    """Largest power-of-two fold at most value that divides heads."""
    fold = 1
    for candidate in FOLD_VALUES:
        if candidate <= value and heads % candidate == 0:
            fold = candidate
    return fold


def largest_block(seq_len: int, max_block: int = MAX_BLOCK) -> int:
    """The analytic dense q/kv block for one sequence axis.

    A dense axis no longer than max_block is one whole-axis block; a longer
    axis takes the largest usual FWD block dividing it. The kernel requires a
    multiple of 128 that divides the axis.
    """
    if seq_len <= max_block:
        if seq_len % NUM_LANES:
            raise ValueError(
                f"dense seq_len {seq_len} is not a multiple of {NUM_LANES}"
            )
        return seq_len
    for block in (2048, 1024, 512, 256, 128):
        if block <= max_block and seq_len % block == 0:
            return block
    raise ValueError(
        f"no block below {max_block} divides seq_len {seq_len}"
    )


def dense_q_block(
    token_major: bool, seq_len: int, head_dim: int, causal: bool
) -> int:
    """The block pair both axes use: the analytic rule plus the d64 halving."""
    q_block = largest_block(seq_len)
    if (
        token_major
        and head_dim == SEQ_MINOR_HEAD_DIM
        and causal
        and seq_len >= TOKEN_MAJOR_D64_HALVE_SEQ
    ):
        q_block //= 2
    return q_block


def fold_is_legal(
    *,
    token_major: bool,
    head_dim: int,
    num_heads: int,
    num_kv_heads: int,
    heads_outer_batch: int | None,
    q_block: int,
    kv_block: int,
    seq_len: int,
    fold: int,
) -> bool:
    """The kernel's structural fold rules (dispatch.get_kernel)."""
    lane_paired = is_lane_paired(token_major, head_dim)
    if lane_paired and fold % 2:
        return False
    if fold <= 1:
        return True
    if num_kv_heads != num_heads:
        return False
    if heads_outer_batch is not None:
        return False
    if num_heads % fold:
        return False
    if lane_paired:
        return True
    return q_block == kv_block == seq_len


def fold_for(
    *,
    token_major: bool,
    seq_len: int,
    head_dim: int,
    causal: bool,
    num_heads: int,
    num_kv_heads: int,
    heads_outer_batch: int | None,
    q_block: int,
) -> int:
    """The measured fold regime, clamped to structural and VMEM legality."""
    if token_major:
        want = min(
            TOKEN_MAJOR_D64_FOLD_CAP,
            TOKEN_MAJOR_FOLD_ELEMS // (seq_len * head_dim),
        )
        if head_dim == SEQ_MINOR_HEAD_DIM:
            want = max(want, 2)
            if not causal and seq_len >= TOKEN_MAJOR_NONCAUSAL_CAP_SEQ:
                want = min(want, TOKEN_MAJOR_D64_NONCAUSAL_CAP)
        fold = clamp_fold(want, num_heads)
        if is_lane_paired(token_major, head_dim) and fold % 2:
            # The kernel bumps an odd fold to the minimal pair.
            fold = 2 if num_heads % 2 == 0 else 1
    else:
        # Head-major folds fill the measured accumulator envelope: d64 up to
        # 2^19, d128/d256 up to 2^20. The structural q_block == seq_len rule
        # then limits long sequences to fold 1 anyway. Above 1024 tokens only
        # causal d64 and d128 keep folding: noncausal d64 at 2048 measured
        # fold 4 at 2.0x fold 1, and d256 folds are within noise at 1024 and
        # 2.2% slower at 2048.
        if (
            seq_len <= HEAD_MAJOR_FOLD_MAX_SEQ
            or (head_dim == SEQ_MINOR_HEAD_DIM and causal)
            or head_dim == 128
        ):
            cap = (
                TOKEN_MAJOR_D64_FOLD_CAP
                if head_dim == SEQ_MINOR_HEAD_DIM
                else 16
            )
            want = min(
                cap, fold_elems_limit(head_dim) // (q_block * head_dim)
            )
        else:
            want = 1
        fold = clamp_fold(want, num_heads)
    while fold > 1 and fold * q_block * head_dim > fold_elems_limit(head_dim):
        fold //= 2
    if not fold_is_legal(
        token_major=token_major,
        head_dim=head_dim,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        heads_outer_batch=heads_outer_batch,
        q_block=q_block,
        kv_block=q_block,
        seq_len=seq_len,
        fold=fold,
    ):
        return 1
    return fold


def candidate_configs(
    *,
    token_major: bool,
    num_heads: int,
    num_kv_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool,
    heads_outer_batch: int | None = None,
) -> tuple[FwdBlockConfig, ...]:
    """The rule's legal (block pair, fold, q tile, kv tile, layout) lattice.

    The block pair and layout are fixed by the shape, the fold by the
    measured regime rule, and only the compute tiles vary.
    """
    q_block = dense_q_block(token_major, seq_len, head_dim, causal)
    fold = fold_for(
        token_major=token_major,
        seq_len=seq_len,
        head_dim=head_dim,
        causal=causal,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        heads_outer_batch=heads_outer_batch,
        q_block=q_block,
    )
    layout = (
        "seq_minor"
        if not token_major and head_dim == SEQ_MINOR_HEAD_DIM
        else "head_dim_minor"
    )
    kv_cblocks = KV_CBLOCKS
    if head_dim >= SMALL_KV_FROM_HEAD_DIM:
        kv_cblocks = KV_CBLOCKS + SMALL_KV_CBLOCKS
    out: list[FwdBlockConfig] = []
    for q_cblock in Q_CBLOCKS:
        if 2 * q_cblock > q_block or q_block % q_cblock:
            continue
        for kv_cblock in kv_cblocks:
            if q_block % kv_cblock:
                continue
            out.append(FwdBlockConfig(
                block_q=q_block,
                block_kv=q_block,
                block_q_compute=q_cblock,
                block_kv_compute=kv_cblock,
                num_stages=NUM_STAGES,
                head_fold=fold,
                qkv_layout=layout,
                transposed_pv=layout == "seq_minor",
            ))
    return tuple(out)


def config_features(
    q_cblock: int, kv_cblock: int, family: str
) -> dict[str, float]:
    """The fit's features: one indicator per non-default compute tile."""
    features: dict[str, float] = {}
    if q_cblock == 512:
        features[f"qc|{family}"] = 1.0
    if kv_cblock == 256:
        features[f"kvc|{family}"] = 1.0
    return features


def config_score(
    config: FwdBlockConfig, family: str, constants: FwdCostConstants
) -> float:
    """The relative log cost of one candidate; the shape intercept cancels."""
    score = 0.0
    if config.block_q_compute == 512:
        score += constants.qc_log_factor(family)
    if config.block_kv_compute == 256:
        score += constants.kvc_log_factor(family)
    return score


def _in_domain(
    *,
    num_heads: int,
    num_kv_heads: int,
    seqlen_q: int,
    seqlen_kv: int,
    head_dim: int,
    head_dim_v: int,
    causal: bool,
    token_major: bool,
    kernel_batch: int | None,
    heads_outer_batch: int | None,
    return_lse: bool,
    has_sinks: bool,
    varlen_max_seqlen_kv: int | None,
    window_size: tuple[int, int],
    causal_offset: int,
    softcap: float,
) -> bool:
    """Whether the screened domain covers this dense build."""
    if return_lse or has_sinks:
        return False
    if varlen_max_seqlen_kv is not None:
        return False
    if window_size != (-1, -1) or causal_offset != 0 or softcap != 0.0:
        return False
    if head_dim != head_dim_v or head_dim not in (64, 128, 256):
        return False
    if seqlen_q != seqlen_kv:
        return False
    if seqlen_q % NUM_LANES:
        return False
    if not MIN_SEQ_LEN <= seqlen_q <= MAX_SEQ_LEN:
        return False
    # Only d64 non-causal builds were screened.
    if not causal and head_dim != SEQ_MINOR_HEAD_DIM:
        return False
    if num_heads < 1 or num_kv_heads < 1:
        return False
    if token_major:
        if kernel_batch is None or kernel_batch < 1:
            return False
        if heads_outer_batch is not None:
            return False
        # The kernel's lane pairing bumps an odd fold to 2.
        if head_dim == SEQ_MINOR_HEAD_DIM and num_heads % 2:
            return False
        if num_heads != num_kv_heads:
            return False
        return True
    if heads_outer_batch is not None:
        # The only screened GQA family is head-major heads-outer d256.
        if num_heads == num_kv_heads or head_dim != 256:
            return False
        if heads_outer_batch < 1:
            return False
        if num_heads % heads_outer_batch or num_kv_heads % heads_outer_batch:
            return False
        return True
    # Plain GQA without the heads-outer fold was never screened.
    return num_heads == num_kv_heads


def choose_fwd_block_config(
    *,
    num_heads: int,
    num_kv_heads: int,
    seqlen_q: int,
    seqlen_kv: int,
    head_dim: int,
    head_dim_v: int,
    causal: bool,
    token_major: bool,
    kernel_batch: int | None,
    heads_outer_batch: int | None,
    return_lse: bool,
    varlen_max_seqlen_kv: int | None,
    window_size: tuple[int, int],
    causal_offset: int,
    softcap: float,
    has_sinks: bool,
    chip: str,
    dtype: str,
) -> FwdBlockConfig | None:
    """The heuristic's config for one dense forward build, or None.

    None means the build is outside the screened domain or the chip/dtype has
    no calibrated constants; the caller keeps its analytic block sizes.
    """
    if not _in_domain(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seqlen_q=seqlen_q,
        seqlen_kv=seqlen_kv,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        causal=causal,
        token_major=token_major,
        kernel_batch=kernel_batch,
        heads_outer_batch=heads_outer_batch,
        return_lse=return_lse,
        has_sinks=has_sinks,
        varlen_max_seqlen_kv=varlen_max_seqlen_kv,
        window_size=window_size,
        causal_offset=causal_offset,
        softcap=softcap,
    ):
        return None
    constants = get_fwd_cost_constants(chip, dtype)
    if constants is None:
        return None
    family = effect_family(token_major, head_dim, causal)
    if not constants.is_calibrated(family, head_dim):
        return None
    candidates = candidate_configs(
        token_major=token_major,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len=seqlen_q,
        head_dim=head_dim,
        causal=causal,
        heads_outer_batch=heads_outer_batch,
    )
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda config: (
            config_score(config, family, constants),
            -config.block_q_compute,
            -config.block_kv_compute,
        ),
    )


# ---------------------------------------------------------------------------
# Ragged (varlen) prefill
# ---------------------------------------------------------------------------
# The per-sequence schedule in flywheel_tpu/softmax_attention/schedule.py cuts
# each sequence into its own q blocks, aligned down to the HBM bf16 tile grid,
# and lets each q block run its kv blocks only up to that block's causal
# frontier. Unlike the dense model above, the tile, program and pad counts are
# per-sequence, so a ragged batch has to be priced sequence by sequence; the
# runtime only knows the batch mean, so it averages those counts over the
# shared length prior instead.
#
# The weights are fitted by nonnegative relative-error least squares on ragged
# v6e bf16 measurements, in the same additive absolute-time form as the GDN and
# KDA heuristics. The reduced lattice and the feature derivations are in
# flywheel-tpu-history/fwd-varlen-design.md.

# Note (zhixuan): v6e aligns each sequence to an 8-row HBM tile; v7x uses 16.
VARLEN_SUBLANE_ALIGN = NUM_SUBLANES
# Note (zhixuan): sequence starts are uniform across the tile, so the expected
# offset is 3.5 rows.
VARLEN_EXPECTED_ALIGN_OFFSET = (VARLEN_SUBLANE_ALIGN - 1) / 2.0
# Note (zhixuan): spans below 512 cannot hold two 256-row compute tiles.
VARLEN_SPANS = (2048, 1024, 512)
VARLEN_Q_CBLOCKS = (512, 256)
VARLEN_KV_CBLOCKS = (512, 256)
# Note (zhixuan): the dense screen found the 256-row KV tile useful only at
# head dimensions of 128 and above.
VARLEN_SMALL_KV_FROM_HEAD_DIM = 128
VARLEN_NUM_STAGES = 2
# Note (zhixuan): these bounds are the 27 measured cells. Prices outside them
# are not supported, so the chooser declines.
VARLEN_MIN_MEAN = 512.0
VARLEN_MAX_MEAN = 8192.0
VARLEN_MIN_NSEQS = 4
VARLEN_MAX_NSEQS = 64
VARLEN_MAX_SEQLEN = 131072
VARLEN_MAX_TOKENS = 131072
VARLEN_WEIGHT_SCALE = 1e9
VARLEN_MATH_SCALE = 1e11
# Note (zhixuan): one joint exponent cannot represent both effects. d128 pays
# for smaller tiles, while d128 and d256 separately prefer wider spans.
VARLEN_WIDTH_BETA = {64: 0.0, 128: 0.1, 256: 0.0}
VARLEN_SPAN_BETA = {64: 0.0, 128: -0.2, 256: -0.6}
# Note (zhixuan): the shared fold table uses the TPU generation, while this
# calibration is v6e. A fixed key keeps host plans and TPU runtime identical.
VARLEN_FOLD_DEVICE = "TPU v6"
# Note (zhixuan): the shared table only measured d128. On d64 and d256,
# causal folds 8 and 2 were 30-40% faster than fold 1 at spans 512 and 1024.
VARLEN_MEASURED_FOLD = {
    (64, 512): 8,
    (64, 1024): 2,
    (256, 512): 8,
    (256, 1024): 2,
}


def _pow2_ceil(value: float) -> int:
    """Smallest power of two >= value (value > 0)."""
    integer = max(1, int(value))
    return 1 << (integer - 1).bit_length()


def varlen_fold_for(
    *,
    span: int,
    causal: bool,
    num_heads: int,
    head_dim: int,
    head_dim_v: int,
) -> int:
    """The measured varlen head fold for a square block of span rows."""
    # Note (zhixuan): dispatch imports this module while loading, so this
    # lookup stays local to avoid that import cycle.
    from flywheel_tpu.softmax_attention.dispatch import (
        TUNED_VARLEN_FWD_HEAD_FOLD,
    )

    if head_dim_v != head_dim:
        return 1
    device_table = TUNED_VARLEN_FWD_HEAD_FOLD.get(VARLEN_FOLD_DEVICE, {})
    fold = VARLEN_MEASURED_FOLD.get((head_dim, span), 0) if causal else 0
    if not fold:
        fold = device_table.get((head_dim, span, causal), 1)
    while fold > 1 and num_heads % fold:
        fold //= 2
    return fold


def varlen_candidates(
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    head_dim_v: int,
    causal: bool,
    max_seqlen: int,
    padded_total: int,
) -> tuple[FwdBlockConfig, ...]:
    """The reduced varlen lattice of one shape, largest span first.

    Blocks stay square because folding requires it and rectangular blocks were
    not measured. The span cap follows the analytic default.
    """
    if max_seqlen <= 0 or padded_total <= 0:
        return ()
    span_cap = min(padded_total, _pow2_ceil(max_seqlen))
    kv_cblocks = (
        VARLEN_KV_CBLOCKS
        if head_dim >= VARLEN_SMALL_KV_FROM_HEAD_DIM
        else (VARLEN_KV_CBLOCKS[0],)
    )
    out: list[FwdBlockConfig] = []
    seen: set[tuple[int, int, int, int, int]] = set()
    for span in VARLEN_SPANS:
        if span > span_cap:
            continue
        fold = varlen_fold_for(
            span=span,
            causal=causal,
            num_heads=num_heads,
            head_dim=head_dim,
            head_dim_v=head_dim_v,
        )
        if fold > 1 and (
            num_kv_heads != num_heads
            or num_heads % fold
            or fold * span * head_dim > fold_elems_limit(head_dim)
        ):
            fold = 1
        for q_cblock in VARLEN_Q_CBLOCKS:
            if 2 * q_cblock > span or span % q_cblock:
                continue
            for kv_cblock in kv_cblocks:
                if span % kv_cblock:
                    continue
                key = (span, q_cblock, kv_cblock, fold, VARLEN_NUM_STAGES)
                if key in seen:
                    continue
                seen.add(key)
                out.append(
                    FwdBlockConfig(
                        block_q=span,
                        block_kv=span,
                        block_q_compute=q_cblock,
                        block_kv_compute=kv_cblock,
                        num_stages=VARLEN_NUM_STAGES,
                        head_fold=fold,
                        qkv_layout="head_dim_minor",
                        transposed_pv=False,
                    )
                )
    return tuple(out)


def _varlen_seq_counts(
    *,
    length: float,
    delta: float,
    block_q: int,
    block_kv: int,
    block_kv_compute: int,
    causal: bool,
) -> tuple[float, float, float, float]:
    """One sequence's (q blocks, kv tiles, live compute tiles, q pad rows).

    Mirrors schedule.py's per-seq schedule. The sequence covers
    padded = length + delta rows in m = ceil(padded / block_q) q blocks.
    For causal masking, block j sees the sequence's kv frontier through row
    (j+1) * block_q - delta (relative to the sequence), so the first m-1
    blocks each load a whole multiple of the block and only the last load is
    partial; because block_q is a multiple of block_kv, that telescopes to
    g * m(m-1)/2 + ceil(padded / block_kv) with g = block_q / block_kv.
    Non-causal blocks all reach the sequence end.
    """
    if length <= 0:
        return 0.0, 0.0, 0.0, 0.0
    if block_q % block_kv or block_q % block_kv_compute:
        raise ValueError(
            f"block_q={block_q} must be a multiple of block_kv={block_kv}"
            f" and block_kv_compute={block_kv_compute}."
        )
    padded = length + delta
    blocks = math.ceil(padded / block_q)
    q_pad = blocks * block_q - padded
    if causal:
        g_kv = block_q // block_kv
        g_compute = block_q // block_kv_compute
        triangle = blocks * (blocks - 1) / 2.0
        tiles = g_kv * triangle + math.ceil(padded / block_kv)
        live = g_compute * triangle + math.ceil(padded / block_kv_compute)
    else:
        tiles = blocks * math.ceil(padded / block_kv)
        live = blocks * math.ceil(padded / block_kv_compute)
    return float(blocks), float(tiles), float(live), float(q_pad)


def _varlen_width(
    head_dim: int, block_q: int, q_cblock: int, block_kv: int, kv_cblock: int
) -> float:
    """The measured compute-tile and span efficiency factor of one candidate.

    The two effects are separate: the tile-area term prices smaller compute
    tiles, the span term prices the block height. The reference tile is
    512 x 512 and the reference span 1024; the constants at the reference
    only shift the mma price, so they are harmless.
    """
    tile_log2 = math.log2(512.0 / q_cblock) + math.log2(512.0 / kv_cblock)
    span_log2 = math.log2(block_q / 1024.0)
    tile_beta = VARLEN_WIDTH_BETA.get(head_dim, 0.0)
    span_beta = VARLEN_SPAN_BETA.get(head_dim, 0.0)
    return math.exp(tile_beta * tile_log2 + span_beta * span_log2)


def _varlen_linear_terms(
    *,
    num_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    head_fold: int,
    block_q: int,
    block_kv: int,
    block_q_compute: int,
    block_kv_compute: int,
    q_blocks: float,
    tiles: float,
    live: float,
    q_pad: float,
) -> dict[str, float]:
    """The eight cost terms of one varlen candidate.

    Note (zhixuan): tiles are not divided by fold. Doing so over-rewarded the
    small spans whose fold benefit is already represented by the span choice.
    """
    groups = num_heads / head_fold
    width = _varlen_width(
        head_dim, block_q, block_q_compute, block_kv, block_kv_compute
    )
    return {
        "const": 1.0,
        "program": groups * q_blocks / 1e3,
        "tiles": num_heads * tiles / 1e3,
        "q_dma": num_tokens * num_heads * head_dim / VARLEN_WEIGHT_SCALE,
        "kv_dma": tiles * block_kv * num_kv_heads * head_dim
        / VARLEN_WEIGHT_SCALE,
        "mma": 2.0
        * num_heads
        * head_dim
        * block_q
        * block_kv_compute
        * live
        * width
        / VARLEN_MATH_SCALE,
        "pad": q_pad * num_heads * head_dim / VARLEN_WEIGHT_SCALE,
        "processed": q_blocks * block_q * num_heads / VARLEN_WEIGHT_SCALE,
    }


def varlen_feature_terms_for_lengths(
    *,
    lengths: Sequence[int],
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    config: FwdBlockConfig,
    causal: bool,
) -> dict[str, float]:
    """The cost-model terms of a candidate for known ragged lengths."""
    lengths = tuple(int(length) for length in lengths)
    if any(length < 0 for length in lengths):
        raise ValueError("lengths must be non-negative.")
    start = 0
    q_blocks = tiles = live = q_pad = 0.0
    for length in lengths:
        delta = start % VARLEN_SUBLANE_ALIGN
        seq = _varlen_seq_counts(
            length=length,
            delta=delta,
            block_q=config.block_q,
            block_kv=config.block_kv,
            block_kv_compute=config.block_kv_compute,
            causal=causal,
        )
        q_blocks += seq[0]
        tiles += seq[1]
        live += seq[2]
        q_pad += seq[3]
        start += length
    return _varlen_linear_terms(
        num_tokens=start,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        head_fold=config.head_fold,
        block_q=config.block_q,
        block_kv=config.block_kv,
        block_q_compute=config.block_q_compute,
        block_kv_compute=config.block_kv_compute,
        q_blocks=q_blocks,
        tiles=tiles,
        live=live,
        q_pad=q_pad,
    )


def varlen_expected_feature_terms(
    *,
    num_tokens: int,
    nseqs: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    config: FwdBlockConfig,
    causal: bool,
    bases: tuple[LengthBase, ...] | None = None,
    count: int = 128,
) -> dict[str, float]:
    """The cost-model terms averaged over the shared length prior.

    The runtime knows only num_tokens and nseqs, so each prior shape is
    scaled to the batch mean and its 128 equal-mass quantiles are priced with
    the expected tile-grid misalignment, then scaled by the sequence count.
    """
    if nseqs <= 0 or num_tokens <= 0:
        raise ValueError(
            f"need positive num_tokens and nseqs; got {num_tokens=}, {nseqs=}."
        )
    mean = num_tokens / nseqs
    if bases is None:
        bases = bases_at_mean(mean)
    expected = [0.0, 0.0, 0.0, 0.0]
    for base in bases:
        base_counts = [0.0, 0.0, 0.0, 0.0]
        for component in base.components:
            quantiles = component.quantiles(
                capacity=num_tokens, count=count
            )
            component_counts = [0.0, 0.0, 0.0, 0.0]
            for length in quantiles:
                seq = _varlen_seq_counts(
                    length=length,
                    delta=VARLEN_EXPECTED_ALIGN_OFFSET,
                    block_q=config.block_q,
                    block_kv=config.block_kv,
                    block_kv_compute=config.block_kv_compute,
                    causal=causal,
                )
                for index in range(4):
                    component_counts[index] += seq[index] / count
            for index in range(4):
                base_counts[index] += component.weight * component_counts[index]
        for index in range(4):
            expected[index] += base.weight * base_counts[index]
    return _varlen_linear_terms(
        num_tokens=num_tokens,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        head_fold=config.head_fold,
        block_q=config.block_q,
        block_kv=config.block_kv,
        block_q_compute=config.block_q_compute,
        block_kv_compute=config.block_kv_compute,
        q_blocks=nseqs * expected[0],
        tiles=nseqs * expected[1],
        live=nseqs * expected[2],
        q_pad=nseqs * expected[3],
    )


def varlen_feature_terms(
    *,
    num_tokens: int,
    nseqs: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    config: FwdBlockConfig,
    causal: bool,
    lengths: Sequence[int] | None = None,
    bases: tuple[LengthBase, ...] | None = None,
    count: int = 128,
) -> dict[str, float]:
    """The cost-model terms of one candidate.

    lengths prices a known ragged batch exactly. Otherwise bases prices the
    unknown split over the prior. With neither, the legacy path collapses the
    batch to its mean sequence length (no misalignment).
    """
    if lengths is not None:
        return varlen_feature_terms_for_lengths(
            lengths=lengths,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            config=config,
            causal=causal,
        )
    if bases is not None:
        return varlen_expected_feature_terms(
            num_tokens=num_tokens,
            nseqs=nseqs,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            config=config,
            causal=causal,
            bases=bases,
            count=count,
        )
    if nseqs <= 0 or num_tokens <= 0:
        raise ValueError(
            f"need positive num_tokens and nseqs; got {num_tokens=}, {nseqs=}."
        )
    seq = _varlen_seq_counts(
        length=num_tokens / nseqs,
        delta=0.0,
        block_q=config.block_q,
        block_kv=config.block_kv,
        block_kv_compute=config.block_kv_compute,
        causal=causal,
    )
    return _varlen_linear_terms(
        num_tokens=num_tokens,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        head_fold=config.head_fold,
        block_q=config.block_q,
        block_kv=config.block_kv,
        block_q_compute=config.block_q_compute,
        block_kv_compute=config.block_kv_compute,
        q_blocks=nseqs * seq[0],
        tiles=nseqs * seq[1],
        live=nseqs * seq[2],
        q_pad=nseqs * seq[3],
    )


@dataclasses.dataclass(frozen=True)
class VarlenFwdCostWeights:
    """Fitted additive weights of the ragged dense-forward cost model."""

    device: str
    dtype: str
    const: float
    program: float
    tiles: float
    q_dma: float
    kv_dma: float
    mma: float
    pad: float = 0.0
    processed: float = 0.0

    def cost(self, **kwargs) -> float:
        """The predicted time of one candidate; lower is better."""
        terms = varlen_feature_terms(**kwargs)
        return (
            self.const * terms["const"]
            + self.program * terms["program"]
            + self.tiles * terms["tiles"]
            + self.q_dma * terms["q_dma"]
            + self.kv_dma * terms["kv_dma"]
            + self.mma * terms["mma"]
            + self.pad * terms["pad"]
            + self.processed * terms["processed"]
        )


# Note (zhixuan): a missing chip or dtype keeps the analytic blocks, so an
# uncalibrated build cannot deploy guessed prices. Fitted 2026-12-09 on 27
# cells and 260 plans.
# heuristic-tool:begin fwd-varlen TPU v6e bfloat16
VARLEN_CALIBRATION: dict[str, dict[str, VarlenFwdCostWeights]] = {
    "TPU v6e": {
        "bfloat16": VarlenFwdCostWeights(
            device="TPU v6e",
            dtype="bfloat16",
            const=0.0,
            program=0.5337237731002588,
            tiles=0.1899931165054744,
            q_dma=0.0,
            kv_dma=0.0,
            mma=0.35289798493169877,
            pad=0.0,
            processed=942.1730435890811,
        ),
    },
}
# heuristic-tool:end fwd-varlen TPU v6e bfloat16


def varlen_fits_domain(
    *,
    num_tokens: int,
    nseqs: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    head_dim_v: int,
    causal: bool,
    max_seqlen: int,
    padded_total: int,
    lengths: Sequence[int] | None = None,
) -> bool:
    """Whether the ragged cost model's measured domain covers this build.

    Every fit cell is causal, so a non-causal build declines until it has
    been measured. The shape must be square packed self-attention: the
    features assume each sequence's q and kv lengths are equal.
    """
    if not causal:
        return False
    if num_tokens <= 0 or nseqs <= 0:
        return False
    if not (VARLEN_MIN_NSEQS <= nseqs <= VARLEN_MAX_NSEQS):
        return False
    if head_dim != head_dim_v or head_dim not in (64, 128, 256):
        return False
    if num_heads < 1 or num_kv_heads < 1 or num_heads % num_kv_heads:
        return False
    mean = num_tokens / nseqs
    if not (VARLEN_MIN_MEAN <= mean <= VARLEN_MAX_MEAN):
        return False
    if max_seqlen <= 0 or max_seqlen > VARLEN_MAX_SEQLEN:
        return False
    if not (VARLEN_SPANS[-1] <= padded_total <= VARLEN_MAX_TOKENS):
        return False
    if lengths is not None:
        if len(lengths) != nseqs:
            return False
        if any(length < 0 for length in lengths):
            return False
        if sum(lengths) != num_tokens:
            return False
        if max(lengths, default=0) > VARLEN_MAX_SEQLEN:
            return False
    return True


def choose_fwd_varlen_block_config(
    *,
    num_tokens: int,
    nseqs: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    head_dim_v: int,
    causal: bool,
    max_seqlen: int,
    padded_total: int,
    chip: str,
    dtype: str = "bfloat16",
    lengths: Sequence[int] | None = None,
    bases: tuple[LengthBase, ...] | None = None,
) -> FwdBlockConfig | None:
    """The cheapest reduced-lattice varlen build, or None.

    None leaves the caller on its analytic blocks. lengths is only for offline
    scoring; production uses the shared prior at the batch mean.
    """
    if not varlen_fits_domain(
        num_tokens=num_tokens,
        nseqs=nseqs,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        causal=causal,
        max_seqlen=max_seqlen,
        padded_total=padded_total,
        lengths=lengths,
    ):
        return None
    weights = VARLEN_CALIBRATION.get(chip, {}).get(dtype)
    if weights is None:
        return None
    if lengths is None and bases is None:
        bases = bases_at_mean_given_max(
            num_tokens / nseqs,
            max_seqlen,
            nseqs,
            capacity=num_tokens,
        )
    points = varlen_candidates(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        causal=causal,
        max_seqlen=max_seqlen,
        padded_total=padded_total,
    )
    if not points:
        return None

    def _key(config: FwdBlockConfig) -> tuple[float, int, int, int]:
        cost = weights.cost(
            num_tokens=num_tokens,
            nseqs=nseqs,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            config=config,
            causal=causal,
            lengths=lengths,
            bases=bases,
        )
        return (
            cost,
            -config.block_q_compute,
            -config.block_kv_compute,
            -config.block_q,
        )

    return min(points, key=_key)
