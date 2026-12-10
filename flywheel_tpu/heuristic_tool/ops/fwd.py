"""Dense forward as a heuristic-tool operator, redesigned cost model.

This is the design in ``flywheel-tpu-history/fwd-cost-redesign-2026-11-24.md``.
The old module (``flywheel_tpu/softmax_attention/fwd_block_heuristic.py``)
pinned the head fold and the block pair with rules and then only priced two
compute-tile indicators. That cannot express either of the two held-out
failures: a q-tile preference that flips with sequence length, and a fold
optimum that moves continuously. Here the legal set is the physical lattice
and the features are the work terms, so both fall out of the model.

Legal set
---------
``q_block x head_fold x q_cblock x kv_cblock``, with ``kv_block = q_block``.
The block is *not* a function of the shape: up to ``MAX_BLOCK`` the whole axis
is one candidate, above it every usual block that divides the axis and each
successive halving down to 128 is a candidate. Round 1 collapsed this to one
block per shape and thereby hid the ``q_block=1024`` family, 2.5x faster on
token-major d64 causal ``seq >= 4096``. The layout is derived from the shape
(head-major d64 uses seq_minor + transposed PV). Legality is only the kernel's
compile constraints and the measured VMEM envelope; ``fold_for`` and
``dense_q_block`` are not consulted.

Configs are dicts with the reference harness's ``Config`` field names, which
is also the form the existing screen records use, so they import without
translation. ``_config_parts`` still accepts the 8-element list so a runner
written either way works.

Features
--------
With n = total q heads (token-major: per-row heads x batch), s = seq_len,
d = head_dim, f = fold, qb = block_q, kvb = block_kv:

    const    1
    program  (n / f^theta_d) * (s/qb)
    tiles    (n / f^theta_d) * (s/qb) * (s/kvb)      # KV tile loads
    q_dma    n * s * d
    kv_dma   n * (s/qb) * s * d                      # KV bytes
    mma      2 * n * s^2 * d * width_factor * causal_eff

Round 4 dropped the softmax column: it is exactly ``mma/(2d)``, so it adds no
independent direction. Folding f heads moves f KV slices, so the KV bytes are
fold-independent, while the program count and the KV tile loads shrink as
``f^theta_d``. ``theta_d`` is fitted per head dim in [0, 1]: the measured fold
benefit is not the full 1/f, and it depends on the tile width. The causal
factor is derived, not fitted: the block-level skip is done on the compute
tile, so ``causal_eff = 1/2 + q_cblock/(2s)`` (non-causal: 1).

The width factor is a measured multiplier on the compute term (mma), so its
effect grows with s^2 while the DMA terms grow with s -- which is what makes
the q-tile preference flip with sequence length.

Structural constants
--------------------
Neither factor is fitted. They are recorded in ``model.json`` under
``structural_constants``.

* Fold overflow multiplies the whole predicted cost and its rows are excluded
  from the least-squares solve. Round 2 re-estimated it per head dim from
  measured time / additive prediction at fixed shape, plotted against the
  accumulator occupancy ``fold * block_q * d * 4 / envelope``. The round-1
  ``(stages + fold) * qb * d`` placeholder wrongly penalised causal fold 4 at
  the d64 cap (2.5x) and is gone. The measured rules are: token-major d64
  causal fold >= 8 (3.0x); d64 head-major non-causal at the cap (2.0x);
  d128 (1.2x) and d256 (1.15x) at the cap; no penalty for causal d64 fold 4.
* The block preference of token-major d64 causal at ``seq >= 4096`` is a
  separate cliff: block 2048 is 2.5x slower than 1024, while at ``seq ==
  2048`` block 2048 is best. It is expressed as a structural factor so that
  1024 stays in the lattice.
* Block-width efficiency is ``exp(alpha_d + beta_d * log2(steps))`` with
  ``steps = (qb/qc) * (qb/kvc) * fold``. Alpha/beta are per head dim and
  recorded under ``structural_constants.width``; the A/B (per-dim vs shared
  beta, fold in or out of ``steps``) was decided by LOSO regret, not by feel.
  It multiplies the mma and softmax terms inside ``features``.
"""

from __future__ import annotations

import math
import pathlib
from typing import Any

from flywheel_tpu.softmax_attention import fwd_block_heuristic as fwd

from .. import contract

PRICE_FILE = "flywheel_tpu/softmax_attention/fwd_block_heuristic.py"
BEGIN = "# heuristic-tool:begin fwd TPU v6 bfloat16"
END = "# heuristic-tool:end fwd TPU v6 bfloat16"
FEATURE_KEYS = (
    "program",
    "tiles",
    "q_dma",
    "mma",
)

STAGES = 2
MAX_BLOCK = 2048

# Round 4: the fold benefit is discounted per head dim. program and tiles
# shrink as f^theta_d, not f; theta_d in [0, 1] is fitted per head dim by
# `fit --sweep` and chosen by LOSO. theta=1 is the round-3 behaviour
# (over-credits fold on wide d128 tiles); theta=0 says fold buys nothing.
# Fitted on the 60-shape set: (0.1, 0.1, 0.8). Sensitivity +-0.1 in the report.
FOLD_THETA = {64: 0.1, 128: 0.1, 256: 0.8}

# Round 2: the block-width efficiency is a function of how many compute steps
# fit in one block, not a constant per head dimension:
#
#     steps_q  = block_q / q_cblock
#     steps_kv = block_q / kv_cblock
#     width    = exp(alpha[d] + beta[d] * log2(steps_q * steps_kv))
#
# The defaults below are replaced by the A/B search in the round-2 fit; they
# are recorded in ``model.json.structural_constants``. ``BETA_SHARED`` selects
# the one-beta variant (all head dims share beta[d=shared]).
WIDTH_ALPHA = {64: 0.0, 128: 0.0, 256: 0.0}
# Round 3: with fold removed from tiles/kv_dma/mma, adding fold to the step
# count double-counts it and drags the pick to fold 2 at s2048. LOSO with fold
# out: mean 0.70%, max 7.28%; with fold in: 1.85%, 10.17%. d128 and d256 share
# -0.1 (their own fits gave the same number; all three head dims have >= 14
# shapes, so the "fewer than 4 shapes -> beta 0" rule never fires).
WIDTH_BETA = {64: 0.2, 128: -0.1, 256: -0.1}
BETA_SHARED = False
WIDTH_INCLUDE_FOLD = False

# Round 5: the fold cliffs are one mechanism, a VMEM occupancy cliff. Filling
# the accumulator buffer leaves no room for double buffering, so DMA stops
# overlapping with compute. The continuous form replaces the step thresholds:
#
#     occupancy = fold * q_block * d / envelope(shape)
#     penalty   = exp(gamma_d * max(0, occupancy - tau_d))
#
# envelope: 2^19 when token_major or d == 64, else 2^20. This is the design's
# occupancy envelope, not legal()'s per-head-dim compile limit (d128
# token-major therefore runs past 1.0 and the curve prices it). gamma/tau are
# per head dim and chosen by `fit --sweep` LOSO against the piecewise constants.
OCCUPANCY_MODE = "piecewise"  # "continuous" replaces the fold cliffs
OCCUPANCY_GAMMA = {64: 1.0, 128: 1.0, 256: 1.0}
OCCUPANCY_TAU = {64: 0.75, 128: 0.75, 256: 0.75}

# Round 5: the causal factor form is chosen by measured total-cost error, not
# by the derivation. "q_block" is 1/2 + q_block/(2*s); "q_cblock" is the
# derived 1/2 + q_cblock/(2*s). The measured total-cost error favours q_block
# (18.63% vs 22.66%) because mma is only 70-80% of the predicted cost, and the
# round-5 LOSO agrees (0.710% vs 0.712% mean, same 7.278% max).
CAUSAL_FORM = "q_block"

# Round 6: the number of independent parallel blocks. Folding splits the
# heads, so too many folds leave too few blocks to hide launch and tail
# overhead:
#
#     P    = batch * (num_heads / fold) * ceil(seq_len / q_block)
#     mult = (max(1, C / P)) ** lambda
#
# `mult` multiplies the whole predicted cost and is also the de-penalisation
# used when fitting (measured ms / mult), so the linear prices stay unbiased.
# C and lambda are chosen by `fit --sweep` LOSO on the 75-shape fit set:
# C=16, lambda=0.05, batch counted -> 0.762% / 7.278% against 0.793% / 7.278%
# with the term off. The gain is small and trades two low-P d64 cells; the
# choice is recorded in model.json.structural_constants.parallelism.
PARALLELISM_MODE = "on"
PARALLELISM_C = 16.0
PARALLELISM_LAMBDA = 0.05
PARALLELISM_COUNT_BATCH = True

# Fold / block cliffs re-estimated from measured time / predicted time at fixed
# shape, after the round-3 feature change (ratios are measured / additive
# prediction, so they are per-shape normalised).
#   * d64 token-major causal, fold >= 8 at a 1024-or-larger block: 2.8-3.3x
#     (s3072 and s4096). Fold 4 at block 2048 is fine when qc=512.
#   * d64 non-causal, fold >= 4 with a 2048 block: 2.1-2.9x (mean ~2.4) for
#     both layouts.
#   * d64 causal head-major: no factor; the fold trend is flat (0.90-1.02).
#   * d128 / d256 at the 2^20 accumulator cap: 1.2 / 1.15; dropping them costs
#     LOSO max 15.8% (they keep the wide-dim fold picks honest).
#   * The block-size preference of token-major d64 causal at seq >= 4096 is a
#     separate cliff: block 2048 is ~2.5x slower than 1024 within the shape,
#     while at seq 2048 block 2048 is best.
LANE_PAIRED_CAUSAL_FOLD_FACTOR = 3.0
LANE_PAIRED_CAUSAL_FOLD_MIN = 8
LANE_PAIRED_CAUSAL_SEQ = 2048
HM_NONCAUSAL_FACTOR = 2.4
D128_FOLD_FACTOR = 1.2
D256_FOLD_FACTOR = 1.15
# Round 5 fallback: token-major d128 can only fold when q_block == seq_len, so
# the fold credit (f^theta) is not earned there: measured fold2 is 1.01-1.06
# and fold4 1.09-1.85x the fold1 time on s2048 shapes. The occupancy curve
# cannot separate this from head-major d64 fold4 at the same occupancy, which
# is free. The fallback keeps the step function and gives token-major d128
# fold >= 2 at a whole-axis 2048 block its own factor. 1.05 is the measured
# fold2 ratio and enough to flip the pick; LOSO improved 0.885% -> 0.712% mean
# on the 68-shape fit set (max unchanged at 7.278%). At s1024 the fold pays
# (f2 1.12x faster), so q_block < 2048 keeps 1.0.
D128_TM_FOLD_FACTOR = 1.05
ACC_CAP_D64 = 1 << 19
ACC_CAP_WIDE = 1 << 20
TM_D64_CAUSAL_BLOCK_FACTOR = 2.5
TM_D64_CAUSAL_BLOCK_SEQ = 4096


def _width_factor(
    head_dim: int,
    q_block: int,
    q_cblock: int,
    kv_cblock: int,
    fold: int = 1,
) -> float:
    """Compute-step efficiency multiplier from the round-2 parameterisation."""
    steps = (q_block / q_cblock) * (q_block / kv_cblock)
    if WIDTH_INCLUDE_FOLD:
        steps *= fold
    alpha = WIDTH_ALPHA.get(head_dim, 0.0)
    if BETA_SHARED:
        beta = WIDTH_BETA.get(0, 0.0)
    else:
        beta = WIDTH_BETA.get(head_dim, 0.0)
    return math.exp(alpha + beta * math.log2(steps))


def _int(shape: dict, key: str, default: int | None = None) -> int:
    value = shape.get(key, default)
    if value is None:
        raise contract.ContractError(f"shape is missing {key!r}")
    return int(value)


def _token_major(shape: dict) -> bool:
    return bool(shape.get("token_major", False))


def _total_heads(shape: dict) -> int:
    """Total q heads: per-row heads times batch under token-major."""
    heads = _int(shape, "num_heads")
    if _token_major(shape):
        batch = shape.get("batch")
        return heads * (1 if batch is None else int(batch))
    return heads


def _occupancy_envelope(shape: dict) -> float:
    """VMEM accumulator envelope used by the round-5 occupancy curve."""
    if _token_major(shape) or _int(shape, "head_dim") == 64:
        return float(ACC_CAP_D64)
    return float(ACC_CAP_WIDE)


def _occupancy(shape: dict, config: Any) -> float:
    """fold * q_block * d / envelope; 1.0 means the buffer is full."""
    q_block, _kv, _qc, _kvc, _stages, fold, _layout, _tpv = _config_parts(config)
    return (
        fold * q_block * _int(shape, "head_dim") / _occupancy_envelope(shape)
    )


def _occupancy_penalty(shape: dict, config: Any) -> float:
    d = _int(shape, "head_dim")
    gamma = OCCUPANCY_GAMMA.get(d, 1.0)
    tau = OCCUPANCY_TAU.get(d, 0.75)
    return math.exp(gamma * max(0.0, _occupancy(shape, config) - tau))


def _parallel_blocks(shape: dict, config: Any) -> float:
    """Independent blocks P = batch * (heads/fold) * ceil(seq/q_block)."""
    q_block, _kv, _qc, _kvc, _stages, fold, _layout, _tpv = _config_parts(config)
    heads = _total_heads(shape) if PARALLELISM_COUNT_BATCH else _int(
        shape, "num_heads"
    )
    tiles = math.ceil(_int(shape, "seq_len") / q_block)
    return float(heads) / fold * tiles


def _parallel_factor(shape: dict, config: Any) -> float:
    if PARALLELISM_MODE != "on":
        return 1.0
    blocks = _parallel_blocks(shape, config)
    return max(1.0, PARALLELISM_C / blocks) ** PARALLELISM_LAMBDA


def _block_candidates(seq_len: int) -> list[int]:
    """Every dense block pair the kernel accepts, largest first.

    Round 2 correction: ``block_q`` is not a function of the shape. The kernel
    takes the whole axis up to ``MAX_BLOCK``, and above that any usual block
    that divides it *and* every successive halving (still at least 128). The
    screen measured a token-major d64 causal build where 1024 is 2.5x faster
    than 2048, so both must stay in the lattice.
    """
    if seq_len % 128:
        raise contract.ContractError(
            f"dense seq_len {seq_len} is not a multiple of 128"
        )
    if seq_len <= MAX_BLOCK:
        return [seq_len]
    for candidate in (2048, 1024, 512, 256, 128):
        if seq_len % candidate == 0:
            block = candidate
            break
    else:
        raise contract.ContractError(
            f"no usual block below {MAX_BLOCK} divides seq_len {seq_len}"
        )
    out: list[int] = []
    while block >= 128:
        out.append(block)
        block //= 2
    return out


def _largest_block(seq_len: int) -> int:
    """The largest dense block the kernel accepts for one axis."""
    return _block_candidates(seq_len)[0]


def _layout(shape: dict) -> str:
    if not _token_major(shape) and _int(shape, "head_dim") == 64:
        return "seq_minor"
    return "head_dim_minor"


def _config_parts(config: Any) -> tuple[int, int, int, int, int, int, str, bool]:
    if isinstance(config, dict):
        values = [
            config["q_block"],
            config["kv_block"],
            config["q_cblock"],
            config["kv_cblock"],
            config["stages"],
            config["head_fold"],
            config["qkv_layout"],
            config["transposed_pv"],
        ]
    else:
        values = list(config)
    if len(values) != 8:
        raise contract.ContractError(
            "fwd config must have 8 fields [q_block, kv_block, q_cblock, "
            "kv_cblock, stages, head_fold, qkv_layout, transposed_pv]"
        )
    return (
        int(values[0]),
        int(values[1]),
        int(values[2]),
        int(values[3]),
        int(values[4]),
        int(values[5]),
        str(values[6]),
        bool(values[7]),
    )


def _fold_is_legal(
    shape: dict, fold: int, q_block: int, kv_block: int, seq_len: int
) -> bool:
    token_major = _token_major(shape)
    head_dim = _int(shape, "head_dim")
    num_heads = _int(shape, "num_heads")
    num_kv_heads = _int(shape, "num_kv_heads")
    heads_outer = shape.get("heads_outer_batch")
    lane_paired = fwd.is_lane_paired(token_major, head_dim)
    if lane_paired and fold % 2:
        return False
    if num_heads % fold:
        return False
    if fold <= 1:
        return True
    # A folded GQA or heads-outer build is not in the kernel's structural
    # rules. A non-lane-paired fold needs the whole sequence in one block.
    if num_kv_heads != num_heads:
        return False
    if heads_outer is not None:
        return False
    if not lane_paired and not (q_block == kv_block == seq_len):
        return False
    return True


class FwdOp:
    name = "fwd"
    chip_dtype_key = ("TPU v6", "bfloat16")
    default_config = {
        "q_block": 2048,
        "kv_block": 2048,
        "q_cblock": 256,
        "kv_cblock": 512,
        "stages": 2,
        "head_fold": 1,
        "qkv_layout": "head_dim_minor",
        "transposed_pv": False,
    }
    feature_keys = FEATURE_KEYS

    # ------------------------------------------------------------- contract

    def legal(self, shape: dict) -> list[dict[str, Any]]:
        seq_len = _int(shape, "seq_len")
        head_dim = _int(shape, "head_dim")
        layout = _layout(shape)
        transposed = layout == "seq_minor"
        elems_limit = fwd.fold_elems_limit(head_dim)

        kv_cblocks = (512, 256) if head_dim >= 128 else (512,)
        out: list[dict[str, Any]] = []
        for q_block in _block_candidates(seq_len):
            kv_block = q_block
            folds = []
            for fold in fwd.FOLD_VALUES:
                if not _fold_is_legal(
                    shape, fold, q_block, kv_block, seq_len
                ):
                    continue
                if fold * q_block * head_dim > elems_limit:
                    continue
                folds.append(fold)
            for fold in folds:
                for q_cblock in (256, 512):
                    if 2 * q_cblock > q_block or q_block % q_cblock:
                        continue
                    for kv_cblock in kv_cblocks:
                        if kv_block % kv_cblock:
                            continue
                        out.append(
                            {
                                "q_block": q_block,
                                "kv_block": kv_block,
                                "q_cblock": q_cblock,
                                "kv_cblock": kv_cblock,
                                "stages": STAGES,
                                "head_fold": fold,
                                "qkv_layout": layout,
                                "transposed_pv": transposed,
                            }
                        )
        return out

    def features(self, shape: dict, config: Any) -> dict[str, float]:
        (
            q_block,
            kv_block,
            q_cblock,
            kv_cblock,
            _stages,
            fold,
            _layout_name,
            _transposed,
        ) = _config_parts(config)
        n = float(_total_heads(shape))
        s = float(_int(shape, "seq_len"))
        d = float(_int(shape, "head_dim"))
        f = float(fold)
        # Round 4: folding buys f^-theta_d, not 1/f; theta is fitted.
        folded = f ** FOLD_THETA.get(int(d), 1.0)
        program = (n / folded) * (s / q_block)
        tiles = (n / folded) * (s / q_block) * (s / kv_block)
        width = _width_factor(int(d), q_block, q_cblock, kv_cblock, fold)
        # The causal factor form is chosen by measured total-cost error
        # (round 5): "q_cblock" is derived from the compute tile, "q_block" is
        # the older block-level form. The two differ only through mma.
        compute_tile = (
            q_cblock if CAUSAL_FORM == "q_cblock" else q_block
        )
        causal_eff = (
            0.5 + compute_tile / (2.0 * s)
            if bool(shape.get("causal", True))
            else 1.0
        )
        return {
            "program": program,
            "tiles": tiles,
            "q_dma": n * s * d,
            "mma": 2.0 * n * s * s * d * width * causal_eff,
        }

    def block_cliff(self, shape: dict, config: Any) -> float:
        """The q_block preference cliff (kept in both occupancy modes).

        Token-major d64 causal at seq >= 4096 runs block 2048 about 2.5x
        slower than 1024, while at seq 2048 block 2048 is best. This is a
        block-size effect, not an occupancy effect.
        """
        q_block, _kv, _qc, _kvc, _stages, _fold, _layout, _tpv = _config_parts(
            config
        )
        if (
            _int(shape, "head_dim") == 64
            and _token_major(shape)
            and bool(shape.get("causal", True))
            and _int(shape, "seq_len") >= TM_D64_CAUSAL_BLOCK_SEQ
            and q_block >= MAX_BLOCK
        ):
            return TM_D64_CAUSAL_BLOCK_FACTOR
        return 1.0

    def fold_piecewise(self, shape: dict, config: Any) -> float:
        """The round-2..4 step-function fold cliffs."""
        (
            q_block,
            _kv_block,
            _qc,
            _kvc,
            _stages,
            fold,
            _layout_name,
            _transposed,
        ) = _config_parts(config)
        d = _int(shape, "head_dim")
        causal = bool(shape.get("causal", True))
        seq_len = _int(shape, "seq_len")
        token_major = _token_major(shape)
        if d == 64:
            # Non-causal d64 spills with a 2048 block at fold >= 4, whichever
            # layout: measured ~2.1x (token-major s2048), ~1.8x (s16384) and
            # ~2.0x (head-major s2048). Fold 8 with a 1024 block is fine.
            if not causal and fold >= 4 and q_block >= MAX_BLOCK:
                return HM_NONCAUSAL_FACTOR
            if fwd.is_lane_paired(token_major, d):
                if (
                    causal
                    and fold >= LANE_PAIRED_CAUSAL_FOLD_MIN
                    and seq_len >= LANE_PAIRED_CAUSAL_SEQ
                ):
                    return LANE_PAIRED_CAUSAL_FOLD_FACTOR
                return 1.0
            return 1.0
        factor = 1.0
        if fold * q_block * d >= ACC_CAP_WIDE:
            factor = D128_FOLD_FACTOR if d == 128 else D256_FOLD_FACTOR
        if (
            token_major
            and d == 128
            and fold >= 2
            and q_block >= MAX_BLOCK
        ):
            factor = max(factor, D128_TM_FOLD_FACTOR)
        return factor

    def structural_factor(self, shape: dict, config: Any) -> float:
        if OCCUPANCY_MODE == "continuous":
            fold_factor = _occupancy_penalty(shape, config)
        else:
            fold_factor = self.fold_piecewise(shape, config)
        return self.block_cliff(shape, config) * fold_factor

    def parallel_factor(self, shape: dict, config: Any) -> float:
        """Round 6: the soft low-parallelism multiplier (1.0 when off)."""
        return _parallel_factor(shape, config)

    def fit_transform(self, shape: dict, config: Any) -> tuple[bool, float]:
        """(include in the linear solve, divide measured ms by this factor).

        Piecewise: cliff rows are excluded, like every round before this one.
        Continuous: the occupancy curve is a model term, so the row is kept
        with its measured time de-penalised; only block-cliff rows are
        excluded. The round-6 parallelism multiplier is a model term in both
        modes, so kept rows are de-penalised by it as well.
        """
        if OCCUPANCY_MODE != "continuous":
            include, scale = self.structural_factor(shape, config) == 1.0, 1.0
        elif self.block_cliff(shape, config) != 1.0:
            include, scale = False, 1.0
        else:
            include, scale = True, _occupancy_penalty(shape, config)
        if include and PARALLELISM_MODE == "on":
            scale *= _parallel_factor(shape, config)
        return (include, scale)

    def unidentifiable_terms(self) -> dict[str, str]:
        """Terms left out of the fit, with the exact reason (recorded)."""
        return {
            "const": "no scale term is needed; the price is 0 on every fit",
            "kv_dma": "kv_dma == q_dma * (s/q_block) exactly while "
            "kv_block == q_block, so the bytes direction is not separable "
            "from q_dma; q_dma is kept",
            "softmax": "softmax == mma/(2*d) exactly; merged into mma",
        }

    def shape_groups(self, shape: dict) -> dict[str, Any]:
        """Dimensions the width A/B and fold rules are grouped by."""
        return {
            "head_dim": _int(shape, "head_dim"),
            "causal": bool(shape.get("causal", True)),
            "token_major": _token_major(shape),
        }

    def apply_variant(self, overrides: dict) -> Any:
        """Apply a sweep row to the module constants; return a restore call.

        Keys are the module constant names in lower case (``fold_theta``),
        values may be scalars or per-head-dim maps. ``fit --sweep`` uses this.
        """
        import contextlib

        int_keyed = {
            "WIDTH_ALPHA",
            "WIDTH_BETA",
            "FOLD_THETA",
            "OCCUPANCY_GAMMA",
            "OCCUPANCY_TAU",
        }
        module = globals()
        saved: dict[str, Any] = {}

        @contextlib.contextmanager
        def restore():
            try:
                yield
            finally:
                for name, value in saved.items():
                    module[name] = value

        for name, value in overrides.items():
            key = name.upper()
            if key not in module:
                raise contract.ContractError(
                    f"fwd.apply_variant: no constant {name!r}"
                )
            saved.setdefault(key, module[key])
            if isinstance(value, dict):
                value = {int(k): v for k, v in value.items()} if key in int_keyed else value
                module[key] = value
            else:
                module[key] = value
        return restore()

    def structural_constants(self) -> dict[str, Any]:
        return {
            "max_block": MAX_BLOCK,
            "stages": STAGES,
            "fold_theta": dict(FOLD_THETA),
            "causal_factor": {
                "form": CAUSAL_FORM,
                "expression": (
                    "1/2 + q_cblock/(2*seq_len)"
                    if CAUSAL_FORM == "q_cblock"
                    else "1/2 + q_block/(2*seq_len)"
                ),
                "note": "the derived form (q_cblock) and the empirically "
                "better form (q_block) disagree; the form is chosen by "
                "measured total-cost error (18.63% vs 22.66%) and round-5 "
                "LOSO (0.710% vs 0.712% mean), not by derivation",
            },
            "occupancy": {
                "mode": OCCUPANCY_MODE,
                "form": "exp(gamma[d] * max(0, fold*q_block*d/envelope - "
                "tau[d]))",
                "envelope": "2^19 when token_major or d == 64, else 2^20",
                "gamma": dict(OCCUPANCY_GAMMA),
                "tau": dict(OCCUPANCY_TAU),
            },
            "parallelism": {
                "mode": PARALLELISM_MODE,
                "blocks": "batch * (num_heads/fold) * ceil(seq_len/q_block)",
                "form": "(max(1, C/P))^lambda",
                "c": PARALLELISM_C,
                "lambda": PARALLELISM_LAMBDA,
                "count_batch": PARALLELISM_COUNT_BATCH,
            },
            "width": {
                "form": "exp(alpha[d] + beta[d]*log2(steps_q*steps_kv"
                + ("*fold))" if WIDTH_INCLUDE_FOLD else "))"),
                "alpha": dict(WIDTH_ALPHA),
                "beta": dict(WIDTH_BETA),
                "beta_shared": BETA_SHARED,
                "include_fold": WIDTH_INCLUDE_FOLD,
            },
            "fold_overflow": {
                "acc_cap_d64": ACC_CAP_D64,
                "acc_cap_wide": ACC_CAP_WIDE,
                "lane_paired_causal_fold_min": LANE_PAIRED_CAUSAL_FOLD_MIN,
                "lane_paired_causal_seq": LANE_PAIRED_CAUSAL_SEQ,
                "lane_paired_causal_factor": LANE_PAIRED_CAUSAL_FOLD_FACTOR,
                "head_major_noncausal_factor": HM_NONCAUSAL_FACTOR,
                "head_major_causal_factor": 1.0,
                "d128_factor": D128_FOLD_FACTOR,
                "d256_factor": D256_FOLD_FACTOR,
                "token_major_d128_fold_min": 2,
                "token_major_d128_factor": D128_TM_FOLD_FACTOR,
            },
            "block_cliff": {
                "token_major_d64_causal_seq": TM_D64_CAUSAL_BLOCK_SEQ,
                "block_at_or_above": MAX_BLOCK,
                "factor": TM_D64_CAUSAL_BLOCK_FACTOR,
            },
            "fold_values": list(fwd.FOLD_VALUES),
        }

    def price_source(self) -> contract.PriceSource:
        return contract.PriceSource(
            path=PRICE_FILE, begin_marker=BEGIN, end_marker=END
        )

    def render_prices(
        self, weights: dict[str, float], structural: dict
    ) -> str:
        del structural  # only the fitted prices are written
        lines = ["FWD_TPU_V6_BF16_PRICES = {"]
        for key in self.feature_keys:
            lines.append(f'    "{key}": {float(weights[key])!r},')
        lines.append("}")
        return "\n".join(lines) + "\n"

    def existing_tests(self) -> tuple[str, ...]:
        return ("tests/softmax_attention/test_fwd_block_heuristic.py",)

    def local_runner_path(self) -> pathlib.Path:
        return pathlib.Path(__file__).with_name("fwd_local_runner.py")

    # -------------------------------------------------------------- helpers

    # ------------------------------------------------------------------ TPU

    @staticmethod
    def _build_step(shape: dict, config: Any):
        """(step, fresh) for one pinned build, mirroring the distill harness."""
        import jax
        import math

        from flywheel_tpu.softmax_attention.config import (
            BlockSizes,
            QKVLayout,
            TokenMajorInfo,
        )
        from flywheel_tpu.softmax_attention.dispatch import make_flash_attn_mha
        from flywheel_tpu.softmax_attention.variant import Variant

        (
            q_block,
            kv_block,
            q_cblock,
            kv_cblock,
            stages,
            fold,
            layout_name,
            transposed,
        ) = _config_parts(config)
        token_major = _token_major(shape)
        batch = shape.get("batch")
        num_heads = _int(shape, "num_heads")
        num_kv_heads = _int(shape, "num_kv_heads")
        seq_len = _int(shape, "seq_len")
        head_dim = _int(shape, "head_dim")
        info = None
        if token_major:
            info = TokenMajorInfo(
                batch=batch,
                num_q_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim_qk=head_dim,
                head_dim_v=head_dim,
            )
        kernel = make_flash_attn_mha(
            num_heads,
            seq_len,
            seq_len,
            variant=Variant(softmax_scale=1.0 / math.sqrt(head_dim),
                            causal=bool(shape["causal"])),
            block_sizes=BlockSizes(
                block_q=q_block,
                block_kv=kv_block,
                block_q_compute=q_cblock,
                block_kv_compute=kv_cblock,
                num_stages=stages,
                qkv_layout=QKVLayout[layout_name.upper()],
            ),
            head_dim=head_dim,
            num_kv_heads=num_kv_heads,
            head_fold=fold,
            transposed_pv=transposed,
            token_major=info,
            heads_outer_batch=shape.get("heads_outer_batch"),
        )
        call = jax.jit(kernel)

        def draw(key, heads, width):
            if token_major:
                b = batch or 1
                return jax.random.normal(
                    key, (b, seq_len, heads * width), jax.numpy.bfloat16
                )
            return jax.random.normal(
                key, (heads, seq_len, width), jax.numpy.bfloat16
            )

        keys = jax.random.split(jax.random.PRNGKey(0), 3)
        qkv = jax.block_until_ready(
            (
                draw(keys[0], num_heads, head_dim),
                draw(keys[1], num_kv_heads, head_dim),
                draw(keys[2], num_kv_heads, head_dim),
            )
        )
        return (lambda state: (call(*qkv), state)), (lambda: None)

    def compile_probe(self, shape: dict, config: Any) -> None:
        import jax

        step, fresh = self._build_step(shape, config)
        out, _ = step(fresh())
        jax.block_until_ready(out)

    def measure_probe(
        self,
        shape: dict,
        config: Any,
        warmup: int,
        iters: int,
        rounds: int,
    ) -> float:
        del warmup, iters, rounds  # the shared harness tunes its own protocol
        from benchmarks.common.timing import time_call

        step, fresh = self._build_step(shape, config)
        timing, _ = time_call(step, fresh())
        return float(timing["median_ms"])


OP = FwdOp()
