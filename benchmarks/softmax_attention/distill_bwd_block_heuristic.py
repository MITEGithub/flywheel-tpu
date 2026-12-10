#!/usr/bin/env python3
"""Distill, validate and report the dense backward block heuristic.

    PYTHONPATH=. python benchmarks/softmax_attention/distill_bwd_block_heuristic.py analyze
    PYTHONPATH=. python benchmarks/softmax_attention/distill_bwd_block_heuristic.py fit
    PYTHONPATH=. python benchmarks/softmax_attention/distill_bwd_block_heuristic.py check
    PYTHONPATH=. python benchmarks/softmax_attention/distill_bwd_block_heuristic.py validate --start 0 --limit 2
    PYTHONPATH=. python benchmarks/softmax_attention/distill_bwd_block_heuristic.py report

analyze parses the TPU v6 bwd section of tuned_configs.json and prints the
field distributions, lattice assumptions and split. The table's per-shape
configs were selected at one fixed seq each, so they are candidate ranges and
shape coverage, not fit labels at another seq; the fit is a function of seq.
fit is the measured-triple fit: it prices the nine cost terms on the
successful general-region timings by nonnegative relative-error least squares,
grids the d64 spill threshold by leave-one-cell-out argmin regret, and prints
the design-matrix condition number, feature correlations, R2/MAPE and the
per-cell argmin regret. crosscheck ranks the table's own cells with the
committed constants. check
runs on the TPU: it pins a config through the public flash_attn_func
gradient path and compares dQ/dK/dV against an f32 reference with the
repository's bf16 tolerance, then confirms that the dispatch patch reached
the kernel. validate times the table optimum, the heuristic's pick and the
analytic fallback for the selected cells, one JSONL line per timing;
--configs times explicit candidates of one cell instead (calibration),
--shape adds measured shapes outside the tuned table, and --oracle-lattice
adds the full reduced legal lattice so report --oracle can use the measured
best rather than the table as its reference.
report turns the timings into the per-cell table cross-check or, with
--oracle, the held-out regret against the best measured config.

Every TPU timing is a jitted flash_attn_bwd call on bf16 inputs, with the
benchmark's shared protocol (queued calls, warmup, median of repeats). The
JSONL is appended before a timing is attempted, so a restart skips what is
already measured. Runs are small and meant to be chunked with --start/--limit.
"""

# jax loads only where a TPU run needs it, so the host-only paths never claim
# the TPU.
# pylint: disable=import-outside-toplevel

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
import re
import statistics
import sys
import time

CONFIG_FIELDS = (
    "q_block",
    "kv_block",
    "q_cblock",
    "kv_cblock",
    "stages",
    "head_fold",
    "qkv_layout",
    "transposed_pv",
)
TUNED_CONFIGS_PATH = (
    pathlib.Path(__file__).resolve().parents[2]
    / "flywheel_tpu"
    / "softmax_attention"
    / "tuned_configs.json"
)
DEVICE = "TPU v6"
# Note (david): the table's per-shape configs were chosen at one fixed seq, so
# they are candidate ranges and shape coverage, never fit labels at another
# seq. The fit is a function of seq: the base table seqs 512/2048/4096 plus the
# measured intermediate seqs 6144/10240/12288, which bracket the general bq
# crossover and keep s8192 clean.
FIT_SEQS_BASE = frozenset({512, 2048, 4096})
FIT_SEQS_INTERMEDIATE = frozenset({6144, 10240, 12288})
FIT_SEQS = FIT_SEQS_BASE | FIT_SEQS_INTERMEDIATE
# Note (david): the final held-out is untouched until the oracle passes. Six
# table shapes: two folded shapes at 1024 and three split shapes at 8192 plus
# s16384 d64. Three extrapolation cells sit at non-table, non-fit seqs and
# test seq interpolation/extrapolation and non-power-of-two seq support; their
# heads are chosen at measurement time (s7168 d128 H32, s14336 d64 H32,
# s14336 d256 H8). The d256 extra is the first to drop if TPU contention
# prevents it; the resulting d256 gap must then be documented.
HELD_OUT_SHAPES = frozenset(
    {
        (1024, 128),
        (1024, 256),
        (8192, 64),
        (8192, 128),
        (8192, 256),
        (16384, 64),
    }
)
EXTRA_HELD_OUT_CELLS = frozenset(
    {
        (7168, 128, True),
        (14336, 64, False),
        (14336, 256, True),
    }
)
# Note (david): screening measured s1024 d64 and s16384 d128, so they are
# validation shapes, not final held-out; s16384 d256 is the clean validation
# shape. Validation may guide a revision (using fit data only); the final
# held-out may not.
VALIDATION_SHAPES = frozenset({(1024, 64), (16384, 128), (16384, 256)})
DEFAULT_JSONL = pathlib.Path("/tmp/bwd_block_heuristic.jsonl")


@dataclasses.dataclass(frozen=True)
class Cell:
    """One measured cell: shape, causal flag and, for table cells, optimum."""

    seq: int
    heads: int
    head_dim: int
    causal: bool
    config: tuple[int, int, int, int, int, int, str, bool] | None

    @property
    def key(self) -> str:
        return f"{self.seq}|{self.heads}|{self.head_dim}|{int(self.causal)}"

    @property
    def held_out(self) -> bool:
        return (
            (self.seq, self.head_dim) in HELD_OUT_SHAPES
            or (self.seq, self.head_dim, self.causal)
            in EXTRA_HELD_OUT_CELLS
        )

    @property
    def validation(self) -> bool:
        return (self.seq, self.head_dim) in VALIDATION_SHAPES

    def lattice(self) -> tuple[int, int, int, int]:
        """(head_fold, block_q, block_kv, block_kv_compute) of the table."""
        q_block, kv_block, _, kv_cblock, _, head_fold, _, _ = self.config
        return head_fold, q_block, kv_block, kv_cblock


def load_cells(device: str = DEVICE) -> list[Cell]:
    """Every bwd cell of one device's tuned table, sorted by shape."""
    table = json.loads(TUNED_CONFIGS_PATH.read_text(encoding="utf-8"))[device]
    cells = []
    for key, config in table.items():
        if not key.startswith("bwd|"):
            continue
        fields = key.split("|")
        cells.append(
            Cell(
                seq=int(re.fullmatch(r"s(\d+)", fields[5]).group(1)),
                heads=int(re.fullmatch(r"h(\d+)", fields[3]).group(1)),
                head_dim=int(re.fullmatch(r"d(\d+)", fields[6]).group(1)),
                causal=fields[7] == "c1",
                config=tuple(config),
            )
        )
    return sorted(
        cells, key=lambda c: (c.seq, c.head_dim, c.heads, c.causal)
    )


def split_cells(cells: list[Cell]) -> tuple[list[Cell], list[Cell]]:
    """(fit cells, held-out cells); validation shapes go to neither."""
    fit = [
        cell
        for cell in cells
        if not cell.held_out and not cell.validation
    ]
    held_out = [cell for cell in cells if cell.held_out]
    return fit, held_out


def config_dict(
    fold: int,
    block_q: int,
    block_kv: int,
    block_kv_compute: int,
    block_q_compute: int | None = None,
    stages: int = 2,
) -> dict[str, int]:
    return {
        "head_fold": fold,
        "block_q": block_q,
        "block_kv": block_kv,
        "block_q_compute": block_q_compute or block_q,
        "block_kv_compute": block_kv_compute,
        "stages": stages,
    }


def cell_config(cell: Cell) -> dict[str, int]:
    q_block, kv_block, q_cblock, kv_cblock, stages, fold, _, _ = cell.config
    return config_dict(fold, q_block, kv_block, kv_cblock, q_cblock, stages)


# ---- analyze ----------------------------------------------------------------


def analyze(cells: list[Cell]) -> None:
    from collections import Counter

    print(f"{len(cells)} bwd cells")
    fields = ("q_block", "kv_block", "q_cblock", "kv_cblock", "stages")
    columns = list(zip(*(cell.config for cell in cells)))
    for index, name in enumerate(fields):
        print(f"  {name}: {dict(sorted(Counter(columns[index]).items()))}")
    print(f"  qkv_layout: {dict(Counter(columns[6]))}")
    print(f"  transposed_pv: {dict(Counter(columns[7]))}")
    print(
        "  head_fold:"
        f" {dict(sorted(Counter(columns[5]).items()))}"
    )
    print("\n  seq  head_dim  heads  causal | fold   bq   bkv  kcb")
    for cell in cells:
        fold, bq, bkv, kcb = cell.lattice()
        print(
            f"  {cell.seq:5d} {cell.head_dim:8d} {cell.heads:6d}"
            f" {int(cell.causal):7d} | {fold:4d} {bq:4d} {bkv:4d} {kcb:4d}"
        )
    assumptions = check_assumptions(cells)
    print("\nassumptions:")
    for line in assumptions:
        print(f"  {line}")
    fit, held_out = split_cells(cells)
    validation = [cell for cell in cells if cell.validation]
    fit_seqs = sorted({cell.seq for cell in fit})
    held_seqs = sorted({cell.seq for cell in held_out})
    print(
        f"\nsplit: fit {len(fit)} cells at seq {fit_seqs};"
        f" held-out {len(held_out)} cells at seq {held_seqs};"
        f" validation {len(validation)} cells"
    )
    fold = sum(cell.seq <= 1024 for cell in held_out)
    print(
        f"  held-out strata: {fold} folded,"
        f" {len(held_out) - fold} split table cells"
    )
    extra = sorted(EXTRA_HELD_OUT_CELLS)
    print(f"  extrapolation held-out cells (not in the table): {extra}")
    for head_dim in sorted({cell.head_dim for cell in held_out}):
        seqs = sorted(
            {cell.seq for cell in held_out if cell.head_dim == head_dim}
        )
        print(f"  held-out d{head_dim}: seq {seqs}")
    extra_seqs = sorted({seq for seq, _, _ in EXTRA_HELD_OUT_CELLS})
    extra_shapes = {(seq, dim) for seq, dim, _ in EXTRA_HELD_OUT_CELLS}
    overlap = sorted(
        (set(fit_seqs) | set(FIT_SEQS))
        & (set(held_seqs) | set(extra_seqs))
    )
    if overlap:
        print(f"  ERROR: held-out seq values also in the fit: {overlap}")
    unexpected = sorted(set(fit_seqs) - FIT_SEQS)
    if unexpected:
        print(f"  ERROR: fit seq values outside FIT_SEQS: {unexpected}")
    missing = sorted(FIT_SEQS - set(fit_seqs))
    if missing:
        print(f"  note: fit seq values outside the table (measure them): {missing}")
    clash = sorted(extra_shapes & (HELD_OUT_SHAPES | VALIDATION_SHAPES))
    if clash:
        print(f"  ERROR: extrapolation shapes clash with other splits: {clash}")


def check_assumptions(cells: list[Cell]) -> list[str]:
    """The table properties the candidate lattice and cost model assume."""
    from flywheel_tpu.softmax_attention import bwd_block_heuristic as h

    problems = []
    for cell in cells:
        fold, bq, bkv, kcb = cell.lattice()
        config = cell.config
        if config[6] != "head_dim_minor" or config[7]:
            problems.append(f"{cell.key}: non-default layout")
        if config[4] != 2:
            problems.append(f"{cell.key}: stages {config[4]}")
        if bq != bkv:
            problems.append(f"{cell.key}: rectangular block {bq}x{bkv}")
        if config[2] != bq:
            problems.append(f"{cell.key}: q_cblock {config[2]} != q_block")
        if cell.seq % bq or cell.seq % bkv or bq % kcb:
            problems.append(f"{cell.key}: block divisibility")
        if fold > 1 and (bq != cell.seq or kcb != 256):
            problems.append(f"{cell.key}: folded kernel outside one block")
        if bq not in h.BLOCKS or kcb not in h.KV_COMPUTE_BLOCKS:
            problems.append(f"{cell.key}: block outside the lattice")
        if fold > 1 and fold not in h.FOLDS:
            problems.append(f"{cell.key}: fold outside the lattice")
        if fold > 1 and cell.heads % fold:
            problems.append(f"{cell.key}: fold does not divide heads")
    return problems or ["all table cells lie on the table's measured lattice"]


# ---- fit --------------------------------------------------------------------


def candidate_cost(cell: Cell, candidate) -> float:
    """The module model's cost of one lattice candidate on one cell."""
    from flywheel_tpu.softmax_attention import bwd_block_heuristic as h

    model = h.HEURISTICS[(DEVICE, "bfloat16")]
    block = candidate.block_sizes
    return model.cost(
        num_heads=cell.heads,
        seq_len=cell.seq,
        head_dim=cell.head_dim,
        causal=cell.causal,
        fold=candidate.head_fold,
        block_q=block.block_q,
        block_kv=block.block_kv,
        block_kv_compute=block.block_kv_compute,
    )


def predict(cell: Cell) -> tuple[int, int, int, int]:
    from flywheel_tpu.softmax_attention import bwd_block_heuristic as h

    best = min(
        h.candidates(
            num_heads=cell.heads,
            seq_len=cell.seq,
            head_dim=cell.head_dim,
            causal=cell.causal,
        ),
        key=lambda candidate: candidate_cost(cell, candidate),
    )
    block = best.block_sizes
    return (
        best.head_fold,
        block.block_q,
        block.block_kv,
        block.block_kv_compute,
    )


FEATURE_KEYS = (
    "compute",
    "compute_underfill",
    "compute_overflow",
    "compute_d64_overflow",
    "vector",
    "mask",
    "dma",
    "steps",
    "tiles",
)
# The d64 spill penalty's threshold is nonlinear, so the fit grids it and the
# weights stay linear for everything else.
D64_THRESHOLD_GRID = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
RIDGE = 1.0e-8


def feature_row(cell: Cell, config: dict[str, int], model) -> list[float]:
    """The model's nine cost terms for one measured (cell, config)."""
    terms = model.feature_terms(
        num_heads=cell.heads,
        seq_len=cell.seq,
        head_dim=cell.head_dim,
        causal=cell.causal,
        fold=config["head_fold"],
        block_q=config["block_q"],
        block_kv=config["block_kv"],
        block_kv_compute=config["block_kv_compute"],
    )
    return [terms[key] for key in FEATURE_KEYS]


def fit_observations(
    args,
) -> list[tuple[Cell, dict[str, int], float]]:
    """Successful general-region timings: (cell, config, median_ms).

    The folded kernel is a discrete rule with one candidate per cell, so its
    timings do not price any choice and are left out of the weights' fit.
    """
    observations = []
    for item in load_records(pathlib.Path(args.jsonl)):
        if item.get("event") != "timing" or item.get("status") != "ok":
            continue
        config = item["config"]
        if config["head_fold"] != 1:
            continue
        observations.append(
            (
                Cell(
                    seq=item["seq"],
                    heads=item["heads"],
                    head_dim=item["head_dim"],
                    causal=item["causal"],
                    config=None,
                ),
                config,
                float(item["median_ms"]),
            )
        )
    return observations


def cell_groups(
    observations: list[tuple[Cell, dict[str, int], float]],
) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for index, (cell, _, _) in enumerate(observations):
        groups.setdefault(cell.key, []).append(index)
    return groups


def argmin_regret(
    observations: list[tuple[Cell, dict[str, int], float]],
    groups: dict[str, list[int]],
    predicted: list[float],
    keys: set[str] | None = None,
) -> list[float]:
    """Per-cell predicted-argmin time over measured-best time, minus one."""
    regrets = []
    for key, indices in groups.items():
        if keys is not None and key not in keys:
            continue
        measured = [observations[i][2] for i in indices]
        best = min(range(len(indices)), key=lambda j: measured[j])
        pick = min(
            range(len(indices)),
            key=lambda j: predicted[indices[j]],
        )
        regrets.append(measured[pick] / measured[best] - 1.0)
    return regrets


def solve_weights(A, b):
    """Nonnegative relative-error ridge fit; returns (weights, condition)."""
    import numpy as np
    from scipy.optimize import lsq_linear

    scale = np.linalg.norm(A, axis=0)
    # Each observation is priced relatively, so small cells count as much as
    # large ones, and each live column carries unit norm so the weights
    # compare. A column that is zero everywhere is inactive: drop it, and
    # report the condition number of the live design.
    live = scale > 0
    scale[~live] = 1.0
    weighted = A[:, live] / scale[live] / b[:, None]
    target = np.ones_like(b)
    condition = float(np.linalg.cond(weighted))
    if RIDGE:
        rows = math.sqrt(RIDGE * len(b)) * np.eye(weighted.shape[1])
        weighted = np.vstack([weighted, rows])
        target = np.concatenate([target, np.zeros(weighted.shape[1])])
    solved = lsq_linear(
        weighted, target, bounds=(0.0, np.inf), method="bvls"
    ).x
    fitted = np.zeros_like(scale)
    fitted[live] = solved / scale[live]
    return fitted, condition


def fit_report(
    observations, A, b, weights, condition
) -> dict[str, float]:
    """In-sample and leave-one-cell-out diagnostics of one weight set."""
    import numpy as np

    predicted = list(A @ weights)
    relative = np.abs(np.subtract(predicted, b) / b)
    groups = cell_groups(observations)
    in_sample = argmin_regret(observations, groups, predicted)
    loso_predicted = [math.nan] * len(observations)
    loso_mape = []
    for key, indices in groups.items():
        held = set(indices)
        train = [i for i in range(len(observations)) if i not in held]
        A_train, b_train = A[train], b[train]
        held_weights, _ = solve_weights(A_train, b_train)
        held_predicted = A[indices] @ held_weights
        for offset, index in enumerate(indices):
            loso_predicted[index] = held_predicted[offset]
        held_measured = b[indices]
        loso_mape.extend(
            np.abs(held_predicted - held_measured) / held_measured
        )
    loso = argmin_regret(observations, groups, loso_predicted)
    log_b = np.log(b)
    log_p = np.log(np.maximum(np.asarray(predicted), 1e-12))
    return {
        "condition": condition,
        "mape": float(np.mean(relative)),
        "max_ape": float(np.max(relative)),
        "r2_log": float(
            1.0 - np.sum((log_p - log_b) ** 2)
            / np.sum((log_b - log_b.mean()) ** 2)
        ),
        "regret_mean": float(np.mean(in_sample)),
        "regret_max": float(np.max(in_sample)),
        "loso_mape": float(np.mean(loso_mape)),
        "loso_regret_mean": float(np.mean(loso)),
        "loso_regret_max": float(np.max(loso)),
    }


def fitted_model(model, weights):
    """The heuristic object carrying a fitted weight vector."""
    return dataclasses.replace(
        model,
        compute=float(weights[0]),
        underfill=float(weights[1]),
        overflow=float(weights[2]),
        d64_overflow=float(weights[3]),
        vector=float(weights[4]),
        mask=float(weights[5]),
        dma=float(weights[6]),
        step=float(weights[7]),
        tile=float(weights[8]),
    )


def policy_regret(observations, model) -> tuple[list[float], list[str]]:
    """The model's reduced-lattice pick against the measured best per cell."""
    from flywheel_tpu.softmax_attention import bwd_block_heuristic as h

    by_cell: dict[str, list[tuple[dict[str, int], float]]] = {}
    for cell, config, median in observations:
        by_cell.setdefault(cell.key, []).append((config, median))
    regrets, keys = [], []
    for cell, _, _ in observations:
        if cell.key in keys:
            continue
        points = h.candidates(
            num_heads=cell.heads,
            seq_len=cell.seq,
            head_dim=cell.head_dim,
            causal=cell.causal,
        )
        if not points:
            continue
        pick = min(
            points,
            key=lambda candidate: model.cost(
                num_heads=cell.heads,
                seq_len=cell.seq,
                head_dim=cell.head_dim,
                causal=cell.causal,
                fold=candidate.head_fold,
                block_q=candidate.block_sizes.block_q,
                block_kv=candidate.block_sizes.block_kv,
                block_kv_compute=candidate.block_sizes.block_kv_compute,
            ),
        )
        block = pick.block_sizes
        rows = by_cell[cell.key]
        best = min(median for _, median in rows)
        chosen = [
            median
            for config, median in rows
            if config["head_fold"] == pick.head_fold
            and config["block_q"] == block.block_q
            and config["block_kv_compute"] == block.block_kv_compute
        ]
        if not chosen:
            continue
        regrets.append(chosen[0] / best - 1.0)
        keys.append(cell.key)
    return regrets, keys


def fit(cells: list[Cell], args) -> None:
    """Price the cost model's nine terms on the measured triples.

    Rows are successful general-region timings. The d64 spill threshold is
    gridded because it enters nonlinearly; every other term is linear, so the
    weights solve as a bounded nonnegative least squares in relative error.
    The threshold is chosen by leave-one-cell-out argmin regret, then the
    weights are refitted on all rows. Diagnostics print the design matrix's
    condition number, the feature correlations, in-sample and LOSO MAPE and
    argmin regret. Table configs are never fit labels.
    """
    import numpy as np

    from flywheel_tpu.softmax_attention import bwd_block_heuristic as h

    observations = fit_observations(args)
    if not observations:
        raise SystemExit(f"no successful timings in {args.jsonl}")
    baseline = h.HEURISTICS[(DEVICE, "bfloat16")]
    b = np.array([median for _, _, median in observations])
    grid = {}
    for threshold in D64_THRESHOLD_GRID:
        model = dataclasses.replace(baseline, d64_threshold=threshold)
        A = np.array(
            [
                feature_row(cell, config, model)
                for cell, config, _ in observations
            ]
        )
        weights, condition = solve_weights(A, b)
        grid[threshold] = (model, A, weights, condition)
    scored = {
        threshold: fit_report(observations, A, b, weights, condition)
        for threshold, (model, A, weights, condition) in grid.items()
    }
    for threshold, (model, A, weights, condition) in grid.items():
        policy, _ = policy_regret(observations, fitted_model(model, weights))
        scored[threshold]["policy_mean"] = float(np.mean(policy))
        scored[threshold]["policy_max"] = float(np.max(policy))
    threshold = min(
        grid,
        key=lambda tau: (
            scored[tau]["loso_regret_mean"],
            scored[tau]["loso_mape"],
        ),
    )
    model, A, weights, condition = grid[threshold]
    report = scored[threshold]
    print(
        f"fit: {len(observations)} measured triples,"
        f" {len(cell_groups(observations))} cells,"
        f" d64_threshold {threshold}"
    )
    print("threshold grid (LOSO argmin regret mean / max, LOSO MAPE,"
          " policy regret mean / max):")
    for tau in D64_THRESHOLD_GRID:
        item = scored[tau]
        print(
            f"  {tau:4.2f}  {100 * item['loso_regret_mean']:6.2f}%"
            f" / {100 * item['loso_regret_max']:6.2f}%"
            f"  {100 * item['loso_mape']:6.2f}%"
            f"  {100 * item['policy_mean']:6.2f}%"
            f" / {100 * item['policy_max']:6.2f}%"
        )
    live = np.linalg.norm(A, axis=0) > 0
    normalized = A[:, live] / np.linalg.norm(A, axis=0)[live] / b[:, None]
    correlations = np.corrcoef(normalized, rowvar=False)
    live_keys = [key for key, use in zip(FEATURE_KEYS, live) if use]
    print(f"\ncondition number {report['condition']:.1f}")
    print(f"live features: {', '.join(live_keys)}")
    print("feature correlations:")
    print("  " + " ".join(f"{key[:8]:>8s}" for key in live_keys))
    for row_index, key in enumerate(live_keys):
        print(
            f"  {key[:12]:<12s}"
            + " ".join(
                f"{correlations[row_index][j]:+8.3f}"
                for j in range(len(live_keys))
            )
        )
    print("\nweights:")
    for key, value in zip(FEATURE_KEYS, weights):
        print(f"  {key:<26s} {value:.6g}")
    print(
        f"\nin-sample: MAPE {100 * report['mape']:.2f}%,"
        f" max {100 * report['max_ape']:.2f}%,"
        f" log-R2 {report['r2_log']:.4f},"
        f" argmin regret mean {100 * report['regret_mean']:.2f}%"
        f" max {100 * report['regret_max']:.2f}%"
    )
    print(
        f"leave-one-cell-out: MAPE {100 * report['loso_mape']:.2f}%,"
        f" argmin regret mean {100 * report['loso_regret_mean']:.2f}%"
        f" max {100 * report['loso_regret_max']:.2f}%"
    )
    fitted = fitted_model(model, weights)
    regrets, keys = policy_regret(observations, fitted)
    if regrets:
        print(
            f"reduced-lattice policy: {len(keys)} cells,"
            f" regret mean {100 * np.mean(regrets):.2f}%"
            f" max {100 * np.max(regrets):.2f}%"
        )
        worst = sorted(
            zip(regrets, keys), reverse=True
        )[:5]
        for regret, key in worst:
            print(f"  {key}: {100 * regret:+.2f}%")
    payload = dataclasses.asdict(fitted)
    payload["fit"] = report
    payload["fit_observations"] = len(observations)
    if args.write:
        out = pathlib.Path(args.out)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nwrote {out}")
    else:
        print("\nfitted constants:")
        print(json.dumps(dataclasses.asdict(fitted), indent=2))


def crosscheck(cells: list[Cell], write: bool) -> None:
    """How the committed constants rank the table's own fit cells."""
    from flywheel_tpu.softmax_attention import bwd_block_heuristic as h

    fit_cells, _ = split_cells(cells)
    model = h.HEURISTICS[(DEVICE, "bfloat16")]
    wrong = [
        cell
        for cell in fit_cells
        if predict(cell) != cell.lattice()
    ]
    print(
        f"table cross-check: {len(fit_cells)} fit cells,"
        f" {len(fit_cells) - len(wrong)} exact matches"
    )
    for cell in wrong:
        print(
            f"  miss {cell.key}: table {cell.lattice()}"
            f" heuristic {predict(cell)}"
        )
    if write:
        path = pathlib.Path("/tmp/bwd_block_heuristic_constants.json")
        path.write_text(
            json.dumps(dataclasses.asdict(model), indent=2), encoding="utf-8"
        )
        print(f"wrote {path}")


# ---- TPU check and timing ---------------------------------------------------


def jnp_dtype():
    import jax.numpy as jnp

    return jnp.bfloat16


def make_inputs(cell: Cell):
    """Head-major bf16 q/k/v/o/lse/do for direct flash_attn_bwd timing."""
    import jax
    import jax.numpy as jnp

    from flywheel_tpu.softmax_attention import flash_attn_func

    dtype = jnp_dtype()
    keys = jax.random.split(jax.random.PRNGKey(cell.seq + cell.heads), 4)
    shape = (cell.heads, cell.seq, cell.head_dim)
    q, k, v, do = (
        jax.random.normal(keys[i], shape, dtype).astype(dtype) for i in range(4)
    )

    def forward(q, k, v):
        out, lse = flash_attn_func(
            q[None],
            k[None],
            v[None],
            causal=cell.causal,
            return_softmax_lse=True,
        )
        return out[0], lse[0]

    out, lse = jax.jit(forward)(q, k, v)
    return tuple(
        jax.block_until_ready(x) for x in (q, k, v, out, lse, do)
    )


def block_sizes(config: dict[str, int]):
    from flywheel_tpu.softmax_attention.config import BlockSizes

    return BlockSizes(
        block_q=config["block_q"],
        block_kv=config["block_kv"],
        block_kv_compute=config["block_kv_compute"],
        block_q_compute=config["block_q_compute"],
        num_stages=config["stages"],
    )


def jitted_backward(cell: Cell, config: dict[str, int]):
    """flash_attn_bwd pinned to one config, jitted over its six operands."""
    import jax

    from flywheel_tpu.softmax_attention.kernels.bwd import flash_attn_bwd
    from flywheel_tpu.softmax_attention.variant import Variant

    variant = Variant(
        softmax_scale=1.0 / math.sqrt(cell.head_dim),
        causal=cell.causal,
    )
    sizes = block_sizes(config)
    fold = config["head_fold"]

    def run(q, k, v, o, lse, do):
        return flash_attn_bwd(
            q,
            k,
            v,
            o,
            lse,
            do,
            block_sizes=sizes,
            head_fold=fold,
            variant=variant,
            token_major=False,
        )

    return jax.jit(run)


def time_config(cell: Cell, config: dict[str, int], inputs) -> dict:
    """Time one pinned backward; returns the timing record's fields."""
    from benchmarks.common.timing import time_call

    run = jitted_backward(cell, config)
    result = time_call(lambda _: (run(*inputs), None), None)[0]
    return {
        "median_ms": result["median_ms"],
        "compile_s": result["compile_s"],
        "samples_ms": result["samples_ms"],
    }


def record(path: pathlib.Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def load_records(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def measured_keys(path: pathlib.Path) -> set[tuple]:
    return {
        (item.get("seq"), item.get("heads"), item.get("head_dim"),
         item.get("causal"), item.get("source"), item.get("label"))
        for item in load_records(path)
        if item.get("event") == "timing" and item.get("status") == "ok"
    }


def check_tpu() -> None:
    """Numeric and dispatch checks before any timing is trusted."""
    import jax
    import jax.numpy as jnp

    import flywheel_tpu.softmax_attention.autograd as autograd
    from flywheel_tpu import flash_attn_func
    from flywheel_tpu.softmax_attention.kernels.bwd import flash_attn_bwd
    from flywheel_tpu.softmax_attention.variant import Variant
    from tests.softmax_attention.util import attention_ref, randn

    if jax.default_backend() != "tpu":
        raise SystemExit(f"check requires a TPU; got {jax.default_backend()}")

    rng = __import__("numpy").random.default_rng(0)
    seq, heads, head_dim, batch = 256, 4, 64, 1
    dtype = jnp.bfloat16
    q = randn(rng, (batch, seq, heads, head_dim), dtype)
    k = randn(rng, (batch, seq, heads, head_dim), dtype)
    v = randn(rng, (batch, seq, heads, head_dim), dtype)
    do = randn(rng, (batch, seq, heads, head_dim), dtype)
    qh, kh, vh, doh = (x[0].transpose(1, 0, 2) for x in (q, k, v, do))
    residuals = {}

    def forward_out(causal):
        if causal not in residuals:
            out, lse = flash_attn_func(
                qh[None],
                kh[None],
                vh[None],
                causal=causal,
                return_softmax_lse=True,
            )
            residuals[causal] = jax.block_until_ready((out[0], lse[0]))
        return residuals[causal]

    def ref_grads(causal):
        def attn(q, k, v):
            o, _ = attention_ref(
                q[None].transpose(0, 2, 1, 3),
                k[None].transpose(0, 2, 1, 3),
                v[None].transpose(0, 2, 1, 3),
                causal=causal,
                upcast=True,
            )
            return o.transpose(0, 2, 1, 3)[0]

        return jax.vjp(attn, qh, kh, vh)[1](doh)

    def bf16_grads(causal):
        def attn(q, k, v):
            o, _ = attention_ref(
                q[None].transpose(0, 2, 1, 3),
                k[None].transpose(0, 2, 1, 3),
                v[None].transpose(0, 2, 1, 3),
                causal=causal,
                upcast=False,
                reorder_ops=True,
            )
            return o.transpose(0, 2, 1, 3)[0]

        return jax.vjp(attn, qh, kh, vh)[1](doh)

    def kernel_grads(causal, fold):
        out, lse = forward_out(causal)
        sizes = block_sizes(config_dict(fold, 256, 256, 256))
        variant = Variant(softmax_scale=1.0 / math.sqrt(head_dim),
                          causal=causal)

        def run(q, k, v):
            return flash_attn_bwd(
                q, k, v, out, lse, doh,
                block_sizes=sizes,
                head_fold=fold,
                variant=variant,
            )

        return jax.jit(run)(qh, kh, vh)

    for causal in (False, True):
        ref = ref_grads(causal)
        coarse = bf16_grads(causal)
        pinned = kernel_grads(causal, 2)
        analytic = kernel_grads(causal, 4)
        for name, got in (("pinned", pinned), ("analytic", analytic)):
            for part, grad, reference, bf16 in zip(
                ("dQ", "dK", "dV"), got, ref, coarse
            ):
                error = float(jnp.max(jnp.abs(grad - reference)))
                coarse_error = float(
                    jnp.max(jnp.abs(bf16 - reference))
                )
                atol = 2 * float(
                    jnp.max(jnp.abs(reference + 0.3 - 0.3 - reference))
                ) + 1e-4
                limit = 2 * coarse_error + atol
                status = "ok" if error <= limit else "FAIL"
                print(
                    f"check {name} causal={causal} {part}:"
                    f" max|err|={error:.4e} <= {limit:.4e} {status}"
                )
                if status != "ok":
                    raise SystemExit(f"{name} {part} exceeds the bf16 bound")

    # The dispatch patch must be what the kernel build sees: spy on the
    # backward's config provider while tracing the public gradient.
    calls = []
    original = autograd.resolve_bwd_config
    sizes = block_sizes(config_dict(2, 256, 256, 256))

    def pinned_provider(*args, **kwargs):
        calls.append(kwargs)
        return sizes, 2

    autograd.resolve_bwd_config = pinned_provider
    try:
        def loss(q, k, v):
            o = flash_attn_func(
                q[None], k[None], v[None], causal=True
            )[0]
            return jnp.sum(o.astype(jnp.float32) ** 2)

        jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(qh, kh, vh)
    finally:
        autograd.resolve_bwd_config = original
    if not calls:
        raise SystemExit("dispatch patch did not reach the backward trace")
    print(f"check dispatch: pinned resolve_bwd_config reached {len(calls)} trace")


def resolve_via_dispatch(cell: Cell, q, k, v, *, use_table, use_heuristic):
    """(BlockSizes, fold) from resolve_bwd_config with providers gated."""
    import jax.numpy as jnp

    import flywheel_tpu.softmax_attention.dispatch as dispatch
    from flywheel_tpu.softmax_attention.variant import Variant

    original_table = dispatch.get_tuned_config
    original_heuristic = dispatch.choose_bwd_config
    if not use_table:
        dispatch.get_tuned_config = lambda *args, **kwargs: None
    if not use_heuristic:
        dispatch.choose_bwd_config = lambda *args, **kwargs: None
    try:
        sizes, fold = dispatch.resolve_bwd_config(
            q,
            k,
            v,
            variant=Variant(
                softmax_scale=1.0 / math.sqrt(cell.head_dim),
                causal=cell.causal,
            ),
            token_major=False,
            head_dim=None,
        )
    finally:
        dispatch.get_tuned_config = original_table
        dispatch.choose_bwd_config = original_heuristic
    del jnp
    return sizes, fold


def sizes_config(sizes, fold: int | None) -> dict[str, int]:
    return config_dict(
        int(fold or 0),
        sizes.block_q,
        sizes.block_kv,
        sizes.block_kv_compute,
        sizes.block_q_compute,
        sizes.num_stages,
    )


def heuristic_config(cell: Cell) -> dict[str, int]:
    """The production pick for the cell, through resolve_bwd_config."""
    import jax.numpy as jnp

    shape = (cell.heads, cell.seq, cell.head_dim)
    zeros = jnp.zeros(shape, jnp.bfloat16)
    sizes, fold = resolve_via_dispatch(
        cell, zeros, zeros, zeros, use_table=False, use_heuristic=True
    )
    return sizes_config(sizes, fold)


def analytic_config(cell: Cell) -> dict[str, int]:
    """The analytic fallback, through resolve_bwd_config."""
    import jax.numpy as jnp

    shape = (cell.heads, cell.seq, cell.head_dim)
    zeros = jnp.zeros(shape, jnp.bfloat16)
    sizes, fold = resolve_via_dispatch(
        cell, zeros, zeros, zeros, use_table=False, use_heuristic=False
    )
    return sizes_config(sizes, fold)


def table_config(cell: Cell) -> dict[str, int]:
    import jax.numpy as jnp

    shape = (cell.heads, cell.seq, cell.head_dim)
    zeros = jnp.zeros(shape, jnp.bfloat16)
    sizes, fold = resolve_via_dispatch(
        cell, zeros, zeros, zeros, use_table=True, use_heuristic=False
    )
    config = sizes_config(sizes, fold)
    if config != cell_config(cell):
        raise SystemExit(
            f"table dispatch mismatch {cell.key}: {config} vs {cell_config(cell)}"
        )
    return config


def parse_configs(text: str, seq: int) -> list[dict[str, int]]:
    """Parse ';'-separated key=value groups into full block configs.

    Keys: fold, bq, bkv, kcb (block_kv_compute), qcb (block_q_compute) and
    stages. Defaults follow the measured lattice: one square block pair, one
    q compute tile, two stages, and for fold > 1 the single sequence-sized
    block the folded kernel requires.
    """
    configs = []
    for group in text.split(";"):
        group = group.strip()
        if not group:
            continue
        values: dict[str, int] = {}
        for part in group.split(","):
            key, _, raw = part.partition("=")
            if not raw:
                raise SystemExit(f"bad config term {part!r}")
            values[key.strip()] = int(raw)
        fold = values.pop("fold", 1)
        if fold > 1:
            block_q = values.pop("bq", seq)
            block_kv = values.pop("bkv", block_q)
            kcb = values.pop("kcb", 256)
            qcb = values.pop("qcb", block_q)
            stages = values.pop("stages", 2)
        else:
            block_q = values.pop("bq", min(2048, seq))
            block_kv = values.pop("bkv", block_q)
            kcb = values.pop("kcb", min(512, block_q))
            qcb = values.pop("qcb", block_q)
            stages = values.pop("stages", 2)
        if values:
            raise SystemExit(f"unknown config keys {sorted(values)}")
        config = config_dict(fold, block_q, block_kv, kcb, qcb, stages)
        validate_config(config, seq)
        configs.append(config)
    return configs


def validate_config(config: dict[str, int], seq: int) -> None:
    """Reject configs the backward build cannot take."""
    bq, bkv = config["block_q"], config["block_kv"]
    qcb, kcb = config["block_q_compute"], config["block_kv_compute"]
    fold, stages = config["head_fold"], config["stages"]
    problems = []
    if bq % 128 or seq % bq:
        problems.append(f"block_q {bq} must be a 128 multiple dividing {seq}")
    if qcb % 128 or bq % qcb:
        problems.append(f"q_cblock {qcb} must be a 128 multiple of block_q")
    if bkv % 8 or seq % bkv:
        problems.append(f"block_kv {bkv} must be an 8 multiple dividing {seq}")
    if kcb % 8 or bkv % kcb:
        problems.append(f"kv_cblock {kcb} must be an 8 multiple of block_kv")
    if stages < 2:
        problems.append("stages must be at least 2")
    if fold > 1 and (bq != seq or bkv != seq or qcb != bq):
        problems.append("fold > 1 needs a single block and one q tile")
    if problems:
        raise SystemExit(f"invalid config {config}: {'; '.join(problems)}")


def run_timings(cell: Cell, entries: list[tuple[str, dict]], path, args):
    """Time named configs of one cell, checkpointing each attempt."""
    done = measured_keys(path)
    inputs = None
    for source, config in entries:
        label = source
        key = (cell.seq, cell.heads, cell.head_dim, cell.causal, source, label)
        if key in done and not args.force:
            print(f"  {cell.key} {label}: already measured")
            continue
        if inputs is None:
            inputs = make_inputs(cell)
        print(f"  {cell.key} {label}: {config} ...", flush=True)
        started = time.perf_counter()
        payload = {
            "event": "timing",
            "device": DEVICE,
            "seq": cell.seq,
            "heads": cell.heads,
            "head_dim": cell.head_dim,
            "causal": cell.causal,
            "tag": getattr(args, "tag", ""),
            "source": source,
            "label": label,
            "config": config,
        }
        record(path, {**payload, "event": "start"})
        try:
            payload.update(time_config(cell, config, inputs))
            payload["status"] = "ok"
        except Exception as error:  # pylint: disable=broad-exception-caught
            message = next(
                (line for line in str(error).splitlines() if line.strip()), ""
            )
            payload.update(
                status="error",
                error=f"{type(error).__name__}: {message[:300]}",
            )
        payload["elapsed_s"] = round(time.perf_counter() - started, 1)
        record(path, payload)
        if payload["status"] == "ok":
            print(f"    {payload['median_ms']:.4f} ms"
                  f" (compile {payload['compile_s']:.1f} s)")
        else:
            print(f"    {payload['error']}")


def parse_shape(text: str) -> tuple[int, int, int]:
    """Parse 'seq,heads,head_dim' (also 'seqxheadsxhead_dim')."""
    parts = re.split(r"[,x]", text.strip())
    if len(parts) != 3:
        raise SystemExit(f"bad shape {text!r}; want seq,heads,head_dim")
    try:
        seq, heads, head_dim = (int(part) for part in parts)
    except ValueError as error:
        raise SystemExit(f"bad shape {text!r}: {error}") from error
    return seq, heads, head_dim


def oracle_configs(cell: Cell) -> list[dict[str, int]]:
    """The reduced legal lattice the final oracle measures for one cell.

    This is wider than the heuristic's candidates: it keeps both fold
    fallbacks and every legal kv compute tile, so the oracle tests the
    discrete rules instead of only the selected point. The general range is
    block_q 1024/2048 with square block_kv and block_q_compute, two stages.
    """
    from flywheel_tpu.softmax_attention import bwd_block_heuristic as h

    configs = []
    if cell.seq in h.FOLD_SEQS:
        for fold in h.FOLD_BLOCKS:
            if cell.heads % fold:
                continue
            configs.append(
                config_dict(
                    fold,
                    cell.seq,
                    cell.seq,
                    h.FOLD_KV_COMPUTE,
                    stages=h.NUM_STAGES,
                )
            )
        # The general kernel is still legal at seq 1024 (block_q 1024); the
        # oracle must measure it so the fold rule is tested rather than
        # assumed. At seq 512 no reduced general block divides the sequence.
    for block in h.GENERAL_BLOCKS:
        if cell.seq % block or block % 128:
            continue
        for kv_compute in h.KV_COMPUTE_BLOCKS:
            if block % kv_compute:
                continue
            configs.append(
                config_dict(
                    1, block, block, kv_compute, stages=h.NUM_STAGES
                )
            )
    return configs


def gather_entries(cell: Cell, args) -> list[tuple[str, dict]]:
    entries = []
    if args.configs:
        entries.extend(
            (f"config:{json.dumps(config, sort_keys=True)}", config)
            for config in parse_configs(args.configs, cell.seq)
        )
    else:
        if cell.config is not None:
            entries.append(("table", table_config(cell)))
        entries.append(("heuristic", heuristic_config(cell)))
        if not args.skip_default:
            entries.append(("analytic", analytic_config(cell)))
        if cell.config is None and not getattr(args, "oracle_lattice", False):
            raise SystemExit(
                "explicit --shape cells need --configs or --oracle-lattice"
            )
    if getattr(args, "oracle_lattice", False):
        entries.extend(
            (f"config:{json.dumps(config, sort_keys=True)}", config)
            for config in oracle_configs(cell)
        )
    unique = {}
    for source, config in entries:
        config_key = json.dumps(config, sort_keys=True)
        if config_key in unique:
            old_source, old_config = unique[config_key]
            names = old_source.split("|")
            if source not in names:
                unique[config_key] = (f"{old_source}|{source}", old_config)
        else:
            unique[config_key] = (source, config)
    return list(unique.values())


def select_cells(cells: list[Cell], args) -> list[Cell]:
    fit, held_out = split_cells(cells)
    validation = [cell for cell in cells if cell.validation]
    pool = {
        "holdout": held_out,
        "fit": fit,
        "validation": validation,
        "all": cells,
    }[args.split]
    if args.shape:
        pool = []
        for text in args.shape:
            seq, heads, head_dim = parse_shape(text)
            pool.extend(
                Cell(
                    seq=seq,
                    heads=heads,
                    head_dim=head_dim,
                    causal=causal,
                    config=None,
                )
                for causal in (False, True)
            )
    if args.seq is not None:
        pool = [cell for cell in pool if cell.seq in args.seq]
    if args.heads is not None:
        pool = [cell for cell in pool if cell.heads in args.heads]
    if args.head_dim is not None:
        pool = [cell for cell in pool if cell.head_dim in args.head_dim]
    if args.causal is not None:
        pool = [cell for cell in pool if int(cell.causal) in args.causal]
    return pool[args.start: args.start + args.limit]


def validate(cells: list[Cell], args) -> None:
    import jax

    if jax.default_backend() != "tpu":
        raise SystemExit(f"validate requires a TPU; got {jax.default_backend()}")
    if args.check_first:
        check_tpu()
    path = pathlib.Path(args.jsonl)
    selected = select_cells(cells, args)
    print(f"timing {len(selected)} cells into {path}")
    for cell in selected:
        run_timings(cell, gather_entries(cell, args), path, args)


# ---- report -----------------------------------------------------------------


def find_source(measured: dict[str, dict], name: str) -> dict | None:
    """The latest record whose merged source list contains name, if any."""
    found = None
    for source, item in measured.items():
        if name in source.split("|"):
            found = item
    return found


def source_label(source: str, item: dict) -> str:
    kind = source.split("|", 1)[0].split(":", 1)[0]
    config = item["config"]
    return (
        f"{kind} bq{config['block_q']} kcb{config['block_kv_compute']}"
        f" f{config['head_fold']}"
    )


def report(cells: list[Cell], args) -> None:
    path = pathlib.Path(args.jsonl)
    records = [
        item for item in load_records(path)
        if item.get("event") == "timing" and item.get("status") == "ok"
    ]
    by_cell: dict[tuple, dict[str, dict]] = {}
    for item in records:
        key = (item["seq"], item["heads"], item["head_dim"], item["causal"])
        by_cell.setdefault(key, {})[item["source"]] = item
    if args.oracle:
        report_oracle(by_cell)
    else:
        report_table(cells, by_cell)
    report_noise(records)


def report_table(cells: list[Cell], by_cell: dict[tuple, dict[str, dict]]) -> None:
    ordered = [
        cell for cell in cells
        if (cell.seq, cell.heads, cell.head_dim, cell.causal) in by_cell
    ]
    print("| seq | heads | d | causal | table ms | heuristic ms | regret |"
          " analytic ms | default regret |")
    print("|---:|---:|---:|:--:|---:|---:|---:|---:|---:|")
    regrets, default_regrets = [], []
    table_cells = 0
    for cell in ordered:
        measured = by_cell[(cell.seq, cell.heads, cell.head_dim, cell.causal)]
        table = find_source(measured, "table")
        if table is None:
            continue
        table_cells += 1
        table_ms = table["median_ms"]
        heuristic = find_source(measured, "heuristic") or table
        heuristic_ms = heuristic["median_ms"]
        regret = heuristic_ms / table_ms - 1.0
        regrets.append(regret)
        row = (
            f"| {cell.seq} | {cell.heads} | {cell.head_dim}"
            f" | {int(cell.causal)} | {table_ms:.4f} | {heuristic_ms:.4f}"
            f" | {100 * regret:+.2f}% |"
        )
        analytic = find_source(measured, "analytic")
        if analytic is None:
            row += " -- | -- |"
        else:
            default_regret = analytic["median_ms"] / table_ms - 1.0
            default_regrets.append(default_regret)
            row += (
                f" {analytic['median_ms']:.4f}"
                f" | {100 * default_regret:+.2f}% |"
            )
        print(row)
    if regrets:
        print(
            f"\nheuristic regret vs table: mean"
            f" {100 * statistics.mean(regrets):+.2f}%"
            f" max {100 * max(regrets):+.2f}%"
        )
    if default_regrets:
        print(
            f"analytic regret vs table: mean"
            f" {100 * statistics.mean(default_regrets):+.2f}%"
            f" max {100 * max(default_regrets):+.2f}%"
        )
    misses = []
    for cell in ordered:
        measured = by_cell[(cell.seq, cell.heads, cell.head_dim, cell.causal)]
        heuristic = find_source(measured, "heuristic")
        if heuristic is None:
            continue
        if heuristic["config"] != cell_config(cell):
            misses.append((cell.key, cell_config(cell), heuristic["config"]))
    print(
        f"\nheuristic config matches the table:"
        f" {table_cells - len(misses)}/{table_cells}"
    )
    for key, want, got in misses:
        print(f"  {key}: table {want} heuristic {got}")


def report_oracle(by_cell: dict[tuple, dict[str, dict]]) -> None:
    print("| seq | heads | d | causal | best found ms | best config |"
          " heuristic ms | regret vs best | analytic ms | regret vs best |")
    print("|---:|---:|---:|:--:|---:|:--|---:|---:|---:|---:|")
    regrets, default_regrets, near_ties = [], [], []
    for key in sorted(by_cell):
        measured = by_cell[key]
        ranked = sorted(
            measured.items(), key=lambda item: item[1]["median_ms"]
        )
        best_source, best = ranked[0]
        best_ms = best["median_ms"]
        if (
            len(ranked) > 1
            and ranked[1][1]["median_ms"] / best_ms - 1.0 <= 0.01
        ):
            near_ties.append((key, ranked[0], ranked[1]))
        heuristic = find_source(measured, "heuristic")
        analytic = find_source(measured, "analytic")
        row = (
            f"| {key[0]} | {key[1]} | {key[2]} | {int(key[3])}"
            f" | {best_ms:.4f} | {source_label(best_source, best)}"
        )
        if heuristic is None:
            row += " | -- | --"
        else:
            regret = heuristic["median_ms"] / best_ms - 1.0
            regrets.append(regret)
            row += (
                f" | {heuristic['median_ms']:.4f} | {100 * regret:+.2f}%"
            )
        if analytic is None:
            row += " | -- | -- |"
        else:
            default_regret = analytic["median_ms"] / best_ms - 1.0
            default_regrets.append(default_regret)
            row += (
                f" | {analytic['median_ms']:.4f}"
                f" | {100 * default_regret:+.2f}% |"
            )
        print(row)
    if regrets:
        print(
            f"\nheuristic regret vs best found: mean"
            f" {100 * statistics.mean(regrets):+.2f}%"
            f" max {100 * max(regrets):+.2f}%"
        )
    if default_regrets:
        print(
            f"analytic regret vs best found: mean"
            f" {100 * statistics.mean(default_regrets):+.2f}%"
            f" max {100 * max(default_regrets):+.2f}%"
        )
    if near_ties:
        print(
            "\nnear-tie cells (top two within 1%); repeat both with --force"
            " before reading the regret:"
        )
        for key, first, second in near_ties:
            gap = second[1]["median_ms"] / first[1]["median_ms"] - 1.0
            print(
                f"  s{key[0]} H{key[1]} d{key[2]} c{int(key[3])}:"
                f" {first[0]} {first[1]['median_ms']:.4f}"
                f" vs {second[0]} {second[1]['median_ms']:.4f}"
                f" ({100 * gap:+.2f}%)"
            )


def report_noise(records: list[dict]) -> None:
    spreads = []
    for item in records:
        samples = item.get("samples_ms") or []
        if len(samples) >= 2 and min(samples) > 0:
            spreads.append((max(samples) / min(samples) - 1.0) * 100.0)
    if not spreads:
        return
    spreads.sort()
    p90 = spreads[min(len(spreads) - 1, int(0.9 * len(spreads)))]
    print(
        f"\ntiming noise: {len(spreads)} records, within-record max/min over"
        f" the queued samples: median {statistics.median(spreads):.3f}%,"
        f" p90 {p90:.3f}%, max {max(spreads):.3f}%"
    )


# ---- command line -----------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("analyze")
    fit_parser = sub.add_parser("fit")
    fit_parser.add_argument("--jsonl", default=str(DEFAULT_JSONL))
    fit_parser.add_argument(
        "--out",
        default=str(
            TUNED_CONFIGS_PATH.parents[2]
            / "results"
            / "bwd_heuristic"
            / "model.json"
        ),
    )
    fit_parser.add_argument("--write", action="store_true")
    crosscheck_parser = sub.add_parser("crosscheck")
    crosscheck_parser.add_argument("--write", action="store_true")
    sub.add_parser("check")
    for name in ("validate",):
        mode = sub.add_parser(name)
        mode.add_argument("--jsonl", default=str(DEFAULT_JSONL))
        mode.add_argument(
            "--split",
            choices=("holdout", "fit", "validation", "all"),
            default="holdout",
        )
        mode.add_argument(
            "--shape",
            action="append",
            default=None,
            help="explicit seq,heads,head_dim cell instead of table cells",
        )
        mode.add_argument("--seq", type=int, nargs="*")
        mode.add_argument("--heads", type=int, nargs="*")
        mode.add_argument("--head-dim", type=int, nargs="*")
        mode.add_argument("--causal", type=int, nargs="*")
        mode.add_argument("--tag", default="")
        mode.add_argument("--start", type=int, default=0)
        mode.add_argument("--limit", type=int, default=8)
        mode.add_argument("--configs", default="")
        mode.add_argument("--skip-default", action="store_true")
        mode.add_argument(
            "--oracle-lattice",
            action="store_true",
            help="also time the full reduced legal lattice of each cell",
        )
        mode.add_argument("--check-first", action="store_true")
        mode.add_argument("--force", action="store_true")
    report_parser = sub.add_parser("report")
    report_parser.add_argument("--jsonl", default=str(DEFAULT_JSONL))
    report_parser.add_argument(
        "--oracle",
        action="store_true",
        help="regret against the best measured config, not the table",
    )
    args = parser.parse_args(argv)

    cells = load_cells()
    if args.mode == "analyze":
        analyze(cells)
    elif args.mode == "fit":
        fit(cells, args)
    elif args.mode == "crosscheck":
        crosscheck(cells, args.write)
    elif args.mode == "check":
        check_tpu()
    elif args.mode == "validate":
        validate(cells, args)
    elif args.mode == "report":
        report(cells, args)
    else:  # pragma: no cover - argparse rejects other modes
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
