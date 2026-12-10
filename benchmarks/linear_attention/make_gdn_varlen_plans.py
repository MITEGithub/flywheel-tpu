"""Generate ragged-batch GDN measurement plans (fit and held-out).

The cells cover a spread of (nseqs, mean length, length pattern, head pair,
kernel size). Configs come from the production candidate lattice, computed
with the batch's actual lengths so the 1024-tile gate uses the longest
sequence rather than the mean.

Usage:
    uv run --with numpy --with scipy python \
        benchmarks/linear_attention/make_gdn_varlen_plans.py \
        --fit-plan /tmp/gdn_varlen_fit_plan.json \
        --fit-cells /tmp/gdn_varlen_fit_cells.jsonl \
        --heldout-plan /tmp/gdn_varlen_heldout_plan.json \
        --heldout-cells /tmp/gdn_varlen_heldout_cells.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from flywheel_tpu.linear_attention import gdn_block_heuristic as gdn
from flywheel_tpu.linear_attention import gdn_varlen_offline as offline
from flywheel_tpu.length_prior import WORKLOAD_PRIOR, bases_at_mean


D_K = D_V = 128


def _fix_sum(lengths: list[int], total: int) -> list[int]:
    """Scale a positive length vector so it sums to total, min 1 each."""
    lengths = [max(1, int(value)) for value in lengths]
    diff = total - sum(lengths)
    lengths[-1] += diff
    if lengths[-1] < 1:
        # Push the deficit into the largest entry instead.
        lengths[-1] = 1
        deficit = total - sum(lengths)
        index = max(range(len(lengths)), key=lambda i: lengths[i])
        lengths[index] += deficit
    return lengths


def uniform(nseqs: int, mean: float) -> list[int]:
    total = int(round(nseqs * mean))
    return _fix_sum([int(round(mean))] * nseqs, total)


def spiky(nseqs: int, mean: float) -> list[int]:
    total = int(round(nseqs * mean))
    low = 7  # not a multiple of SUBLANE_ALIGN, so the starts stay misaligned
    lengths = [low] * nseqs
    lengths[-1] = total - low * (nseqs - 1)
    return _fix_sum(lengths, total)


def longtail(nseqs: int, mean: float) -> list[int]:
    total = int(round(nseqs * mean))
    weights = [2.0 ** (-index) for index in range(nseqs)]
    scale = total / sum(weights)
    lengths = [max(13, int(round(weight * scale))) for weight in weights]
    return _fix_sum(lengths, total)


def bimodal(nseqs: int, mean: float) -> list[int]:
    total = int(round(nseqs * mean))
    half = nseqs // 2
    lengths = [int(round(0.25 * mean))] * half + [
        int(round(1.75 * mean))
    ] * (nseqs - half)
    return _fix_sum(lengths, total)


def prior_mix(nseqs: int, mean: float) -> list[int]:
    """A deterministic draw from the shared prior, scaled to the batch mean."""
    total = int(round(nseqs * mean))
    bases = bases_at_mean(mean)
    lengths: list[int] = []
    remaining = nseqs
    for index, base in enumerate(bases):
        take = (
            remaining
            if index == len(bases) - 1
            else max(1, int(round(nseqs * base.weight)))
        )
        take = min(take, remaining)
        for slot in range(take):
            level = (slot + 0.5) / take
            lengths.append(
                int(round(base.quantile(level, capacity=total)))
            )
        remaining -= take
    while len(lengths) < nseqs:
        lengths.append(int(round(mean)))
    return _fix_sum(lengths[:nseqs], total)


PATTERNS = {
    "uniform": uniform,
    "spiky": spiky,
    "longtail": longtail,
    "bimodal": bimodal,
    "prior_mix": prior_mix,
}


def make_cell(
    *,
    pair: tuple[int, int],
    kernel_size: int,
    nseqs: int,
    mean: float,
    pattern: str,
) -> dict:
    lengths = PATTERNS[pattern](nseqs, mean)
    # The deployed heuristic cannot see the split, so its legal lattice caps
    # the tile by the prior's upper quantile. Measure exactly that lattice;
    # using the realized longest sequence would leak information the runtime
    # does not have and could leave the chosen tile unmeasured.
    configs = offline.candidates_for_bases(
        num_tokens=sum(lengths),
        nseqs=nseqs,
        n_kq=pair[0],
        n_v=pair[1],
        d_k=D_K,
        d_v=D_V,
        kernel_size=kernel_size,
        bases=WORKLOAD_PRIOR,
    )
    if not configs:
        raise SystemExit(
            f"no legal configs for {pair} k{kernel_size} n{nseqs} "
            f"m{mean} {pattern}: lengths={lengths}"
        )
    cell = f"kq{pair[0]}v{pair[1]}-k{kernel_size}-n{nseqs}-m{int(mean)}-{pattern}"
    shape = {
        "nseqs": nseqs,
        "lengths": lengths,
        "n_kq": pair[0],
        "n_v": pair[1],
        "d_k": D_K,
        "d_v": D_V,
        "kernel_size": kernel_size,
    }
    return {
        "cell": cell,
        "shape": shape,
        "configs": [{"tile": tile, "chunk": chunk} for tile, chunk in configs],
    }


def fit_cells() -> list[dict]:
    cells = []
    for pair in ((8, 8), (16, 16)):
        for nseqs in (8, 32):
            for mean in (512, 2048, 4096):
                for pattern in ("spiky", "longtail", "bimodal"):
                    cells.append(
                        make_cell(
                            pair=pair,
                            kernel_size=4,
                            nseqs=nseqs,
                            mean=mean,
                            pattern=pattern,
                        )
                    )
    for pair, nseqs, mean in (
        ((8, 8), 8, 512),
        ((8, 8), 32, 2048),
        ((16, 16), 8, 2048),
        ((16, 16), 32, 512),
    ):
        cells.append(
            make_cell(
                pair=pair,
                kernel_size=4,
                nseqs=nseqs,
                mean=mean,
                pattern="uniform",
            )
        )
    for pair, kernel_size, pattern in (
        ((8, 8), 8, "spiky"),
        ((8, 8), 8, "longtail"),
        ((16, 16), 2, "spiky"),
        ((16, 16), 2, "longtail"),
    ):
        cells.append(
            make_cell(
                pair=pair,
                kernel_size=kernel_size,
                nseqs=16,
                mean=2048,
                pattern=pattern,
            )
        )
    return cells


def heldout_cells() -> list[dict]:
    cells = []
    for pair in ((8, 32), (32, 32)):
        for mean in (1024, 4096):
            for pattern in ("spiky", "longtail", "prior_mix"):
                cells.append(
                    make_cell(
                        pair=pair,
                        kernel_size=4,
                        nseqs=16,
                        mean=mean,
                        pattern=pattern,
                    )
                )
    return cells


def write_outputs(
    cells: list[dict], plan_path: Path, cells_path: Path
) -> tuple[int, int]:
    plans = []
    for cell in cells:
        for config in cell["configs"]:
            plans.append(
                {
                    "cell": f"{cell['cell']}-t{config['tile']}c{config['chunk']}",
                    "shape": cell["shape"],
                    "config": config,
                }
            )
    plan_path.write_text(json.dumps({"plans": plans}, indent=1))
    cells_path.write_text(
        "".join(json.dumps(cell) + "\n" for cell in cells)
    )
    return len(cells), len(plans)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-plan", type=Path, required=True)
    parser.add_argument("--fit-cells", type=Path, required=True)
    parser.add_argument("--heldout-plan", type=Path, required=True)
    parser.add_argument("--heldout-cells", type=Path, required=True)
    args = parser.parse_args()

    fit = fit_cells()
    heldout = heldout_cells()
    n_fit_cells, n_fit_plans = write_outputs(
        fit, args.fit_plan, args.fit_cells
    )
    n_ho_cells, n_ho_plans = write_outputs(
        heldout, args.heldout_plan, args.heldout_cells
    )
    print(f"fit: {n_fit_cells} cells / {n_fit_plans} plans")
    print(f"heldout: {n_ho_cells} cells / {n_ho_plans} plans")
    for cell in fit + heldout:
        lengths = cell["shape"]["lengths"]
        print(
            f"  {cell['cell']}: tokens={sum(lengths)} "
            f"len=[{min(lengths)},{max(lengths)}] "
            f"configs={[(c['tile'], c['chunk']) for c in cell['configs']]}"
        )


if __name__ == "__main__":
    main()
