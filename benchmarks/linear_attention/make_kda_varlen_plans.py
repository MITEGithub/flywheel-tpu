"""Generate ragged-batch KDA measurement plans (fit and held-out).

The five length patterns are copied verbatim from the GDN varlen planner, so
the two operators see the same batches. Configs come from the KDA module's own
``candidates(...)`` with ``bases_at_mean(batch mean)``: the deployed heuristic
cannot see the per-sequence split, so its lattice caps the tile by the prior's
upper quantile, not by the realized longest sequence. Every measured tile is
therefore one the runtime could choose.

A fit cell measures a deterministic, evenly spaced subset of its legal lattice
(the full lattice is 4-15 points at these shapes, and 36 cells at all of it
would be several hundred plans). A held-out cell measures the whole lattice so
its frozen pick can always be scored.

Usage:
    uv run --with numpy --with scipy python \
        benchmarks/linear_attention/make_kda_varlen_plans.py \
        --fit-plan /tmp/kda_varlen_fit_plan.json \
        --fit-cells /tmp/kda_varlen_fit_cells.jsonl \
        --heldout-plan /tmp/kda_varlen_heldout_plan.json \
        --heldout-cells /tmp/kda_varlen_heldout_cells.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from flywheel_tpu.length_prior import WORKLOAD_PRIOR, bases_at_mean
from flywheel_tpu.linear_attention import kda_block_heuristic as kda
from flywheel_tpu.linear_attention import kda_varlen_offline as offline

D_K = D_V = 128
FIT_CONFIGS_PER_CELL = 4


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


def _coverage_order(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Lattice points ordered to cover chunks and tile extremes first.

    Per chunk, the widest tile, then the narrowest, then a middle one. A
    rotated window of four of these gives every cell a different, but always
    chunk-spanning and tile-spanning, measurement subset.
    """
    by_chunk: dict[int, list[int]] = {}
    for tile, chunk in points:
        by_chunk.setdefault(chunk, []).append(tile)
    order: list[tuple[int, int]] = []
    for chunk in sorted(by_chunk):
        order.append((max(by_chunk[chunk]), chunk))
    for chunk in sorted(by_chunk):
        order.append((min(by_chunk[chunk]), chunk))
    for chunk in sorted(by_chunk):
        tiles = sorted(by_chunk[chunk])
        if len(tiles) > 2:
            order.append((tiles[len(tiles) // 2], chunk))
    deduped: list[tuple[int, int]] = []
    for point in order:
        if point not in deduped:
            deduped.append(point)
    return deduped


def _select(
    points: list[tuple[int, int]], limit: int, rotation: int
) -> list[tuple[int, int]]:
    """A rotated window of `limit` points from the coverage order."""
    order = _coverage_order(points)
    if len(order) <= limit:
        return sorted(order)
    start = rotation % len(order)
    picked = [order[(start + offset) % len(order)] for offset in range(limit)]
    return sorted(set(picked))


def make_cell(
    *,
    pair: tuple[int, int],
    kernel_size: int,
    nseqs: int,
    mean: float,
    pattern: str,
    measure_all: bool,
    rotation: int = 0,
) -> dict:
    lengths = PATTERNS[pattern](nseqs, mean)
    # The deployment path caps the tile by the prior's q99 scaled to the batch
    # mean; passing the unscaled prior here would offer tiles the runtime would
    # never choose.
    configs = offline.candidates_for_bases(
        num_tokens=sum(lengths),
        nseqs=nseqs,
        n_kq=pair[0],
        n_v=pair[1],
        d_k=D_K,
        d_v=D_V,
        kernel_size=kernel_size,
        bases=bases_at_mean(sum(lengths) / nseqs),
    )
    # Whole-number tiles: candidates may carry a float when the length cap
    # (not the tile lattice) is the binding term.
    points = sorted({(int(tile), int(chunk)) for tile, chunk in configs})
    if not points:
        raise SystemExit(
            f"no legal configs for {pair} k{kernel_size} n{nseqs} "
            f"m{mean} {pattern}: lengths={lengths}"
        )
    if not measure_all:
        points = _select(points, FIT_CONFIGS_PER_CELL, rotation)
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
        "configs": [{"tile": tile, "chunk": chunk} for tile, chunk in points],
    }


def _is_legal(pair: tuple[int, int], kernel_size: int, nseqs: int, mean: float) -> bool:
    """Whether the KDA model's own domain accepts this cell's mean shape."""
    return kda.fits_domain(
        num_tokens=int(round(nseqs * mean)),
        nseqs=nseqs,
        n_kq=pair[0],
        n_v=pair[1],
        d_k=D_K,
        d_v=D_V,
        kernel_size=kernel_size,
        device_name=kda.TPU_V6_BF16.device,
        dtype=kda.TPU_V6_BF16.dtype,
    )


def fit_cells() -> list[dict]:
    specs = []
    # Main grid: two head pairs, two batch sizes, two means, three patterns.
    for pair in ((16, 16), (16, 32)):
        for nseqs in (8, 32):
            for mean in (512, 2048):
                for pattern in ("spiky", "longtail", "bimodal"):
                    specs.append(
                        (pair, 4, nseqs, mean, pattern)
                    )
    # Uniform batches on the same lattice.
    for pair, nseqs, mean in (
        ((16, 16), 8, 512),
        ((16, 16), 32, 2048),
        ((16, 16), 16, 1024),
        ((16, 32), 8, 512),
        ((16, 32), 32, 2048),
        ((16, 32), 16, 1024),
    ):
        specs.append((pair, 4, nseqs, mean, "uniform"))
    # Prior draws.
    for mean in (1024, 4096):
        specs.append(((16, 16), 4, 16, mean, "prior_mix"))
    # Kernel and head-pair variety.
    for pair, kernel_size, pattern in (
        ((16, 16), 2, "spiky"),
        ((16, 16), 8, "longtail"),
        ((8, 16), 4, "spiky"),
        ((32, 32), 4, "longtail"),
    ):
        specs.append((pair, kernel_size, 16, 2048, pattern))
    return [
        make_cell(
            pair=pair,
            kernel_size=kernel_size,
            nseqs=nseqs,
            mean=mean,
            pattern=pattern,
            measure_all=False,
            rotation=index,
        )
        for index, (pair, kernel_size, nseqs, mean, pattern) in enumerate(specs)
    ]


def heldout_cells() -> list[dict]:
    cells = []
    for pair in ((8, 16), (32, 32)):
        for mean in (1024, 4096):
            for pattern in ("spiky", "longtail", "prior_mix"):
                cells.append(
                    make_cell(
                        pair=pair, kernel_size=4, nseqs=16, mean=mean,
                        pattern=pattern, measure_all=True,
                    )
                )
    # Two more distinct signatures.
    cells.append(
        make_cell(
            pair=(16, 32), kernel_size=4, nseqs=8, mean=8192,
            pattern="spiky", measure_all=True,
        )
    )
    cells.append(
        make_cell(
            pair=(16, 32), kernel_size=4, nseqs=32, mean=2048,
            pattern="prior_mix", measure_all=True,
        )
    )
    return cells


def heldout2_cells() -> list[dict]:
    """A second one-shot held-out, disjoint from fit and from heldout_cells().

    The first ragged held-out was measured on 2026-11-28 and failed, because
    the cost model had no `pad` term and picked the largest tile everywhere.
    Those cells are burned: they must not be re-used as validation of a model
    shaped with hindsight about them, so this set is a fresh draw (and adds the
    (32,64) head pair, which no fit cell covers).
    """
    specs = [
        ((32, 64), 4, 8, 1024, "spiky"),
        ((32, 64), 4, 32, 2048, "longtail"),
        ((32, 64), 4, 16, 4096, "bimodal"),
        ((16, 16), 2, 8, 1024, "uniform"),
        ((16, 16), 8, 32, 4096, "spiky"),
        ((16, 32), 4, 4, 512, "uniform"),
        ((8, 16), 8, 16, 1024, "bimodal"),
        ((32, 32), 2, 64, 2048, "prior_mix"),
        ((16, 16), 4, 64, 512, "longtail"),
        ((16, 32), 8, 8, 8192, "longtail"),
    ]
    return [
        make_cell(
            pair=pair, kernel_size=kernel_size, nseqs=nseqs, mean=mean,
            pattern=pattern, measure_all=True,
        )
        for pair, kernel_size, nseqs, mean, pattern in specs
    ]


def _check_domain(cells: list[dict]) -> None:
    for cell in cells:
        shape = cell["shape"]
        ok = _is_legal(
            (shape["n_kq"], shape["n_v"]),
            shape["kernel_size"],
            shape["nseqs"],
            sum(shape["lengths"]) / shape["nseqs"],
        )
        if not ok:
            raise SystemExit(f"cell outside the KDA domain: {cell['cell']}")


def _signature(cell: dict) -> tuple:
    shape = cell["shape"]
    return (
        shape["n_kq"], shape["n_v"], shape["kernel_size"],
        shape["nseqs"], sum(shape["lengths"]) // shape["nseqs"],
        cell["cell"].rsplit("-", 1)[-1],
    )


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
    parser.add_argument("--heldout2-plan", type=Path)
    parser.add_argument("--heldout2-cells", type=Path)
    args = parser.parse_args()

    fit = fit_cells()
    heldout = heldout_cells()
    _check_domain(fit + heldout)
    fit_signatures = {_signature(cell) for cell in fit}
    overlap = fit_signatures & {_signature(cell) for cell in heldout}
    if overlap:
        raise SystemExit(f"held-out signatures overlap fit: {sorted(overlap)}")
    if args.heldout2_plan and args.heldout2_cells:
        heldout2 = heldout2_cells()
        _check_domain(heldout2)
        seen = fit_signatures | {_signature(cell) for cell in heldout}
        clash = seen & {_signature(cell) for cell in heldout2}
        if clash:
            raise SystemExit(f"held-out2 signatures overlap known cells: {sorted(clash)}")
        n_cells, n_plans = write_outputs(
            heldout2, args.heldout2_plan, args.heldout2_cells
        )
        print(f"heldout2: {n_cells} cells / {n_plans} plans")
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
