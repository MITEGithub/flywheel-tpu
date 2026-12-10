"""Generate the GDN varlen *expansion* fit set and a fresh held-out set.

The original 44-cell fit set covers only the (8,8) and (16,16) head pairs, and
the first held-out round (12 cells) consumed (8,32) / (32,32) at nseqs 16. This
generator fills the gaps:

  * head pairs (8,16), (8,32), (16,32), (32,64) (all in HEAD_PAIRS);
  * nseqs extremes 4 and 64 (plus 8 / 16);
  * means 512, 1024, 2048, 4096;
  * two new length patterns, `giant_ones` (one giant sequence plus length-1..7
    tail) and `zipf` (nested / power-law split), on top of the original five.

Every config comes from `gdn_block_heuristic.candidates(..., bases=WORKLOAD_PRIOR)`
with *no* realised lengths, exactly the deployment lattice, so no measured tile
can be missing from the plan later.

A second output is a fresh held-out set whose static signature
(nseqs, n_kq, n_v, d_k, d_v, kernel_size, sum(lengths), round(mean)) is
disjoint from the original 44 fit cells, the 12 consumed held-out cells and the
new expansion fit cells.

Usage (CPU only, from the worktree):

    uv run python benchmarks/linear_attention/make_gdn_varlen_expand_plans.py \
        --expand-plan /tmp/gdn_varlen_expand_plan.json \
        --expand-cells /tmp/gdn_varlen_expand_cells.jsonl \
        --heldout-plan /tmp/gdn_varlen_heldout2_plan.json \
        --heldout-cells /tmp/gdn_varlen_heldout2_cells.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Reuse the exact pattern functions from the original generator.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_gdn_varlen_plans import PATTERNS as _BASE_PATTERNS  # noqa: E402

from flywheel_tpu.linear_attention import gdn_block_heuristic as gdn
from flywheel_tpu.linear_attention import gdn_varlen_offline as offline  # noqa: E402
from flywheel_tpu.length_prior import WORKLOAD_PRIOR  # noqa: E402


D_K = D_V = 128

# Original 44 fit cells and 12 consumed held-out cells live here; the overlap
# check reads them if present.
FIT_CELLS = Path("/tmp/gdn_varlen_fit_cells.jsonl")
HELDOUT_CELLS = Path("/tmp/gdn_varlen_heldout_cells.jsonl")


def _normalize_to(lengths: list[int], total: int) -> list[int]:
    """Clamp to >= 1 and absorb the rounding difference in the largest entry."""
    lengths = [max(1, int(value)) for value in lengths]
    diff = total - sum(lengths)
    if diff >= 0:
        index = max(range(len(lengths)), key=lambda i: lengths[i])
        lengths[index] += diff
    else:
        need = -diff
        for index in sorted(
            range(len(lengths)), key=lambda i: lengths[i], reverse=True
        ):
            take = min(need, lengths[index] - 1)
            lengths[index] -= take
            need -= take
            if need == 0:
                break
    return lengths


def giant_ones(nseqs: int, mean: float) -> list[int]:
    """One giant sequence plus nseqs-1 sequences of length 1..7."""
    total = int(round(nseqs * mean))
    smalls = [(index % 7) + 1 for index in range(nseqs - 1)]
    lengths = smalls + [total - sum(smalls)]
    return _normalize_to(lengths, total)


def zipf(nseqs: int, mean: float) -> list[int]:
    """A nested / power-law split with exponent 1, scaled to the batch mean."""
    total = int(round(nseqs * mean))
    weights = [1.0 / (index + 1) for index in range(nseqs)]
    scale = total / sum(weights)
    raw = [max(1, int(round(weight * scale))) for weight in weights]
    return _normalize_to(raw, total)


PATTERNS = dict(_BASE_PATTERNS)
PATTERNS["giant_ones"] = giant_ones
PATTERNS["zipf"] = zipf


def make_cell(
    *,
    pair: tuple[int, int],
    kernel_size: int,
    nseqs: int,
    mean: float,
    pattern: str,
) -> dict:
    lengths = PATTERNS[pattern](nseqs, mean)
    if max(lengths) > 131072:
        raise SystemExit(
            f"sequence length {max(lengths)} exceeds the 131072-row block table"
        )
    # Deployment lattice: no realised lengths, only the shared prior.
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
    return {
        "cell": cell,
        "shape": {
            "nseqs": nseqs,
            "lengths": lengths,
            "n_kq": pair[0],
            "n_v": pair[1],
            "d_k": D_K,
            "d_v": D_V,
            "kernel_size": kernel_size,
        },
        "configs": [{"tile": tile, "chunk": chunk} for tile, chunk in configs],
    }


# ---------------------------------------------------------------------------
# Cell specifications: (pair, kernel, nseqs, mean, pattern)
# ---------------------------------------------------------------------------

EXPAND_SPECS = [
    # (8, 16): dim 4096, chunk 64, full 128..1024 lattice at kernel <= 4.
    ((8, 16), 4, 4, 512, "uniform"),
    ((8, 16), 4, 4, 1024, "spiky"),
    ((8, 16), 4, 4, 2048, "giant_ones"),
    ((8, 16), 4, 4, 4096, "zipf"),
    ((8, 16), 4, 8, 512, "longtail"),
    ((8, 16), 4, 8, 1024, "bimodal"),
    ((8, 16), 4, 8, 2048, "prior_mix"),
    ((8, 16), 4, 8, 4096, "giant_ones"),
    ((8, 16), 4, 16, 512, "spiky"),
    ((8, 16), 4, 16, 1024, "uniform"),
    ((8, 16), 4, 16, 2048, "zipf"),
    ((8, 16), 4, 16, 4096, "spiky"),
    ((8, 16), 4, 64, 512, "spiky"),
    ((8, 16), 4, 64, 1024, "uniform"),
    ((8, 16), 4, 64, 2048, "giant_ones"),
    ((8, 16), 2, 4, 2048, "longtail"),
    ((8, 16), 8, 16, 2048, "spiky"),
    ((8, 16), 8, 16, 1024, "prior_mix"),
    # (8, 32): dim 6144, chunk 64, tile <= 512 (512 needs >= 8192 tokens).
    ((8, 32), 4, 4, 1024, "uniform"),
    ((8, 32), 4, 4, 2048, "longtail"),
    ((8, 32), 4, 8, 1024, "spiky"),
    ((8, 32), 4, 8, 4096, "giant_ones"),
    ((8, 32), 4, 16, 2048, "zipf"),
    ((8, 32), 8, 16, 2048, "prior_mix"),
    ((8, 32), 4, 64, 512, "uniform"),
    ((8, 32), 4, 64, 1024, "giant_ones"),
    ((8, 32), 2, 16, 2048, "bimodal"),
    ((8, 32), 8, 8, 2048, "spiky"),
    # (16, 32): dim 8192 (WIDE_DIM), chunk 64, tile <= 512; kernel 8 caps 256.
    ((16, 32), 4, 4, 1024, "longtail"),
    ((16, 32), 4, 4, 2048, "uniform"),
    ((16, 32), 4, 8, 1024, "zipf"),
    ((16, 32), 4, 8, 4096, "spiky"),
    ((16, 32), 4, 16, 1024, "uniform"),
    ((16, 32), 4, 16, 2048, "giant_ones"),
    ((16, 32), 4, 16, 4096, "prior_mix"),
    ((16, 32), 4, 64, 512, "longtail"),
    ((16, 32), 4, 64, 1024, "zipf"),
    ((16, 32), 8, 8, 4096, "spiky"),
    ((16, 32), 2, 16, 2048, "bimodal"),
    # (32, 64): dim 16384, n_v 64 -> VMEM caps every tile at 128 (one config).
    ((32, 64), 4, 4, 1024, "uniform"),
    ((32, 64), 4, 4, 2048, "giant_ones"),
    ((32, 64), 4, 8, 1024, "longtail"),
    ((32, 64), 4, 16, 1024, "spiky"),
    ((32, 64), 4, 64, 512, "uniform"),
    ((32, 64), 4, 4, 4096, "zipf"),
    ((32, 64), 8, 8, 2048, "prior_mix"),
    ((32, 64), 2, 16, 2048, "bimodal"),
]

# Fresh held-out: every (pair, kernel, nseqs, mean) tuple is absent from the 44
# fit cells, the 12 consumed held-out cells and the expansion fit cells above.
HELDOUT_SPECS = [
    ((16, 32), 2, 4, 1024, "uniform"),
    ((16, 32), 8, 4, 2048, "spiky"),
    ((16, 32), 2, 64, 1024, "longtail"),
    ((16, 32), 8, 64, 1024, "prior_mix"),
    ((16, 32), 2, 8, 2048, "zipf"),
    ((16, 32), 8, 8, 2048, "giant_ones"),
    ((16, 32), 8, 16, 1024, "bimodal"),
    ((32, 64), 4, 64, 1024, "uniform"),
    ((32, 64), 2, 8, 1024, "spiky"),
    ((32, 64), 2, 4, 2048, "prior_mix"),
    ((32, 64), 4, 16, 2048, "longtail"),
    ((32, 64), 8, 4, 1024, "zipf"),
    ((32, 64), 8, 64, 512, "giant_ones"),
    ((8, 16), 2, 8, 2048, "uniform"),
    ((8, 16), 8, 64, 1024, "zipf"),
    ((8, 32), 2, 4, 4096, "prior_mix"),
]


def build_cells(specs) -> list[dict]:
    cells = [
        make_cell(
            pair=pair,
            kernel_size=kernel,
            nseqs=nseqs,
            mean=mean,
            pattern=pattern,
        )
        for pair, kernel, nseqs, mean, pattern in specs
    ]
    names = [cell["cell"] for cell in cells]
    if len(names) != len(set(names)):
        raise SystemExit("duplicate cell names within a set")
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


def signature(shape: dict) -> tuple:
    lengths = shape["lengths"]
    return (
        shape["nseqs"],
        shape["n_kq"],
        shape["n_v"],
        shape["d_k"],
        shape["d_v"],
        shape["kernel_size"],
        sum(lengths),
        round(sum(lengths) / len(lengths)),
    )


def load_signatures(path: Path) -> dict[tuple, str]:
    if not path.exists():
        return {}
    out: dict[tuple, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        cell = json.loads(line)
        out.setdefault(signature(cell["shape"]), cell["cell"])
    return out


def check_overlap(
    expand: list[dict],
    heldout: list[dict],
    reference_paths: list[tuple[str, Path]],
) -> bool:
    print("\n== shape-signature overlap check ==")
    ok = True
    references: dict[str, dict[tuple, str]] = {
        name: load_signatures(path) for name, path in reference_paths
    }
    for name, sigs in references.items():
        print(f"reference {name}: {len(sigs)} distinct signatures")

    fit_pool: dict[tuple, str] = {}
    for name, sigs in references.items():
        for sig, cell in sigs.items():
            fit_pool.setdefault(sig, f"{name}:{cell}")
    for cell in expand:
        fit_pool.setdefault(signature(cell["shape"]), f"expand:{cell['cell']}")

    # Held-out vs every reference and the expansion fit set.
    held_sigs = [signature(cell["shape"]) for cell in heldout]
    if len(held_sigs) != len(set(held_sigs)):
        ok = False
        print("[FAIL] held-out contains duplicate signatures")
    for cell in heldout:
        sig = signature(cell["shape"])
        owner = fit_pool.get(sig)
        if owner is not None:
            ok = False
            print(f"[COLLISION] {cell['cell']} == {owner}  sig={sig}")
    print(
        f"held-out: {len(heldout)} cells, "
        f"{len(set(held_sigs))} unique signatures, "
        f"{'all disjoint' if ok else 'COLLISIONS FOUND'}"
    )

    # Report any expansion signature that repeats a consumed held-out shape,
    # separately (fit may legitimately reuse measured shapes, but here we kept
    # them distinct too).
    consumed = references.get("consumed_heldout", {})
    expand_overlaps = [
        (cell["cell"], consumed[sig])
        for cell in expand
        if (sig := signature(cell["shape"])) in consumed
    ]
    print(
        f"expand cells overlapping a consumed held-out shape: "
        f"{len(expand_overlaps)}"
    )
    for left, right in expand_overlaps:
        print(f"  [note] {left} == {right}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expand-plan", type=Path, required=True)
    parser.add_argument("--expand-cells", type=Path, required=True)
    parser.add_argument("--heldout-plan", type=Path, required=True)
    parser.add_argument("--heldout-cells", type=Path, required=True)
    args = parser.parse_args()

    expand = build_cells(EXPAND_SPECS)
    heldout = build_cells(HELDOUT_SPECS)

    n_exp_cells, n_exp_plans = write_outputs(
        expand, args.expand_plan, args.expand_cells
    )
    n_ho_cells, n_ho_plans = write_outputs(
        heldout, args.heldout_plan, args.heldout_cells
    )

    print(f"expand fit: {n_exp_cells} cells / {n_exp_plans} plans")
    print(f"expand held-out: {n_ho_cells} cells / {n_ho_plans} plans")

    lattice: dict[int, int] = {}
    for cell in expand:
        lattice[len(cell["configs"])] = lattice.get(len(cell["configs"]), 0) + 1
    print(
        "expand lattice-size distribution (configs per cell): "
        + ", ".join(f"{k}:{v}" for k, v in sorted(lattice.items()))
    )

    for cell in expand + heldout:
        lengths = cell["shape"]["lengths"]
        print(
            f"  {cell['cell']}: tokens={sum(lengths)} "
            f"len=[{min(lengths)},{max(lengths)}] "
            f"configs={[(c['tile'], c['chunk']) for c in cell['configs']]}"
        )

    ok = check_overlap(
        expand,
        heldout,
        [
            ("original_fit", FIT_CELLS),
            ("consumed_heldout", HELDOUT_CELLS),
        ],
    )
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
