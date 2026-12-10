"""Generate ragged-batch dense-forward measurement plans (fit and held-out).

Each cell is one (head family, nseqs, batch mean, length pattern) point. The
configs are the ragged heuristic's reduced lattice, computed from the same
static facts production has: `num_tokens`, `nseqs`, `max_seqlen` (the longest
sequence) and the padded packed total. The span cap therefore uses
`next_pow2(max_seqlen)`, exactly as the runtime does.

Usage:
    PYTHONPATH=. .venv/bin/python \
        benchmarks/softmax_attention/make_fwd_varlen_plans.py \
        --fit-plan results/fwd_varlen/fit_plan.json \
        --fit-cells results/fwd_varlen/fit_cells.jsonl \
        --heldout-plan results/fwd_varlen/heldout_plan.json \
        --heldout-cells results/fwd_varlen/heldout_cells.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from flywheel_tpu.core.tiling import round_up
from flywheel_tpu.softmax_attention import fwd_block_heuristic as fwd

DEFAULT_DIM = 128

# (name, num_heads, num_kv_heads, head_dim). All are MHA except the last GQA
# family; MHA is what the varlen head fold needs.
FAMILIES = (
    ("h16d64", 16, 16, 64),
    ("h16d128", 16, 16, 128),
    ("h32d128", 32, 32, 128),
    ("h8d256", 8, 8, 256),
    ("h32kv8d128", 32, 8, 128),
)


def _fix_sum(lengths: list[int], total: int) -> list[int]:
    """Scale a positive length vector so it sums to total, min 1 each."""
    lengths = [max(1, int(value)) for value in lengths]
    diff = total - sum(lengths)
    lengths[-1] += diff
    if lengths[-1] < 1:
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
    low = 7  # not a multiple of the sublane tile, so starts stay misaligned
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
    from flywheel_tpu.length_prior import bases_at_mean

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
            lengths.append(int(round(base.quantile(level, capacity=total))))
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
    family: tuple[str, int, int, int],
    nseqs: int,
    mean: float,
    pattern: str,
) -> dict:
    name, heads, kv_heads, head_dim = family
    lengths = PATTERNS[pattern](nseqs, mean)
    num_tokens = sum(lengths)
    padded_total = round_up(num_tokens, 128)
    max_seqlen = max(lengths)
    if not fwd.varlen_fits_domain(
        num_tokens=num_tokens,
        nseqs=nseqs,
        num_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        head_dim_v=head_dim,
        causal=True,
        max_seqlen=max_seqlen,
        padded_total=padded_total,
    ):
        raise SystemExit(
            f"{name} n{nseqs} m{mean} {pattern} is outside the domain: "
            f"lengths={lengths}"
        )
    configs = fwd.varlen_candidates(
        num_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        head_dim_v=head_dim,
        causal=True,
        max_seqlen=max_seqlen,
        padded_total=padded_total,
    )
    if not configs:
        raise SystemExit(
            f"no legal configs for {name} n{nseqs} m{mean} {pattern}: "
            f"lengths={lengths}"
        )
    cell = f"{name}-n{nseqs}-m{int(mean)}-{pattern}"
    shape = {
        "nseqs": nseqs,
        "lengths": lengths,
        "num_heads": heads,
        "num_kv_heads": kv_heads,
        "head_dim": head_dim,
        "causal": True,
    }
    return {
        "cell": cell,
        "shape": shape,
        "configs": [
            {
                "block_q": config.block_q,
                "block_kv": config.block_kv,
                "block_q_compute": config.block_q_compute,
                "block_kv_compute": config.block_kv_compute,
                "num_stages": config.num_stages,
                "head_fold": config.head_fold,
            }
            for config in configs
        ],
    }


def fit_cells() -> list[dict]:
    specs = [
        ("h16d128", 16, 512, "spiky"),
        ("h16d128", 16, 2048, "longtail"),
        ("h16d128", 16, 2048, "bimodal"),
        ("h16d128", 4, 8192, "uniform"),
        ("h32d128", 16, 512, "prior_mix"),
        ("h32d128", 16, 2048, "uniform"),
        ("h32d128", 64, 2048, "spiky"),
        ("h32d128", 4, 8192, "longtail"),
        ("h16d64", 16, 2048, "bimodal"),
        ("h16d64", 64, 512, "longtail"),
        ("h16d64", 4, 8192, "spiky"),
        ("h8d256", 16, 2048, "spiky"),
        ("h8d256", 16, 2048, "prior_mix"),
        ("h8d256", 64, 512, "bimodal"),
        ("h8d256", 4, 8192, "uniform"),
        ("h32kv8d128", 16, 2048, "longtail"),
        ("h32kv8d128", 64, 1024, "prior_mix"),
        ("h32kv8d128", 4, 8192, "bimodal"),
    ]
    families = {name: (name, heads, kv, dim) for name, heads, kv, dim in FAMILIES}
    return [
        make_cell(
            family=families[name], nseqs=nseqs, mean=mean, pattern=pattern
        )
        for name, nseqs, mean, pattern in specs
    ]


def heldout_cells() -> list[dict]:
    specs = [
        ("h16d128", 32, 1024, "longtail"),
        ("h16d128", 16, 4096, "spiky"),
        ("h32d128", 16, 4096, "bimodal"),
        ("h32d128", 64, 1024, "prior_mix"),
        ("h16d64", 16, 1024, "uniform"),
        ("h16d64", 64, 2048, "spiky"),
        ("h8d256", 16, 1024, "longtail"),
        ("h32kv8d128", 16, 4096, "spiky"),
        ("h32kv8d128", 64, 512, "prior_mix"),
    ]
    families = {name: (name, heads, kv, dim) for name, heads, kv, dim in FAMILIES}
    return [
        make_cell(
            family=families[name], nseqs=nseqs, mean=mean, pattern=pattern
        )
        for name, nseqs, mean, pattern in specs
    ]


def smoke_plans(cells: list[dict]) -> list[dict]:
    """One small cell per family, with a folded config when the family has one.

    Used for a `--compile-only` smoke run before the full sweep, so a build
    error or a VMEM OOM shows up in minutes rather than hours.
    """
    per_family: dict[str, dict] = {}
    for cell in cells:
        family = cell["cell"].split("-n", 1)[0]
        per_family.setdefault(family, cell)
    plans = []
    for family, cell in per_family.items():
        # The largest span and every folded build: the two ways a varlen kernel
        # can run out of VMEM. A compile failure here is cheap; the same point
        # failing hours into the full sweep is not.
        chosen = [cell["configs"][0]]
        for config in cell["configs"]:
            if config["head_fold"] > 1 and config not in chosen:
                chosen.append(config)
        for config in chosen:
            tag = (
                f"b{config['block_q']}qc{config['block_q_compute']}"
                f"kvc{config['block_kv_compute']}f{config['head_fold']}"
            )
            plans.append(
                {
                    "cell": f"{cell['cell']}-{tag}",
                    "shape": cell["shape"],
                    "config": config,
                }
            )
    return plans


def write_outputs(cells: list[dict], plan_path: Path, cells_path: Path):
    plans = []
    for cell in cells:
        for config in cell["configs"]:
            tag = (
                f"b{config['block_q']}qc{config['block_q_compute']}"
                f"kvc{config['block_kv_compute']}f{config['head_fold']}"
            )
            plans.append(
                {
                    "cell": f"{cell['cell']}-{tag}",
                    "shape": cell["shape"],
                    "config": config,
                }
            )
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps({"plans": plans}, indent=1))
    cells_path.write_text("".join(json.dumps(cell) + "\n" for cell in cells))
    return len(cells), len(plans)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-plan", type=Path, required=True)
    parser.add_argument("--fit-cells", type=Path, required=True)
    parser.add_argument("--heldout-plan", type=Path, required=True)
    parser.add_argument("--heldout-cells", type=Path, required=True)
    parser.add_argument(
        "--smoke-plan",
        type=Path,
        help="also write one small cell per family for --compile-only",
    )
    args = parser.parse_args()

    fit = fit_cells()
    heldout = heldout_cells()
    n_fit_cells, n_fit_plans = write_outputs(
        fit, args.fit_plan, args.fit_cells
    )
    n_ho_cells, n_ho_plans = write_outputs(
        heldout, args.heldout_plan, args.heldout_cells
    )
    if args.smoke_plan is not None:
        smoke = smoke_plans(fit)
        args.smoke_plan.parent.mkdir(parents=True, exist_ok=True)
        args.smoke_plan.write_text(json.dumps({"plans": smoke}, indent=1))
        print(f"smoke: {len(smoke)} plans")
    print(f"fit: {n_fit_cells} cells / {n_fit_plans} plans")
    print(f"heldout: {n_ho_cells} cells / {n_ho_plans} plans")
    for cell in fit + heldout:
        lengths = cell["shape"]["lengths"]
        print(
            f"  {cell['cell']}: tokens={sum(lengths)} "
            f"len=[{min(lengths)},{max(lengths)}] "
            f"configs={len(cell['configs'])}"
        )


if __name__ == "__main__":
    main()
