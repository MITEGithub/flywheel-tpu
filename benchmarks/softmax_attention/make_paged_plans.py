#!/usr/bin/env python3
"""Generate cells and block-size plans for paged-varlen attention.

    PYTHONPATH=. python benchmarks/softmax_attention/make_paged_plans.py \\
        fit --out /tmp/paged_plans

Three disjoint sets are generated (``fit``, ``heldout`` and ``smoke``).  A
cell is one static paged-varlen shape; a plan is one legal ``BlockSizes`` of
that cell, expanded to the (block_q, block_kv, block_q_compute,
block_kv_compute) 4-tuple ``flash_attn_varlen_func`` pins with
``block_sizes=``.

The fit set mixes four q/kv head pairs, one and eight sequences, two target
means and the uniform / spiky / bimodal patterns, so every
(family, nseqs, mean, pattern) combination is distinct.  The held-out set uses
head pairs and batch counts the fit set never shows, one non-causal cell, and
one cell with a prefix (``prefix = mean`` tokens, so kv is about twice q).  The
held-out set is generated but is not measured until the prediction is frozen.
The smoke set is three small cells, each with a spread of three legal configs,
for a quick compile check on the TPU.

Sequence lengths come from ``benchmarks.common.lengths``: ``split_budget``
splits ``mean * nseqs`` tokens across the batch by ``pattern_weights``.  The
existing helpers do not have a bimodal shape, so this module adds one: half
the sequences carry weight 1 and half weight 3, i.e. lengths near mean / 2 and
1.5 * mean.

The static bounds are what the caller would pass: ``max_seqlen_q`` and
``max_seqlen_k`` are the longest realized lengths, and ``capacity`` (the
block-table capacity) is ``next_pow2(max k length)``.

Outputs, in --out:

  plans.json   {"split", "plans": [{cell, shape, config, lengths}, ...]}
  cells.jsonl  one {"cell", "shape", "lengths", "configs"} per line

``paged_block_sweep.py`` reads plans.json; cells.jsonl is the human-readable
record of the realized lattice.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

from benchmarks.common.lengths import pattern_weights, split_budget
from flywheel_tpu.softmax_attention import paged_block_heuristic
from flywheel_tpu.softmax_attention.config import next_pow2

# The fit patterns; "bimodal" is local to this module (see the docstring).
PATTERNS = ("uniform", "spiky", "longtail", "bimodal")

HEAD_DIM = 128
PAGE_SIZE = 128

# (num_q_heads, num_kv_heads, nseqs, mean, pattern); every combination is
# distinct, and each pair appears once with one sequence and twice with eight.
FIT_CELLS = (
    ((8, 8), 1, 2048, "uniform"),
    ((8, 8), 8, 8192, "spiky"),
    ((8, 8), 8, 2048, "bimodal"),
    ((16, 2), 1, 8192, "uniform"),
    ((16, 2), 8, 2048, "spiky"),
    ((16, 2), 8, 8192, "bimodal"),
    ((16, 4), 8, 2048, "uniform"),
    ((16, 4), 8, 8192, "spiky"),
    ((16, 4), 1, 2048, "uniform"),
    ((32, 4), 1, 2048, "uniform"),
    ((32, 4), 8, 8192, "spiky"),
    ((32, 4), 8, 2048, "bimodal"),
)

# (num_q_heads, num_kv_heads, nseqs, mean, pattern, causal, prefix tokens).
# Not measured until the fit prediction is frozen.
HELDOUT_CELLS = (
    ((32, 8), 2, 4096, "longtail", True, 0),
    ((32, 8), 16, 4096, "uniform", True, 0),
    ((32, 8), 2, 4096, "uniform", False, 0),
    ((8, 1), 2, 4096, "longtail", True, 0),
    ((8, 1), 16, 4096, "uniform", True, 0),
    ((8, 1), 2, 4096, "uniform", True, 4096),
    ((8, 1), 16, 4096, "longtail", True, 0),
)

# Three small cells for the TPU smoke; three configs each, spread over the
# lattice, so a compile failure on a large tile shows up too.
SMOKE_CELLS = (
    ((16, 2), 2, 1024, "uniform"),
    ((8, 8), 1, 2048, "uniform"),
    ((16, 4), 4, 1024, "spiky"),
)
SMOKE_CONFIGS_PER_CELL = 3


def pattern_length_weights(pattern: str, batch: int) -> list[float]:
    """Relative lengths of one pattern; the shared helpers plus bimodal."""
    if pattern == "bimodal":
        short = max(batch // 2, 1)
        return [1.0] * short + [3.0] * (batch - short)
    return pattern_weights(pattern, batch)


def cell_lengths(cell: dict) -> tuple[list[int], list[int]]:
    """Realized (q, k) lengths of one cell.

    k length is q length plus the cell's prefix tokens; fit cells have no
    prefix, so k == q there.
    """
    budget = cell["mean"] * cell["nseqs"]
    weights = pattern_length_weights(cell["pattern"], cell["nseqs"])
    q_lengths = split_budget(weights, budget)
    k_lengths = [length + cell["prefix"] for length in q_lengths]
    return q_lengths, k_lengths


def cell_name(
    num_q_heads: int,
    num_kv_heads: int,
    nseqs: int,
    mean: int,
    pattern: str,
    causal: bool,
    prefix: int,
) -> str:
    name = f"h{num_q_heads}k{num_kv_heads}-n{nseqs}-m{mean}-{pattern}"
    if not causal:
        name += "-noncausal"
    if prefix:
        name += f"-prefix{prefix}"
    return name


def make_cell(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    nseqs: int,
    mean: int,
    pattern: str,
    causal: bool = True,
    prefix: int = 0,
) -> tuple[dict, dict]:
    """(cell, shape): the descriptive cell and candidates()' static kwargs."""
    cell = {
        "name": cell_name(
            num_q_heads,
            num_kv_heads,
            nseqs,
            mean,
            pattern,
            causal,
            prefix,
        ),
        "num_q_heads": num_q_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": HEAD_DIM,
        "page_size": PAGE_SIZE,
        "nseqs": nseqs,
        "mean": mean,
        "pattern": pattern,
        "causal": causal,
        "prefix": prefix,
    }
    q_lengths, k_lengths = cell_lengths(cell)
    total_q = sum(q_lengths)
    max_seqlen_q = max(q_lengths)
    max_seqlen_k = max(k_lengths)
    capacity = next_pow2(max_seqlen_k)
    cell["max_seqlen_q"] = max_seqlen_q
    cell["max_seqlen_k"] = max_seqlen_k
    cell["capacity"] = capacity
    shape = {
        "total_q": total_q,
        "nseqs": nseqs,
        "max_seqlen_q": max_seqlen_q,
        "max_seqlen_k": max_seqlen_k,
        "page_size": PAGE_SIZE,
        "num_q_heads": num_q_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": HEAD_DIM,
        "capacity": capacity,
    }
    return cell, shape


def block_configs(shape: dict) -> list[tuple[int, int, int, int]]:
    """Every legal build of one shape as a 4-tuple."""
    blocks = paged_block_heuristic.candidates(**shape)
    return [
        (
            block.block_q,
            block.block_kv,
            block.block_q_compute,
            block.block_kv_compute,
        )
        for block in blocks
    ]


def check_config(
    config: tuple[int, int, int, int], page_size: int
) -> list[str]:
    """The paged kernel's pinned-tile checks (fwd_paged.check_paged_inputs)."""
    block_q, block_kv, block_q_compute, block_kv_compute = config
    del block_kv_compute  # Derived by pick_tile and always divides block_kv.
    problems = []
    if block_kv % page_size:
        problems.append(
            f"block_kv {block_kv} is not whole pages of {page_size}"
        )
    if block_q % block_q_compute:
        problems.append(
            f"block_q {block_q} is not a multiple of block_q_compute"
            f" {block_q_compute}"
        )
    if block_q // block_q_compute < 2:
        problems.append(
            f"block_q {block_q} holds fewer than 2 block_q_compute tiles"
        )
    return problems


def spread(configs: list[tuple[int, int, int, int]], count: int):
    """Up to count configs spread from the first (largest tile) to the last."""
    if len(configs) <= count:
        return configs
    step = (len(configs) - 1) / (count - 1)
    picks = sorted({round(index * step) for index in range(count)})
    return [configs[index] for index in picks]


def build_cells(split: str) -> list[tuple[dict, dict, list, list]]:
    """(cell, shape, configs, lengths) for every cell of one split."""
    if split == "fit":
        specs = [(pair, nseqs, mean, pattern, True, 0)
                 for pair, nseqs, mean, pattern in FIT_CELLS]
        per_cell = None
    elif split == "heldout":
        specs = HELDOUT_CELLS
        per_cell = None
    elif split == "smoke":
        specs = [(pair, nseqs, mean, pattern, True, 0)
                 for pair, nseqs, mean, pattern in SMOKE_CELLS]
        per_cell = SMOKE_CONFIGS_PER_CELL
    else:
        raise ValueError(f"unknown split: {split}")

    built = []
    for (num_q_heads, num_kv_heads), nseqs, mean, pattern, causal, prefix in (
        specs
    ):
        cell, shape = make_cell(
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            nseqs=nseqs,
            mean=mean,
            pattern=pattern,
            causal=causal,
            prefix=prefix,
        )
        configs = block_configs(shape)
        if per_cell is not None:
            configs = spread(configs, per_cell)
        q_lengths, k_lengths = cell_lengths(cell)
        lengths = {"q": q_lengths, "k": k_lengths}
        built.append((cell, shape, configs, lengths))
    return built


def write_split(split: str, out_dir: pathlib.Path) -> int:
    built = build_cells(split)
    out_dir.mkdir(parents=True, exist_ok=True)
    plans = []
    lines = []
    failures = 0
    for cell, shape, configs, lengths in built:
        for config in configs:
            problems = check_config(config, shape["page_size"])
            if problems:
                failures += 1
                print(
                    f"{cell['name']} {list(config)}: ILLEGAL: "
                    + "; ".join(problems),
                    file=sys.stderr,
                )
        if len(configs) < 4 and split != "smoke":
            print(
                f"{cell['name']}: only {len(configs)} legal configs",
                file=sys.stderr,
            )
        for config in configs:
            plans.append(
                {
                    "cell": cell,
                    "shape": shape,
                    "config": list(config),
                    "lengths": lengths,
                }
            )
        lines.append(
            {
                "cell": cell,
                "shape": shape,
                "lengths": lengths,
                "configs": [list(config) for config in configs],
            }
        )
        print(
            f"{cell['name']}: {len(configs)} configs"
            f" (q max {cell['max_seqlen_q']}, k max"
            f" {cell['max_seqlen_k']}, capacity {cell['capacity']})"
        )

    plans_path = out_dir / "plans.json"
    cells_path = out_dir / "cells.jsonl"
    plans_path.write_text(
        json.dumps(
            {
                "split": split,
                "head_dim": HEAD_DIM,
                "page_size": PAGE_SIZE,
                "plans": plans,
            },
            indent=1,
        )
        + "\n"
    )
    with cells_path.open("w") as handle:
        for line in lines:
            handle.write(json.dumps(line) + "\n")
    print(
        f"{split}: {len(built)} cells, {len(plans)} plans ->"
        f" {plans_path}, {cells_path}"
    )
    return 1 if failures else 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="split", required=True)
    for split in ("fit", "heldout", "smoke"):
        subparser = subparsers.add_parser(split)
        subparser.add_argument(
            "--out",
            type=pathlib.Path,
            required=True,
            help="directory for plans.json and cells.jsonl",
        )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return write_split(args.split, args.out)


if __name__ == "__main__":
    sys.exit(main())
