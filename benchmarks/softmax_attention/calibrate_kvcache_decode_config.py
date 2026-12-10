#!/usr/bin/env python3
"""Calibrate the packed paged merged-cache decode block heuristic.

The target call is flywheel's packed paged merged-cache single-token decode
(flash_attn_with_kvcache with a block_table and v_cache=None), bf16 KV on TPU
v6e. Every measurement pins one (block, items) config by calling
flash_attn_kvcache_pallas directly, with a fresh jax.jit per cell, the timing
protocol of benchmarks/common/timing.py, and one JSON line per finished cell so
a killed run resumes.

The production heuristic is
flywheel_tpu/softmax_attention/kvcache_decode_calibration.py; this script
produces the measurements that fill its CALIBRATION table.

The model, in milliseconds of wall clock around one jitted call:

    T = c_call + a * H_kv * d * L + c_step * steps

L is the tokens the kernel stages from the cache, summed over the call's rows
and rounded up to the kernel's cache-tile granularity (cache_tile_rows = 8 for
the bf16 token-major merged cache). It is nearly block-independent: a row's
staged tokens sum to ceil((cache_len + 1) / 8) * 8 whatever the block, so the
block changes only the step count, SMEM and VMEM. steps is the runtime item
count from the schedule divided by items_per_step; the kernel reads the actual
number of items (the call's cache lengths), so the static capacity enters the
schedule's array sizes only, never the step count.

Lengths are runtime data, so the heuristic averages L and steps over the
production WORKLOAD_PRIOR (copied there from the MLA decode calibration on the
MLA branch, since this branch is based on main).

The packed schedule and the paged block table are one flat int32 SMEM array
each. Past a threshold the compiled step runs in a slow regime, so the
heuristic filters candidates by the exact byte count:

    schedule = (5 + block/page) * max_items + max_steps + 2 * batch + 1
    table    = batch * round_up(pages_per_seq, block/page)
    smem     = 4 * (schedule + table + 2 * batch + 2 + pending)

max_items = round_up(batch * ceil(capacity / block), items), max_steps =
max_items // items; cache_seqlens and cache_batch_idx take a batch of int32
words each, num_active and v_scale one each, and the kernel's pending state
NUM_PENDING_FIELDS words. Preflight checks this model against the production
kvcache_smem_bytes helper.

Modes:
  plan       write the fit, cliff, batch and validation plans to JSON (host).
  preflight  check the resource formulas against the kernel and re-run the
             wrapper/direct crosscheck and the repeatability cells (TPU).
  sweep      measure the fit plan (TPU).
  validate   measure the held-out oracle and the heuristic/default choices
             (TPU).
  fit        fit the constants from a sweep JSONL (host); writes fit.json.
  report     score the heuristic on the validation JSONL (host); writes
             validation.json and prints the table.

Usage on the TPU:
  cd ~/flywheel-kvcache-tune && PYTHONPATH=. ~/venv-flywheel-tpu/bin/python \
      benchmarks/softmax_attention/calibrate_kvcache_decode_config.py \
      --mode sweep --out benchmarks/softmax_attention/results/kvcache_calibration
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
import sys
import time

from benchmarks.common.lengths import pattern_weights, split_budget
from flywheel_tpu.core.tiling import round_up
from flywheel_tpu.softmax_attention import dispatch
from flywheel_tpu.softmax_attention.config import vmem_limit_bytes
from flywheel_tpu.softmax_attention.kernels.decode import (
    NUM_PENDING_FIELDS,
    DecodeScheduleLayout,
    kvcache_smem_bytes,
)
from flywheel_tpu.softmax_attention.kvcache_decode_calibration import (
    CACHE_TILE_ROWS,
    MAX_BLOCK_KV,
    MAX_ITEMS_PER_STEP,
    MIN_MEASURED_BLOCK_KV,
    NUM_KV_STAGES,
    SMEM_BUDGET_FRACTION,
    SMEM_LIMIT_BYTES,
    WORKLOAD_PRIOR,
    KvcacheDecodeCostConstants,
    choose_packed_kvcache_config,
    config_cost,
    get_kvcache_decode_cost_constants,
    in_measured_domain,
    legal_block_kv,
    max_fit_items,
)

# The calibration target and its structural planning constants. The fitted
# a, c_step and c_call do not enter the plan, only max_block_kv and
# vmem_fraction do; the measured table supplies both.
DEVICE_NAME = "TPU v6"
CACHE_DTYPE = "bfloat16"
PLAN_CONSTANTS = get_kvcache_decode_cost_constants(DEVICE_NAME, CACHE_DTYPE)
VALID_STAGES = (2, 3, 4)
# A cell's cache must fit HBM next to the compiler's scratch; v6e has
# 31.24 GiB, and a 12 GiB pool leaves ample room.
MAX_CACHE_BYTES = 12 * 1024**3

# --------------------------------------------------------------------------
# Measurement plans
# --------------------------------------------------------------------------

SHAPES = {
    "32:4:128": (32, 4, 128),
    "16:1:128": (16, 1, 128),
    "8:8:128": (8, 8, 128),
    "16:1:256": (16, 1, 256),
    "32:4:256": (32, 4, 256),
    "32:32:256": (32, 32, 256),
}

# (shape, page, capacity, batch) fit groups: real uniform lengths equal to
# capacity, so the memory term and the step count vary across the grid.
FIT_GROUPS = (
    ("32:4:128", 128, 8192, 64),
    ("32:4:128", 128, 32768, 64),
    ("32:4:128", 128, 131072, 32),
    ("32:4:128", 256, 8192, 64),
    ("32:4:128", 256, 32768, 64),
    ("32:4:128", 256, 131072, 32),
    ("32:4:128", 512, 8192, 64),
    ("32:4:128", 512, 65536, 64),
    ("32:4:128", 512, 131072, 32),
    ("32:4:128", 1024, 8192, 64),
    ("32:4:128", 1024, 32768, 64),
    ("32:4:128", 1024, 131072, 32),
    ("16:1:128", 128, 8192, 64),
    ("16:1:128", 128, 32768, 64),
    ("16:1:128", 128, 131072, 64),
    ("16:1:128", 256, 8192, 64),
    ("16:1:128", 256, 32768, 64),
    ("16:1:128", 256, 131072, 64),
    ("16:1:128", 512, 8192, 64),
    ("16:1:128", 512, 131072, 64),
    ("16:1:128", 1024, 8192, 64),
    ("16:1:128", 1024, 131072, 64),
    ("8:8:128", 128, 8192, 64),
    ("8:8:128", 128, 32768, 64),
    ("8:8:128", 256, 8192, 64),
    ("8:8:128", 256, 32768, 64),
    ("8:8:128", 512, 8192, 64),
    ("8:8:128", 1024, 8192, 64),
    ("16:1:256", 128, 8192, 64),
    ("16:1:256", 128, 32768, 64),
    ("16:1:256", 128, 131072, 64),
    ("16:1:256", 256, 8192, 64),
    ("16:1:256", 256, 65536, 64),
    ("16:1:256", 512, 8192, 64),
    ("16:1:256", 512, 131072, 64),
    ("16:1:256", 1024, 8192, 64),
    ("16:1:256", 1024, 131072, 64),
    ("32:4:256", 128, 8192, 64),
    ("32:4:256", 128, 32768, 64),
    ("32:4:256", 256, 8192, 64),
    ("32:4:256", 256, 32768, 64),
    ("32:4:256", 512, 8192, 64),
    ("32:4:256", 1024, 8192, 64),
    ("32:32:256", 128, 8192, 32),
    ("32:32:256", 128, 16384, 16),
    ("32:32:256", 256, 8192, 32),
)

# Items checks at fixed (shape, page, capacity, batch): items 2 and 4 against
# the max-fit count to identify the per-step cost. The block lattice itself
# already spreads the step count across blocks; one fixed block per page
# separates the per-step cost from the per-block one.
ITEMS_CHECK_BLOCKS = {
    128: (1024,),
    256: (768,),
    512: (512,),
    1024: (1024,),
}

# The SMEM cliff scan: cheap shape, short uniform lengths, a padded block
# table so only the schedule and table sizes grow.
CLIFF_SHAPE = "16:1:128"
CLIFF_LENGTH = 8192
CLIFF_CAPACITIES = (32768, 49152, 65536, 98304, 131072)
CLIFF_BATCHES = (64, 128)
CLIFF_BLOCKS = {128: (768, 1024, 1280, 2048), 256: (768, 1024, 2048),
                1024: (2048,)}

# The batch fixed-cost sweep.
BATCH_SHAPES = ("32:4:128", "16:1:128")
BATCH_POINTS = (1, 8, 32, 128)

# Repeatability cells (fresh processes through the JSONL resume: cell_key adds
# -r<rep>).
NOISE_CELLS = (
    ("32:4:128", 64, 8192, 1024, 1024, 8),
    ("16:1:128", 64, 8192, 1024, 1024, 2),
    ("16:1:128", 64, 8192, 128, 1024, 8),
    ("32:4:128", 64, 1100, 128, 1024, 8),
)


@dataclasses.dataclass(frozen=True)
class Workload:
    """One held-out validation workload."""

    name: str
    shape: str
    page: int
    batch: int
    mean_len: int
    pattern: str
    table_pages: int | None = None


VALIDATION_WORKLOADS = tuple(
    Workload(
        f"{spec}-{pattern}",
        shape, page, batch, mean_len, pattern, table_pages,
    )
    for spec, shape, page, batch, mean_len, table_pages in (
        # mean 4096: the 1024-page bucket cannot admit a 32x spike of a
        # mean-8192 batch of 64 (its longest row would need 1380 pages); the
        # capacity, which drives the SMEM cliff, is the point of this case.
        ("k1-risk-p128-cap131072", "32:4:128", 128, 64, 4096, 1024),
        ("k2-hk8-p256", "8:8:128", 256, 64, 8192, None),
        ("k3-d256-p512", "16:1:256", 512, 64, 16384, None),
        ("k4-hk32-p128", "32:32:256", 128, 32, 4096, None),
    )
    for pattern in ("uniform", "spiky", "longtail", "pareto")
)

VALIDATION_PATTERNS = ("uniform", "spiky", "longtail", "pareto")


def workload_lengths(workload):
    weights = pattern_weights(workload.pattern, workload.batch)
    contexts = split_budget(weights, workload.batch * (workload.mean_len - 1))
    return [length + 1 for length in contexts]


def workload_capacity(workload):
    if workload.table_pages is not None:
        return workload.table_pages * workload.page
    longest = max(workload_lengths(workload))
    return -(-longest // workload.page) * workload.page


def check_workload(workload):
    """(own pages per row, cache bytes) and the table-capacity sanity check."""
    lengths = workload_lengths(workload)
    own_pages = -(-max(lengths) // workload.page)
    if workload.table_pages is not None and own_pages > workload.table_pages:
        raise ValueError(
            f"{workload.name}: the longest row needs {own_pages} pages,"
            f" past the {workload.table_pages}-page table."
        )
    heads, heads_k, head_dim = SHAPES[workload.shape]
    pages = sum(-(-length // workload.page) for length in lengths)
    cache_bytes = pages * workload.page * 2 * heads_k * head_dim * 2
    return own_pages, cache_bytes


def cell(shape, batch, length, page, block, items, tags, pattern="uniform",
         table_pages=None, rep=0, stages=NUM_KV_STAGES):
    heads, heads_k, head_dim = SHAPES[shape]
    return {
        "heads": heads, "heads_k": heads_k, "head_dim": head_dim,
        "batch": batch, "length": length, "page": page,
        "block": block, "compute": block,
        "stages": stages, "items": items,
        "pattern": pattern, "table_pages": table_pages, "rep": rep,
        "tags": list(tags),
    }


def fit_cells():
    cells = []
    for shape, page, capacity, batch in FIT_GROUPS:
        heads, heads_k, head_dim = SHAPES[shape]
        tag = ["fit", f"p{page}", f"c{capacity}"]
        lattice = legal_block_kv(page, min(MAX_BLOCK_KV, capacity))
        blocks = [
            block for block in lattice
            if block >= MIN_MEASURED_BLOCK_KV
            and in_measured_domain(block, page_size=page, capacity=capacity)
        ]
        # Every VMEM-legal block in the general domain at max-fit items.
        maxfit = {}
        for block in blocks:
            items = max_fit_items(
                block, num_query_heads=heads, num_kv_heads=heads_k,
                head_dim=head_dim, kv_itemsize=2, batch=batch,
                constants=PLAN_CONSTANTS,
            )
            if items is None:
                continue
            maxfit[block] = items
            cells.append(cell(
                shape, batch, capacity, page, block, items, tag
            ))
        # Items checks at a few blocks: the per-step cost is identified by the
        # step spread between the max-fit count and two (or four) items.
        check_blocks = [
            block for block in ITEMS_CHECK_BLOCKS[page] if block <= capacity
        ]
        for block in check_blocks:
            if block not in maxfit:
                continue
            for items in (2, 4):
                if items < maxfit[block]:
                    cells.append(cell(
                        shape, batch, capacity, page, block, items,
                        tag + ["items-check"],
                    ))
        # The VMEM-forced small blocks when no block >= 512 fits two items.
        if not maxfit:
            for block in lattice:
                if block >= MIN_MEASURED_BLOCK_KV:
                    continue
                items = max_fit_items(
                    block, num_query_heads=heads, num_kv_heads=heads_k,
                    head_dim=head_dim, kv_itemsize=2, batch=batch,
                    constants=PLAN_CONSTANTS,
                )
                if items is not None:
                    cells.append(cell(
                        shape, batch, capacity, page, block, items,
                        tag + ["vmem-forced"],
                    ))
    return dedup_cells(cells)


def cliff_cells():
    cells = []
    for page in (128, 256, 1024):
        for block in CLIFF_BLOCKS[page]:
            for capacity in CLIFF_CAPACITIES:
                if block > capacity:
                    continue
                for batch in CLIFF_BATCHES:
                    cells.append(cell(
                        CLIFF_SHAPE, batch, CLIFF_LENGTH, page, block,
                        MAX_ITEMS_PER_STEP, ["cliff"],
                        table_pages=capacity // page,
                    ))
    return dedup_cells(cells)


def batch_cells():
    cells = []
    for shape in BATCH_SHAPES:
        for batch in BATCH_POINTS:
            cells.append(cell(
                shape, batch, 8192, 1024, 1024, 2, ["batch-sweep"]
            ))
    return dedup_cells(cells)


def noise_cells():
    cells = []
    for rep in (1, 2):
        for shape, batch, length, page, block, items in NOISE_CELLS:
            cells.append(cell(
                shape, batch, length, page, block, items, ["noise"], rep=rep
            ))
    return dedup_cells(cells)


def heuristic_choice(*, shape, batch, capacity, page, constants):
    """(block, items, predicted_ms) from the production chooser, or None.

    A thin adapter: choose_packed_kvcache_config picks the config, and
    config_cost prices it with the same trial constants. The calibration uses
    it so the scored heuristic is exactly the shipped one.
    """
    heads, heads_k, head_dim = shape
    config = choose_packed_kvcache_config(
        batch=batch, page_size=page, capacity=capacity,
        num_query_heads=heads, num_kv_heads=heads_k, head_dim=head_dim,
        dtype=CACHE_DTYPE, append=True, device_name=DEVICE_NAME,
        constants=constants, prior=WORKLOAD_PRIOR,
    )
    if config is None:
        return None
    block, _, _, items = config
    predicted = config_cost(
        block, items, batch=batch, capacity=capacity,
        num_kv_heads=heads_k, head_dim=head_dim, constants=constants,
    )
    return block, items, predicted


def validation_cells(workload, constants=None):
    """Oracle lattice cells plus the heuristic and default choices.

    Oracle: every legal block (small blocks included) that is VMEM-legal at
    two items or more, at max-fit items and at two items. The oracle uses the
    hardware VMEM limit so that hardware-legal cells between the heuristic's
    80 MiB budget and the 100 MiB limit are measured; the heuristic itself
    keeps the 80 MiB budget. The heuristic's and the analytic default's
    choices are added so their measured times exist even when they are not
    lattice cells.
    """
    shape = SHAPES[workload.shape]
    heads, heads_k, head_dim = shape
    check_workload(workload)
    capacity = workload_capacity(workload)
    page = workload.page
    tag = ["validate", workload.name]
    hardware = dataclasses.replace(PLAN_CONSTANTS, vmem_fraction=1.0)
    cells = []
    for block in legal_block_kv(page, min(MAX_BLOCK_KV, capacity)):
        items = max_fit_items(
            block, num_query_heads=heads, num_kv_heads=heads_k,
            head_dim=head_dim, kv_itemsize=2, batch=workload.batch,
            constants=hardware,
        )
        if items is not None:
            cells.append(cell(
                workload.shape, workload.batch, workload.mean_len,
                page, block, items, tag, pattern=workload.pattern,
                table_pages=workload.table_pages,
            ))
        if items is not None and items != 2:
            cells.append(cell(
                workload.shape, workload.batch, workload.mean_len,
                page, block, 2, tag, pattern=workload.pattern,
                table_pages=workload.table_pages,
            ))
    if constants is not None:
        choice = heuristic_choice(
            shape=shape, batch=workload.batch, capacity=capacity, page=page,
            constants=constants,
        )
        if choice is not None:
            block, items, _ = choice
            cells.append(cell(
                workload.shape, workload.batch, workload.mean_len, page,
                block, items, tag + ["heuristic"],
                pattern=workload.pattern, table_pages=workload.table_pages,
            ))
        default = dispatch.default_packed_config(
            num_query_heads=heads, num_kv_heads=heads_k, head_dim=head_dim,
            capacity=capacity, kv_itemsize=2, batch=workload.batch,
            page_size=page, device_name=DEVICE_NAME,
        )
        if default is not None:
            block, _, _, items = default
            cells.append(cell(
                workload.shape, workload.batch, workload.mean_len, page,
                block, items, tag + ["analytic-default"],
                pattern=workload.pattern, table_pages=workload.table_pages,
            ))
    return dedup_cells(cells)


def dedup_cells(cells):
    merged = {}
    for c in cells:
        key = cell_key(c)
        if key in merged:
            merged[key]["tags"] = sorted(
                set(merged[key]["tags"]) | set(c["tags"])
            )
        else:
            merged[key] = c
    return list(merged.values())


def cell_key(c):
    extra = ""
    if c.get("pattern", "uniform") != "uniform":
        extra += f"-{c['pattern']}"
    if c.get("table_pages"):
        extra += f"-t{c['table_pages']}"
    if c.get("rep"):
        extra += f"-r{c['rep']}"
    return (
        f"hq{c['heads']}-hk{c['heads_k']}-d{c['head_dim']}"
        f"-b{c['batch']}-l{c['length']}-p{c['page']}"
        f"-B{c['block']}-C{c['compute']}-S{c['stages']}-I{c['items']}"
        f"{extra}"
    )


# --------------------------------------------------------------------------
# Fitting (stdlib only)
# --------------------------------------------------------------------------


def solve_linear(matrix, rhs):
    """Gaussian elimination with partial pivoting, small dense systems."""
    size = len(rhs)
    a = [list(row) + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-18:
            raise ValueError("singular normal equations")
        a[col], a[pivot] = a[pivot], a[col]
        for row in range(col + 1, size):
            factor = a[row][col] / a[col][col]
            for k in range(col, size + 1):
                a[row][k] -= factor * a[col][k]
    solution = [0.0] * size
    for row in range(size - 1, -1, -1):
        total = a[row][size] - sum(
            a[row][k] * solution[k] for k in range(row + 1, size)
        )
        solution[row] = total / a[row][row]
    return solution


def weighted_least_squares(rows, targets, weights):
    size = len(rows[0])
    normal = [[0.0] * size for _ in range(size)]
    rhs = [0.0] * size
    for row, target, weight in zip(rows, targets, weights):
        w = weight * weight
        for i in range(size):
            rhs[i] += w * row[i] * target
            for j in range(size):
                normal[i][j] += w * row[i] * row[j]
    return solve_linear(normal, rhs)


def scaled_least_squares(rows, targets, weights):
    """Weighted least squares after scaling each column to unit RMS.

    The token column is ~1e8 and the step column ~1e2, so the unscaled normal
    equations lose most of their significant digits. Scaling changes no
    fitted prediction; it only keeps the solve well conditioned.
    """
    size = len(rows[0])
    scales = []
    for column in range(size):
        rms = math.sqrt(
            sum((weight * row[column]) ** 2
                for row, weight in zip(rows, weights)) / len(rows)
        )
        scales.append(rms if rms > 0.0 else 1.0)
    scaled = [
        [row[column] / scales[column] for column in range(size)]
        for row in rows
    ]
    coefficients = weighted_least_squares(scaled, targets, weights)
    return [
        coefficient / scale
        for coefficient, scale in zip(coefficients, scales)
    ]


def fit_constants(records, *, smem_max=SMEM_BUDGET_FRACTION):
    """Fit a, c_step and c_call.

    records must carry load_tokens, steps, heads_k, head_dim, median_ms and
    smem_bytes. Only fast-regime packed cells (items >= 2) enter. The fit
    minimizes relative error, since the heuristic's regret is a relative one:
    weights are 1 / measured.
    """
    cells = [
        record for record in records
        if record.get("status") == "ok"
        and record.get("items", 0) >= 2
        and record.get("batch", 0) >= 2
        and record.get("smem_bytes", 0)
        <= smem_max * SMEM_LIMIT_BYTES
        and not any("cliff" in tag for tag in record.get("tags", ()))
    ]
    rows = [
        [
            1.0,
            record["heads_k"] * record["head_dim"] * record["load_tokens"],
            record["steps"],
        ]
        for record in cells
    ]
    targets = [record["median_ms"] for record in cells]
    weights = [1.0 / target for target in targets]
    coefficients = scaled_least_squares(rows, targets, weights)
    constants = KvcacheDecodeCostConstants(
        a=coefficients[1], c_step=coefficients[2], c_call=coefficients[0]
    )
    predictions = [sum(r * c for r, c in zip(row, coefficients))
                   for row in rows]
    metrics = fit_metrics(cells, predictions, constants)
    metrics["smem_max_fraction"] = smem_max
    metrics["excluded_slow_or_unpacked"] = [
        record["key"] for record in records
        if record.get("status") == "ok" and record not in cells
    ]
    return constants, metrics


def fit_metrics(cells, predictions, constants, *, page=None):
    pairs = [
        (record, prediction) for record, prediction in zip(cells, predictions)
        if page is None or record["page"] == page
    ]
    if not pairs:
        return {}
    measured = [record["median_ms"] for record, _ in pairs]
    mean = sum(measured) / len(measured)
    ss_res = sum((record["median_ms"] - prediction) ** 2
                 for record, prediction in pairs)
    ss_tot = sum((value - mean) ** 2 for value in measured)
    relative = [
        abs(prediction - record["median_ms"]) / record["median_ms"]
        for record, prediction in pairs
    ]
    worst = max(
        pairs, key=lambda pair: abs(pair[1] - pair[0]["median_ms"])
        / pair[0]["median_ms"],
    )
    return {
        "n": len(pairs),
        "r2": 1.0 - ss_res / ss_tot if ss_tot else 0.0,
        "mape_pct": 100.0 * sum(relative) / len(relative),
        "max_rel_residual_pct": 100.0 * max(relative),
        "worst_key": worst[0]["key"],
        "worst_measured_ms": worst[0]["median_ms"],
        "worst_predicted_ms": worst[1],
        "constants": dataclasses.asdict(constants),
    }


def metrics_by(records, predictions, field):
    groups = {}
    for record, prediction in zip(records, predictions):
        groups.setdefault(record[field], []).append((record, prediction))
    out = {}
    for value, pairs in sorted(groups.items()):
        relative = [
            abs(prediction - record["median_ms"]) / record["median_ms"]
            for record, prediction in pairs
        ]
        bias = [
            (prediction - record["median_ms"]) / record["median_ms"]
            for record, prediction in pairs
        ]
        out[str(value)] = {
            "n": len(pairs),
            "mape_pct": 100.0 * sum(relative) / len(relative),
            "bias_pct": 100.0 * sum(bias) / len(bias),
        }
    return out


# --------------------------------------------------------------------------
# JSONL I/O
# --------------------------------------------------------------------------


def read_jsonl(path):
    records = {}
    if not pathlib.Path(path).exists():
        return records
    for line in pathlib.Path(path).read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            records[record.get("key")] = record
    return records


def terminal(record):
    return record.get("status") in (
        "ok", "skipped_hbm", "skipped_vmem", "skipped_legal", "run_error",
    )


def write_json(path, payload):
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(path).write_text(json.dumps(payload, indent=2))


# --------------------------------------------------------------------------
# Measurement driver (TPU)
# --------------------------------------------------------------------------


class Harness:
    """One pinned packed-kernel build per cell, as the benchmark builds it.

    The public flash_attn_with_kvcache resolves its config inside its own
    trace, and JAX keys its executable cache on the traced arguments, so
    monkeypatching the selector can silently reuse an executable built for
    another config. Calling flash_attn_kvcache_pallas directly, with the
    config closed over by a fresh jax.jit per cell, pins every cell.
    """

    def __init__(self, dtype_name):
        import jax
        import jax.numpy as jnp

        from flywheel_tpu.softmax_attention.config import vmem_limit_bytes
        from flywheel_tpu.softmax_attention.kernels import decode as kernel
        from flywheel_tpu.softmax_attention.variant import fused_q_scale

        self.jax = jax
        self.jnp = jnp
        self.kernel = kernel
        self.fused_q_scale = fused_q_scale
        self.dtype = jnp.dtype(dtype_name)
        self.vmem_limit = vmem_limit_bytes()
        self.vmem_budget = int(PLAN_CONSTANTS.vmem_fraction * self.vmem_limit)

    def vmem_bytes(self, c):
        return self.kernel.kvcache_config_vmem_bytes(
            c["block"], c["compute"], c["stages"], c["items"],
            num_query_heads=c["heads"], num_kv_heads=c["heads_k"],
            head_dim=c["head_dim"], kv_itemsize=self.dtype.itemsize,
            batch=c["batch"],
        )

    def table_width(self, c):
        if c.get("table_pages"):
            return c["table_pages"]
        if c.get("pattern", "uniform") == "uniform":
            return math.ceil(c["length"] / c["page"])
        # A pattern's longest row exceeds the mean length; the block table
        # runs to its own-page count.
        scenario = self.scenario_cell(c)
        return int(math.ceil(int(scenario.seq_lens.max()) / c["page"]))

    @staticmethod
    def scenario_cell(c):
        from benchmarks.softmax_attention.kvcache_scenarios import Cell

        return Cell(
            impl="flywheel",
            scenario="decode",
            heads=c["heads"],
            heads_k=c["heads_k"],
            head_dim=c["head_dim"],
            seq=c["length"],
            chunk=1,
            batch=c["batch"],
            decode_tokens=1,
            page_size=c["page"],
            pattern=c.get("pattern", "uniform"),
        )

    def build(self, c):
        """(jit_fn, cache, operands, capacity, row lengths) for a cell."""
        import jax
        import jax.numpy as jnp
        import numpy as np

        from benchmarks.softmax_attention.kvcache_scenarios import (
            fill_cache,
            make_inputs,
        )
        from flywheel_tpu.softmax_attention.kv_layout import (
            merged_cache_heads,
        )
        from flywheel_tpu.softmax_attention.variant import Variant

        page = c["page"]
        scenario = self.scenario_cell(c)
        calls, block_table, starts = make_inputs(scenario)
        q, k, v = calls[0]
        if c.get("table_pages"):
            # A deployment's capacity bucket: rows past a request's own pages
            # repeat its last page, so the kernel never reads them.
            pad = c["table_pages"] - block_table.shape[1]
            if pad < 0:
                raise ValueError(
                    f"table_pages {c['table_pages']} is below the batch's"
                    f" {block_table.shape[1]} pages."
                )
            block_table = jnp.pad(
                block_table, ((0, 0), (0, pad)), mode="edge"
            )
        cache_shape = (
            scenario.num_pages,
            page,
            merged_cache_heads(c["heads_k"], self.dtype),
            c["head_dim"],
        )
        cache = fill_cache(
            cache_shape, self.dtype, np.random.default_rng(1)
        )
        flat_table = block_table.reshape(-1)
        start = starts[0]
        capacity = flat_table.shape[0] // c["batch"] * page
        scale = self.fused_q_scale(1.0 / math.sqrt(c["head_dim"]), 0.0)
        variant = Variant(
            softmax_scale=float(1.0 / math.sqrt(c["head_dim"])),
            causal=True,
            window_size=(-1, -1),
            has_kv_scales=True,
        )
        config = (c["block"], c["compute"], c["stages"], c["items"])
        kernel = self.kernel.flash_attn_kvcache_pallas
        jnp_ = jnp

        def call(cache, q, k, v, start):
            # As flash_attn_with_kvcache's decode path: q in log2 units, one
            # new token a row, the merged cache as the only cache operand.
            q_scaled = (
                q.astype(jnp_.float32) * scale
            ).astype(q.dtype)
            out, new_cache = kernel(
                q_scaled,
                cache,
                None,
                k,
                v,
                start,
                jnp_.arange(c["batch"], dtype=jnp_.int32),
                has_new=True,
                variant=variant,
                interpret=False,
                kv_config=config,
                block_table=flat_table,
                num_active=jnp_.full((1,), c["batch"], jnp_.int32),
                merged_cache=True,
                nheads_k=c["heads_k"],
                v_scale=jnp_.float32(1.0),
                sinks=None,
            )
            return out, new_cache

        jit_fn = jax.jit(call, donate_argnums=(0,))
        row_lens = np.asarray(scenario.seq_lens, np.int64)
        return jit_fn, cache, (q, k, v, start), capacity, row_lens

    def measure(self, c):
        record = dict(c)
        record["key"] = cell_key(c)
        record["capacity"] = self.table_width(c) * c["page"]
        record["pages_per_seq"] = self.table_width(c)
        record["vmem_bytes"] = self.vmem_bytes(c)
        record["vmem_budget_bytes"] = self.vmem_budget
        record["vmem_limit_bytes"] = self.vmem_limit
        record["over_vmem_budget"] = record["vmem_bytes"] > self.vmem_budget
        cache_bytes = (
            c["batch"] * c["length"]
            * 2 * c["heads_k"] * c["head_dim"] * self.dtype.itemsize
        )
        record["cache_bytes"] = cache_bytes
        if record["vmem_bytes"] > self.vmem_limit:
            record["status"] = "skipped_vmem"
            return record
        if c["block"] % c["page"] or c["block"] % 128 or c["compute"] % 128:
            record["status"] = "skipped_legal"
            return record
        if c["block"] % c["compute"] or c["stages"] not in VALID_STAGES:
            record["status"] = "skipped_legal"
            return record
        if cache_bytes > MAX_CACHE_BYTES:
            record["status"] = "skipped_hbm"
            return record

        from benchmarks.common.timing import time_call

        jax = self.jax
        jax.clear_caches()
        jit_fn, cache, operands, capacity, row_lens = self.build(c)
        block, items = c["block"], c["items"]
        record["capacity_actual"] = capacity
        items_total = sum(
            max(-(-int(length) // block), 1) for length in row_lens
        )
        record["items_total"] = items_total
        record["steps"] = max(1, math.ceil(items_total / items))
        record["compute_tokens"] = items_total * block
        record["load_tokens"] = int(
            sum(-(-int(length) // CACHE_TILE_ROWS) * CACHE_TILE_ROWS
                for length in row_lens)
        )
        try:
            start = time.perf_counter()
            lowered = jit_fn.lower(cache, *operands)
            record["trace_lower_s"] = time.perf_counter() - start
            start = time.perf_counter()
            compiled = lowered.compile()
            record["compile_s"] = time.perf_counter() - start
            start = time.perf_counter()
            first = compiled(cache, *operands)
            jax.block_until_ready(first)
            record["first_run_s"] = time.perf_counter() - start

            def step(state):
                return compiled(state, *operands)

            timing, out = time_call(step, first[1])
            record.update({
                "status": "ok",
                "median_ms": timing["median_ms"],
                "samples_ms": timing["samples_ms"],
                "measure_iters": timing["iters"],
                "measure_warmup": timing["warmup_calls"],
                "measure_compile_s": timing["compile_s"],
            })
            del out
        except Exception as error:  # pylint: disable=broad-except
            record["status"] = "run_error"
            record["error"] = f"{type(error).__name__}: {error}"[:500]
        finally:
            del jit_fn, cache, operands
            jax.clear_caches()
        record["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        return record


def crosscheck(dtype_name):
    """Time the public wrapper and the direct kernel at the resolved config."""
    import jax

    from benchmarks.common.timing import time_call
    from benchmarks.softmax_attention.kvcache_scenarios import (
        Cell,
        build_flywheel,
        make_inputs,
    )
    from flywheel_tpu.softmax_attention.dispatch import (
        resolve_kvcache_config,
    )
    from flywheel_tpu.softmax_attention.variant import Variant

    results = []
    for shape, batch, length, page in (
        ("32:4:128", 64, 8192, 1024),
        ("16:1:128", 32, 16384, 128),
    ):
        heads, heads_k, head_dim = SHAPES[shape]
        scenario = Cell(
            impl="flywheel", scenario="decode", heads=heads,
            heads_k=heads_k, head_dim=head_dim, seq=length, chunk=1,
            batch=batch, decode_tokens=1, page_size=page,
        )
        inputs = make_inputs(scenario)
        step, fresh, info = build_flywheel(scenario, inputs, None)
        timing, _ = time_call(step, fresh())
        wrapper_ms = timing["median_ms"]
        record = {
            "mode": "crosscheck_wrapper",
            "shape": shape, "batch": batch, "length": length, "page": page,
            "median_ms": wrapper_ms,
            "compile_s": timing["compile_s"],
            "samples_ms": timing["samples_ms"],
            "info": info,
        }
        # The wrapper's resolved config, computed from the same build inputs.
        variant = Variant(
            softmax_scale=float(1.0 / math.sqrt(head_dim)),
            causal=True, window_size=(-1, -1), has_kv_scales=True,
        )
        flat_table = inputs[1].reshape(-1)
        capacity = flat_table.shape[0] // batch * page
        config = resolve_kvcache_config(
            page_size=page, dtype=jax.numpy.dtype(dtype_name),
            num_query_heads=heads, num_kv_heads=heads_k, head_dim=head_dim,
            capacity=capacity, batch=batch, append=True, variant=variant,
            merged_cache=True, query_tokens=1,
        )
        record["resolved_config"] = list(config)
        if config[0] != config[1]:
            raise ValueError(
                f"the packed crosscheck expects block_kv_compute ="
                f" block_kv; got {config}"
            )
        harness = Harness(dtype_name)
        pinned = cell(
            shape, batch, length, page, config[0], config[3], ["crosscheck"],
            stages=config[2],
        )
        direct = harness.measure(pinned)
        record["direct_median_ms"] = direct.get("median_ms")
        record["direct_compile_s"] = direct.get("compile_s")
        record["direct_status"] = direct.get("status")
        if direct.get("median_ms") and wrapper_ms:
            record["ratio_direct_over_wrapper"] = (
                direct["median_ms"] / wrapper_ms
            )
        jax.clear_caches()
        results.append(record)
    return results


def measure_plan(cells, out_dir, *, retry_errors=False, max_cells=None,
                 max_seconds=None):
    """Measure cells through the harness, one JSON line per cell."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "measurements.jsonl"
    done = {
        key: record for key, record in read_jsonl(out_path).items()
        if terminal(record)
    }
    pending = [
        c for c in dedup_cells(cells)
        if cell_key(c) not in done
        or (retry_errors and done[cell_key(c)].get("status") == "run_error")
    ]
    print(f"planned {len(cells)} cells; {len(done)} recorded;"
          f" {len(pending)} pending")
    harness = Harness("bfloat16")
    started = time.perf_counter()
    measured = 0
    with out_path.open("a") as sink:
        for index, c in enumerate(pending):
            if max_seconds is not None and (
                time.perf_counter() - started > max_seconds
            ):
                print("time budget reached")
                break
            if max_cells is not None and measured >= max_cells:
                print("cell budget reached")
                break
            record = harness.measure(c)
            capacity = record["capacity"]
            record["smem_bytes"] = kvcache_smem_bytes(
                c["block"], c["items"], batch=c["batch"],
                capacity=capacity, page_size=c["page"], append=True,
            )
            record["smem_fraction"] = record["smem_bytes"] / SMEM_LIMIT_BYTES
            sink.write(json.dumps(record) + "\n")
            sink.flush()
            measured += 1
            print(
                f"[{index + 1}/{len(pending)}] {record['key']}"
                f" {record['status']}"
                f" med={record.get('median_ms')}"
                f" vmem={record['vmem_bytes'] / 2**20:.1f}MiB"
                f" smem={record['smem_bytes'] / 2**10:.0f}KiB"
                f" ({100 * record['smem_fraction']:.0f}%)"
            )
    print(f"measured {measured} new cells in"
          f" {time.perf_counter() - started:.0f} s")


def preflight(out_dir):
    """Check the production resource helpers against the kernel's layout."""
    import jax

    from flywheel_tpu.softmax_attention.kernels import decode as kernel
    from flywheel_tpu.softmax_attention.traits import DecodeTraits

    budget = PLAN_CONSTANTS.vmem_fraction * vmem_limit_bytes()
    checks = []
    for shape, page, capacity, batch in (
        ("32:4:128", 128, 131072, 64),
        ("32:4:128", 128, 8192, 64),
        ("16:1:128", 256, 98304, 128),
        ("32:32:256", 128, 8192, 32),
        ("16:1:256", 1024, 131072, 64),
    ):
        heads, heads_k, head_dim = SHAPES[shape]
        for block, items in (
            (1024, 8), (768, 8), (2048, 5), (512, 2),
        ):
            if block > capacity or block < page or block % page:
                continue
            pages_per_item = block // page
            max_items = round_up(
                batch * -(-capacity // block), items
            )
            layout = DecodeScheduleLayout(
                max_items=max_items,
                items_per_step=items,
                pages_per_item=pages_per_item,
                write_rows=batch,
            )
            padded_pages = round_up(-(-capacity // page), pages_per_item)
            table_words = batch * padded_pages
            # Independently sum the layout words, the table and the scalar
            # prefetch words; the production helper must agree.
            model_smem = 4 * (
                layout.size + table_words + 2 * batch + 2 + NUM_PENDING_FIELDS
            )
            production_smem = kvcache_smem_bytes(
                block, items, batch=batch, capacity=capacity,
                page_size=page, append=True,
            )
            production_items = max_fit_items(
                block, num_query_heads=heads, num_kv_heads=heads_k,
                head_dim=head_dim, kv_itemsize=2, batch=batch,
                constants=PLAN_CONSTANTS,
            )
            direct_items = next((
                candidate
                for candidate in range(MAX_ITEMS_PER_STEP, 1, -1)
                if kernel.kvcache_config_vmem_bytes(
                    block, block, NUM_KV_STAGES, candidate,
                    num_query_heads=heads, num_kv_heads=heads_k,
                    head_dim=head_dim, kv_itemsize=2, batch=batch,
                ) <= budget
            ), None)
            checks.append({
                "shape": shape, "page": page, "capacity": capacity,
                "batch": batch, "block": block, "items": items,
                "schedule_bytes": 4 * layout.size,
                "table_bytes": 4 * table_words,
                "smem_model": model_smem,
                "smem_production": production_smem,
                "smem_match": model_smem == production_smem,
                "items_production": production_items,
                "items_direct": direct_items,
                "items_match": production_items == direct_items,
            })
    cross = crosscheck("bfloat16")
    traits = DecodeTraits(
        batch=64, num_q_heads=32, num_kv_heads=4, head_dim=128,
        query_tokens=1, kv_config=(1024, 1024, 2, 8),
        cache_dtype=jax.numpy.bfloat16, is_merged_cache=True,
        is_cache_head_major=False, is_bitcast_load=True, has_new=True,
        capacity=8192, page_size=128, pages_per_seq=64,
    )
    write_json(pathlib.Path(out_dir) / "preflight.json", {
        "resource_checks": checks,
        "all_match": all(
            check["smem_match"] and check["items_match"]
            for check in checks
        ),
        "crosscheck": cross,
        "cache_tile_rows_merged": traits.cache_tile_rows,
        "cache_tile_rows_note": (
            "measured load_tokens = sum ceil(seq_len/8)*8"
        ),
    })
    print(json.dumps(checks, indent=2))
    jax.clear_caches()


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------


def record_status(records, workload, tag):
    for record in records.values():
        tags = record.get("tags", ())
        if workload.name in tags and tag in tags:
            return record.get("status")
    return None


def report(out_dir, constants):
    """Score the heuristic on the validation JSONL."""
    records = read_jsonl(pathlib.Path(out_dir) / "measurements.jsonl")
    rows = []
    for workload in VALIDATION_WORKLOADS:
        # Select by planned key, not by tag: a cell already measured in the
        # fit grid is reused and never re-tagged with the workload name.
        planned = {
            cell_key(c) for c in validation_cells(workload, constants)
        }
        cells = [
            record for key, record in records.items()
            if record.get("status") == "ok"
            and (
                key in planned
                or workload.name in record.get("tags", ())
            )
        ]
        if not cells:
            rows.append({
                "workload": workload.name, "status": "unmeasured",
            })
            continue
        shape = SHAPES[workload.shape]
        capacity = workload_capacity(workload)
        by_key = {cell_key_from_record(c): c for c in cells}
        best = min(cells, key=lambda c: c["median_ms"])
        choice = heuristic_choice(
            shape=shape, batch=workload.batch, capacity=capacity,
            page=workload.page, constants=constants,
        )
        default = dispatch.default_packed_config(
            num_query_heads=shape[0], num_kv_heads=shape[1],
            head_dim=shape[2], capacity=capacity, kv_itemsize=2,
            batch=workload.batch, page_size=workload.page,
            device_name=DEVICE_NAME,
        )
        choice_record = None
        if choice is not None:
            choice_record = by_key.get(
                validation_key(workload, choice[0], choice[1])
            )
        default_record = None
        if default is not None:
            default_record = by_key.get(
                validation_key(workload, default[0], default[3])
            )
        choice_status = record_status(
            records, workload, "heuristic"
        )
        default_status = record_status(
            records, workload, "analytic-default"
        )
        row = {
            "workload": workload.name,
            "shape": workload.shape, "page": workload.page,
            "batch": workload.batch, "mean_len": workload.mean_len,
            "pattern": workload.pattern,
            "capacity": capacity,
            "oracle_cells": len(cells),
            "best_ms": best["median_ms"],
            "best_config": [best["block"], best["items"]],
            "heuristic_config": None if choice is None else [choice[0],
                                                             choice[1]],
            "heuristic_predicted_ms": None if choice is None else choice[2],
            "fallback_to_analytic": choice is None,
            "heuristic_smem_fraction": (
                None if choice is None else kvcache_smem_bytes(
                    choice[0], choice[1], batch=workload.batch,
                    capacity=capacity, page_size=workload.page, append=True,
                ) / SMEM_LIMIT_BYTES
            ),
            "heuristic_ms": (
                None if choice_record is None else choice_record["median_ms"]
            ),
            "heuristic_regret_pct": (
                None if choice_record is None
                else 100.0 * (choice_record["median_ms"] / best["median_ms"]
                              - 1.0)
            ),
            "heuristic_status": choice_status,
            "analytic_default_config": (
                None if default is None else list(default)
            ),
            "analytic_default_status": default_status,
            "analytic_default_ms": (
                None if default_record is None
                else default_record["median_ms"]
            ),
            "analytic_default_regret_pct": (
                None if default_record is None
                else 100.0 * (default_record["median_ms"] / best["median_ms"]
                              - 1.0)
            ),
            "choice_unmeasured": (
                choice is not None and choice_record is None
            ),
        }
        rows.append(row)
    regrets = [
        row["heuristic_regret_pct"] for row in rows
        if row.get("heuristic_regret_pct") is not None
    ]
    default_regrets = [
        row["analytic_default_regret_pct"] for row in rows
        if row.get("analytic_default_regret_pct") is not None
    ]
    summary = {
        "n_workloads": len(rows),
        "heuristic_mean_regret_pct": (
            sum(regrets) / len(regrets) if regrets else None
        ),
        "heuristic_max_regret_pct": max(regrets) if regrets else None,
        "analytic_default_mean_regret_pct": (
            sum(default_regrets) / len(default_regrets)
            if default_regrets else None
        ),
        "analytic_default_max_regret_pct": (
            max(default_regrets) if default_regrets else None
        ),
        "acceptance_met": bool(
            regrets and len(regrets) == len(rows)
            and max(regrets) < 2.0 and sum(regrets) / len(regrets) < 1.0
        ),
        "heuristic_unmeasured": sorted(
            row["workload"] for row in rows
            if row.get("heuristic_ms") is None
        ),
        "analytic_default_unmeasured": sorted(
            row["workload"] for row in rows
            if row.get("analytic_default_ms") is None
        ),
    }
    payload = {"summary": summary, "rows": rows}
    write_json(pathlib.Path(out_dir) / "validation.json", payload)
    print(json.dumps(summary, indent=2))
    for row in rows:
        print(
            f"{row['workload']:34s}"
            f" best={row.get('best_ms')}"
            f" {row.get('best_config')}"
            f" heur={row.get('heuristic_ms')}"
            f" {row.get('heuristic_config')}"
            f" regret={row.get('heuristic_regret_pct')}"
            f" default_regret={row.get('analytic_default_regret_pct')}"
        )
    return payload


def validation_key(workload, block_kv, items):
    """The JSONL key of a validation workload's (block, items) cell."""
    return cell_key(cell(
        workload.shape, workload.batch, workload.mean_len, workload.page,
        block_kv, items, [], pattern=workload.pattern,
        table_pages=workload.table_pages,
    ))


def cell_key_from_record(record):
    extra = ""
    if record.get("pattern", "uniform") != "uniform":
        extra += f"-{record['pattern']}"
    if record.get("table_pages"):
        extra += f"-t{record['table_pages']}"
    if record.get("rep"):
        extra += f"-r{record['rep']}"
    return (
        f"hq{record['heads']}-hk{record['heads_k']}-d{record['head_dim']}"
        f"-b{record['batch']}-l{record['length']}-p{record['page']}"
        f"-B{record['block']}-C{record['compute']}-S{record['stages']}"
        f"-I{record['items']}{extra}"
    )


def load_constants(path):
    payload = json.loads(pathlib.Path(path).read_text())
    fitted = payload.get("constants", payload)
    defaults = KvcacheDecodeCostConstants(
        a=fitted["a"], c_step=fitted["c_step"], c_call=fitted["c_call"]
    )
    return dataclasses.replace(
        defaults,
        max_block_kv=fitted.get("max_block_kv", defaults.max_block_kv),
        smem_budget_fraction=fitted.get(
            "smem_budget_fraction", defaults.smem_budget_fraction
        ),
        vmem_fraction=fitted.get("vmem_fraction", defaults.vmem_fraction),
        calibrated_on=fitted.get("calibrated_on", ""),
    )


def cliff_analysis(records):
    """SMEM fraction against the measured slow regime, one row per cell."""
    cliff = [
        record for record in records
        if any("cliff" in tag for tag in record.get("tags", ()))
    ]
    groups = {}
    for record in cliff:
        key = (
            record["heads"], record["batch"], record["page"],
            record["capacity"],
        )
        groups.setdefault(key, []).append(record)
    # A within-capacity group can be uniformly slow (all blocks over the
    # cliff), so classify against the fastest measured cell for the same
    # (heads, batch, page, block) across all capacities. That baseline is the
    # low-SMEM cell, which is always in the fast regime.
    baselines = {}
    for (heads, batch, page, capacity), cells in groups.items():
        for c in cells:
            if c.get("status") != "ok":
                continue
            key = (heads, batch, page, c["block"])
            baselines[key] = min(
                baselines.get(key, float("inf")), c["median_ms"]
            )
    rows = []
    for (heads, batch, page, capacity), cells in sorted(groups.items()):
        ok = [c for c in cells if c.get("status") == "ok"]
        best = min((c["median_ms"] for c in ok), default=None)
        for c in sorted(cells, key=lambda c: c.get("smem_bytes", 0)):
            fraction = c.get("smem_fraction")
            baseline = baselines.get((heads, batch, page, c["block"]))
            rows.append({
                "heads": heads, "batch": batch, "page": page,
                "capacity": capacity, "block": c["block"],
                "items": c["items"], "status": c.get("status"),
                "smem_bytes": c.get("smem_bytes"),
                "smem_fraction": fraction,
                "median_ms": c.get("median_ms"),
                "ratio_to_group_best": (
                    None if not ok or c.get("status") != "ok"
                    else c["median_ms"] / best
                ),
                "baseline_ms_same_block": baseline,
                "ratio_to_baseline": (
                    None if baseline is None or c.get("status") != "ok"
                    else c["median_ms"] / baseline
                ),
            })
    fast = [
        row["smem_fraction"] for row in rows
        if row["status"] == "ok"
        and row["ratio_to_baseline"] is not None
        and row["ratio_to_baseline"] < 1.05
    ]
    slow = [
        row["smem_fraction"] for row in rows
        if row["status"] == "ok"
        and row["ratio_to_baseline"] is not None
        and row["ratio_to_baseline"] > 1.10
    ]
    failed = [
        row for row in rows if row["status"] in ("run_error", "skipped_vmem")
    ]
    # The risk case (page 128, capacity 131072, batch 64) at its real length:
    # one fixed-length series across blocks, which pins the boundary between
    # the fast block 2048/1920 and the slow 1792 and below. These cells come
    # from the fit grid, not the cliff grid, so they are collected separately.
    risk = [
        record for record in records
        if record.get("status") == "ok"
        and record.get("page") == 128
        and record.get("batch") == 64
        and record.get("capacity") == 131072
        and record.get("length") == 131072
        and record.get("block", 0) >= 1408
    ]
    risk_groups = {}
    for record in risk:
        key = (record["heads"], record["heads_k"], record["head_dim"])
        risk_groups.setdefault(key, []).append(record)
    risk_series = []
    for (heads, heads_k, head_dim), cells in sorted(risk_groups.items()):
        best = min(c["median_ms"] for c in cells)
        for c in sorted(cells, key=lambda c: c["smem_fraction"]):
            risk_series.append({
                "shape": f"{heads}:{heads_k}:{head_dim}",
                "block": c["block"], "items": c["items"],
                "smem_bytes": c.get("smem_bytes"),
                "smem_fraction": c.get("smem_fraction"),
                "median_ms": c["median_ms"],
                "ratio_to_series_best": c["median_ms"] / best,
            })
    return {
        "rows": rows,
        "fast_max_fraction": max(fast) if fast else None,
        "slow_min_fraction": min(slow) if slow else None,
        "failed": failed,
        "risk_series": risk_series,
    }


def default_comparison(records):
    """The analytic default's regret on the measured fit groups."""
    groups = {}
    for record in records:
        if record.get("status") != "ok":
            continue
        if any("cliff" in tag for tag in record.get("tags", ())):
            continue
        key = (
            record["heads"], record["heads_k"], record["head_dim"],
            record["page"], record["batch"], record["length"],
        )
        groups.setdefault(key, []).append(record)
    rows = []
    for key, cells in sorted(groups.items()):
        heads, heads_k, head_dim, page, batch, _ = key
        capacity = cells[0]["capacity"]
        default = dispatch.default_packed_config(
            num_query_heads=heads, num_kv_heads=heads_k, head_dim=head_dim,
            capacity=capacity, kv_itemsize=2, batch=batch, page_size=page,
            device_name=DEVICE_NAME,
        )
        if default is None:
            continue
        block, items = default[0], default[3]
        match = [
            c for c in cells if c["block"] == block and c["items"] == items
        ]
        if not match:
            rows.append({
                "shape": f"{heads}:{heads_k}:{head_dim}", "page": page,
                "capacity": capacity, "batch": batch,
                "default": [block, items], "status": "config_not_measured",
            })
            continue
        best = min(c["median_ms"] for c in cells)
        rows.append({
            "shape": f"{heads}:{heads_k}:{head_dim}", "page": page,
            "capacity": capacity, "batch": batch,
            "default": [block, items],
            "default_ms": match[0]["median_ms"],
            "group_best_ms": best,
            "regret_pct": 100.0 * (match[0]["median_ms"] / best - 1.0),
            "default_smem_fraction": match[0].get("smem_fraction"),
            "status": "ok",
        })
    measured = [row["regret_pct"] for row in rows if "regret_pct" in row]
    return {
        "rows": rows,
        "n": len(measured),
        "mean_regret_pct": sum(measured) / len(measured) if measured else None,
        "max_regret_pct": max(measured) if measured else None,
        "unmeasured": [
            row for row in rows if row["status"] != "ok"
        ],
    }


def fit_mode(out_dir, *, smem_max=SMEM_BUDGET_FRACTION,
             smem_budget=SMEM_BUDGET_FRACTION):
    path = pathlib.Path(out_dir) / "measurements.jsonl"
    records = list(read_jsonl(path).values())
    sweep = [
        record for record in records
        if any(("fit" in tag) or ("batch-sweep" in tag)
               or ("cliff" in tag) for tag in record.get("tags", ()))
        and record.get("status") == "ok"
    ]
    constants, metrics = fit_constants(sweep, smem_max=smem_max)
    constants = dataclasses.replace(
        constants,
        smem_budget_fraction=smem_budget,
        calibrated_on=(
            "TPU v6e bf16, packed paged merged-cache decode, 2026-11-22"
        ),
    )
    metrics["constants"] = dataclasses.asdict(constants)
    # Residual groups from the same fitted model.
    used = [
        record for record in sweep
        if record.get("items", 0) >= 2 and record.get("batch", 0) >= 2
        and record.get("smem_bytes", 0) <= smem_max * SMEM_LIMIT_BYTES
        and not any("cliff" in tag for tag in record.get("tags", ()))
    ]
    predictions = [
        constants.c_call
        + constants.a * record["heads_k"] * record["head_dim"]
        * record["load_tokens"]
        + constants.c_step * record["steps"]
        for record in used
    ]
    metrics["by_page"] = metrics_by(used, predictions, "page")
    metrics["by_shape"] = metrics_by(
        used, predictions,
        "heads",
    )
    metrics["by_block_class"] = {}
    for low, high in ((128, 384), (512, 768), (896, 1280), (1408, 2048)):
        pairs = [
            (record, prediction)
            for record, prediction in zip(used, predictions)
            if low <= record["block"] <= high
        ]
        if pairs:
            relative = [
                abs(prediction - record["median_ms"]) / record["median_ms"]
                for record, prediction in pairs
            ]
            bias = [
                (prediction - record["median_ms"]) / record["median_ms"]
                for record, prediction in pairs
            ]
            metrics["by_block_class"][f"{low}-{high}"] = {
                "n": len(pairs),
                "mape_pct": 100.0 * sum(relative) / len(relative),
                "bias_pct": 100.0 * sum(bias) / len(bias),
            }
    metrics["cliff"] = cliff_analysis(records)
    metrics["analytic_default"] = default_comparison(records)
    write_json(pathlib.Path(out_dir) / "fit.json", metrics)
    print(json.dumps(
        {k: v for k, v in metrics.items()
         if k not in (
             "excluded_slow_or_unpacked", "cliff", "analytic_default"
         )}, indent=2
    ))
    default = metrics["analytic_default"]
    print(
        f"analytic default on fit groups: n={default['n']}"
        f" mean_regret={default['mean_regret_pct']}"
        f" max_regret={default['max_regret_pct']}"
        f" unmeasured={len(default['unmeasured'])}"
    )
    cliff = metrics["cliff"]
    print(
        "cliff: fast_max_fraction="
        f"{cliff['fast_max_fraction']} slow_min_fraction="
        f"{cliff['slow_min_fraction']} failed={len(cliff['failed'])}"
    )
    for row in cliff["rows"]:
        print(
            f"p{row['page']} b{row['batch']} cap{row['capacity']}"
            f" B{row['block']} {row['status']}"
            f" smem={row['smem_fraction']}"
            f" ratio={row['ratio_to_group_best']}"
        )
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        default="plan",
        choices=("plan", "preflight", "sweep", "validate", "fit", "report"),
    )
    parser.add_argument(
        "--out", type=pathlib.Path,
        default=pathlib.Path(
            "benchmarks/softmax_attention/results/kvcache_calibration"
        ),
    )
    parser.add_argument("--constants", type=pathlib.Path, default=None,
                        help="fit.json for validate/report.")
    parser.add_argument("--smem-max", type=float, default=SMEM_BUDGET_FRACTION,
                        help="fit only cells at or below this SMEM fraction.")
    parser.add_argument("--smem-budget", type=float,
                        default=SMEM_BUDGET_FRACTION,
                        help="the heuristic's measured SMEM budget fraction.")
    parser.add_argument("--max-cells", type=int, default=None)
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.mode == "plan":
        plan = {
            "fit": [dict(c, key=cell_key(c)) for c in fit_cells()],
            "cliff": [dict(c, key=cell_key(c)) for c in cliff_cells()],
            "batch": [dict(c, key=cell_key(c)) for c in batch_cells()],
            "noise": [dict(c, key=cell_key(c)) for c in noise_cells()],
        }
        write_json(args.out / "plan.json", plan)
        print({name: len(cells) for name, cells in plan.items()})
        for workload in VALIDATION_WORKLOADS:
            cells = validation_cells(workload)
            own_pages, cache_bytes = check_workload(workload)
            print(f"{workload.name}: {len(cells)} oracle cells,"
                  f" capacity {workload_capacity(workload)},"
                  f" {own_pages} own pages,"
                  f" cache {cache_bytes / 2**30:.1f}GiB")
        return
    if args.mode == "preflight":
        preflight(args.out)
        return
    if args.mode == "sweep":
        # Noise first: the repeatability check should gate the long sweep.
        cells = noise_cells() + fit_cells() + cliff_cells() + batch_cells()
        measure_plan(
            cells, args.out, retry_errors=args.retry_errors,
            max_cells=args.max_cells, max_seconds=args.max_seconds,
        )
        return
    if args.mode == "validate":
        if args.constants is None:
            parser.error("--constants is required for validate")
        constants = load_constants(args.constants)
        cells = []
        for workload in VALIDATION_WORKLOADS:
            cells.extend(validation_cells(workload, constants))
        measure_plan(
            cells, args.out, retry_errors=args.retry_errors,
            max_cells=args.max_cells, max_seconds=args.max_seconds,
        )
        return
    if args.mode == "fit":
        fit_mode(
            args.out, smem_max=args.smem_max,
            smem_budget=args.smem_budget,
        )
        return
    if args.mode == "report":
        if args.constants is None:
            parser.error("--constants is required for report")
        report(args.out, load_constants(args.constants))
        return
    raise ValueError(args.mode)


if __name__ == "__main__":
    sys.exit(main())
