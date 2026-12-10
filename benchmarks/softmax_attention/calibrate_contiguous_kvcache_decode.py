#!/usr/bin/env python3
"""Legacy contiguous K/V-pair screening harness (superseded).

The screening, analysis and fit modes below predate the 2026-12-02 redesign;
their three-term model and the "largest block per compute block" lattice were
falsified by the H2-H8 held-out (see docs/contiguous_kvcache_heuristic_design.md
and operators.md). The v2 driver,
benchmarks/softmax_attention/calibrate_contiguous_kvcache_decode_v2.py, owns
the fit, freeze and score path and reuses only this module's Cell/Config,
Harness and workload helpers. Do not run this script's analyze/fit modes
against the redesigned constants.

Calibrate the contiguous K/V-pair decode block heuristic.

The target call is flywheel's contiguous single-token KV-cache decode
(flash_attn_with_kvcache with merged_cache=False and block_table=None), bf16
KV on TPU v6e. Every measurement pins one (block_kv, block_kv_compute,
num_kv_stages) config by calling flash_attn_kvcache_pallas directly, with a
fresh jax.jit per cell and the timing protocol of benchmarks/common/timing.py.
One JSON line per measured cell makes a killed run resumable.

The production heuristic is
flywheel_tpu/softmax_attention/kvcache_decode_calibration.py; this script
produces the measurements that fill its CONTIGUOUS_CALIBRATION table.

The model, in milliseconds around one jitted call:

    cost(B, C) = c_item * E[items] + c_fragment * E[fragments]
                 + c_compute_row * H_q * d * C * E[fragments]

A row's items are ceil(T / B) and its compute fragments ceil(T / C); C
divides B divides the capacity, so the kernel computes C * ceil(T / C)
rows exactly. The staged cache load and the dispatch floor are the same for
every candidate of a build, so they cancel in a ranking and the model is a
selection cost, not a wall-time prediction.

The screening prunes the lattice structurally before the fit:
  * num_kv_stages = 2: a third stage never won in the screening (its median
    time ratio to the two-stage config was 1.018), and the four-stage config
    was slower or over the VMEM limit;
  * block_kv = min(capacity, 2048): larger blocks were 10-47% slower at
    T <= capacity / 4 and only tied at T = capacity;
  * capacity is a multiple of 2048, so the largest legal block is the same
    for every compute block and the item count is constant within a cell.
    The item coefficient is then structurally zero and is not fitted;
  * batch 1 and num_kv_heads = 1 stay outside the measured domain: their
    measured time is a dispatch-floor plateau with a different B optimum.

The SMEM budget is measured on the contiguous schedule (a cliff sweep at one
config), not inherited from the packed paged schedule. Within the production
lattice (block 2048) no candidate comes near it, but the budget still gates
the fallback path.

Modes:
  analyze   host; print the screening table, floor classification, stage
            ratios, reduced lattice, fit design and coefficients.
  plan      host; write the held-out cells, seeds and workload counts.
  preflight TPU; check the exact VMEM/SMEM/validator helpers for every
            planned config and measure one repeat cell.
  sweep     TPU; measure a screening lattice at fixed lengths (JSONL
            checkpointed).
  validate  TPU; measure the held-out plan entries, then the best seed's
            unmeasured neighbors (JSONL checkpointed).
  fit       host; fit the constants and the SMEM cliff, write fit.json.
  report    host; score the heuristic against the measured best per workload
            and write validation.json.

Usage on the TPU:
  cd ~/flywheel-kvcache-contig && PYTHONPATH=. ~/venv-flywheel-tpu/bin/python \
      benchmarks/softmax_attention/calibrate_contiguous_kvcache_decode.py \
      --mode plan --constants fit.json
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import hashlib
import json
import math
import pathlib
import statistics
import sys
import time
from collections import defaultdict

from benchmarks.common.lengths import pattern_weights, split_budget
from flywheel_tpu.softmax_attention import dispatch
from flywheel_tpu.softmax_attention.kernels.decode import (
    kvcache_config_vmem_bytes,
    kvcache_smem_bytes,
    validate_kvcache_config,
)
from flywheel_tpu.softmax_attention.kvcache_decode_calibration import (
    CONTIGUOUS_MAX_BLOCK_KV,
    CONTIGUOUS_SMEM_BUDGET_FRACTION,
    NUM_KV_STAGES,
    SMEM_LIMIT_BYTES,
    WORKLOAD_PRIOR,
    ContiguousKvcacheCostConstants,
    contiguous_candidate_configs,
    contiguous_config_cost,
    contiguous_in_measured_domain,
)

DTYPE_NAME = "bfloat16"
ITEMSIZE = 2
STAGES = NUM_KV_STAGES
CLIFF_TOLERANCE = 1.10
HBM_CACHE_BUDGET_BYTES = 12 * 1024**3

# Held-out cells: shape, batch, capacity. MHA unless heads_k differs. H1-H9
# are inside the measured domain; C1 is the batch-1 control on which the
# chooser declines (batch < 2) and the tuned table applies. H6's batch is 16,
# not 128: both caches of a 128-row 32768-token cell are 34 GiB, past the
# chip's HBM.
HELDOUT_CELLS = (
    ("H1", 2, 2, 128, 32, 2048),
    ("H2", 4, 4, 256, 8, 4096),
    ("H3", 8, 8, 128, 32, 2048),
    ("H4", 16, 16, 256, 8, 2048),
    ("H5", 2, 2, 256, 512, 2048),
    ("H6", 8, 8, 256, 16, 32768),
    ("H7", 16, 4, 256, 8, 8192),
    ("H8", 4, 4, 128, 64, 4096),
    ("H9", 16, 16, 128, 128, 2048),
    ("C1", 4, 4, 128, 1, 2048),
)

# Screening shapes for a fresh-chip sweep. The screening JSONL used for the
# fit came from these shapes; the fit reads that JSONL, not this list.
SCREEN_CELLS = (
    ("S1", 4, 4, 128, 8, 2048),
    ("S2", 4, 4, 128, 8, 8192),
    ("S3", 8, 8, 256, 8, 2048),
    ("S4", 4, 4, 128, 8, 32768),
    ("S5", 32, 4, 128, 8, 2048),
    ("S6", 8, 8, 256, 1, 2048),
)

# (pattern, scale) workload cases. The pattern cases split a token budget of
# batch * mean across the batch; the prior case is one vector at the cell's
# own prior quantiles.
SCALES = ("quarter", "half")
SCALE_DIVISOR = {"quarter": 4, "half": 2}
CASES = tuple(
    (pattern, scale)
    for pattern in ("uniform", "spiky", "longtail", "pareto")
    for scale in SCALES
) + (("prior", "cap"),)


@dataclasses.dataclass(frozen=True)
class Cell:
    """One measured shape cell."""

    name: str
    heads: int
    heads_k: int
    head_dim: int
    batch: int
    capacity: int

    @property
    def shape(self) -> tuple[int, int, int, int, int]:
        return (
            self.heads,
            self.heads_k,
            self.head_dim,
            self.batch,
            self.capacity,
        )

    def cache_bytes(self) -> int:
        return (
            2
            * self.batch
            * self.capacity
            * self.heads_k
            * self.head_dim
            * ITEMSIZE
        )


@dataclasses.dataclass(frozen=True)
class Config:
    """One contiguous kernel config."""

    block: int
    compute: int
    stages: int = STAGES

    @property
    def key(self) -> tuple[int, int, int]:
        return (self.block, self.compute, self.stages)


def cells_from_spec(spec) -> tuple[Cell, ...]:
    return tuple(Cell(*item) for item in spec)


# --------------------------------------------------------------------------
# Lattice, seeds and workload vectors
# --------------------------------------------------------------------------


def lattice(
    cell: Cell, constants: ContiguousKvcacheCostConstants
) -> tuple[Config, ...]:
    """The measured lattice: each VMEM-legal compute block at its largest
    legal block."""
    return tuple(
        Config(block, compute, STAGES)
        for block, compute in contiguous_candidate_configs(
            batch=cell.batch,
            capacity=cell.capacity,
            num_query_heads=cell.heads,
            num_kv_heads=cell.heads_k,
            head_dim=cell.head_dim,
            kv_itemsize=ITEMSIZE,
            constants=constants,
        )
    )


@functools.lru_cache(maxsize=64)
def legal_pairs(
    shape: tuple[int, int, int, int, int], max_block: int, vmem_fraction: float
) -> frozenset[tuple[int, int]]:
    """The VMEM-legal lattice of a raw shape tuple."""
    heads, heads_k, head_dim, batch, capacity = shape
    constants = ContiguousKvcacheCostConstants(
        c_item=0.0,
        c_fragment=0.0,
        c_compute_row=0.0,
        max_block_kv=max_block,
        vmem_fraction=vmem_fraction,
    )
    return frozenset(
        contiguous_candidate_configs(
            batch=batch,
            capacity=capacity,
            num_query_heads=heads,
            num_kv_heads=heads_k,
            head_dim=head_dim,
            kv_itemsize=ITEMSIZE,
            constants=constants,
        )
    )


def table_config(cell: Cell) -> Config | None:
    """The tuned table's contiguous entry, or None."""
    key = dispatch.kvcache_config_key(
        dtype=DTYPE_NAME,
        num_query_heads=cell.heads,
        num_kv_heads=cell.heads_k,
        head_dim=cell.head_dim,
        capacity=cell.capacity,
        batch=cell.batch,
        append=True,
        sliding_window=None,
        return_lse=False,
    )
    table = json.loads(
        dispatch.TUNED_CONFIGS_PATH.read_text(encoding="utf-8")
    ).get("TPU v6", {})
    entry = table.get(key)
    return None if entry is None else Config(*entry)


def heuristic_config(
    cell: Cell, constants: ContiguousKvcacheCostConstants
) -> Config:
    """The production chooser's pick on this cell."""
    scored = []
    for config in lattice(cell, constants):
        score = contiguous_config_cost(
            config.block,
            config.compute,
            batch=cell.batch,
            capacity=cell.capacity,
            num_query_heads=cell.heads,
            head_dim=cell.head_dim,
            constants=constants,
        )
        scored.append((score, -config.block, -config.compute, config))
    if not scored:
        raise ValueError(f"{cell.name}: no legal candidates")
    return min(scored)[3]


def default_config(cell: Cell) -> Config:
    """The analytic default."""
    block, compute, stages = dispatch.default_kvcache_config(
        capacity=cell.capacity,
        page_size=None,
        head_dim=cell.head_dim,
        num_kv_heads=cell.heads_k,
    )
    return Config(block, compute, stages)


def project(
    cell: Cell, config: Config, constants: ContiguousKvcacheCostConstants
) -> Config | None:
    """A config's measured-lattice seat: its compute block at the largest
    legal block."""
    for pair in lattice(cell, constants):
        if pair.compute == config.compute:
            return pair
    return None


def seeds(
    cell: Cell, constants: ContiguousKvcacheCostConstants
) -> list[tuple[str, Config]]:
    """The coordinate-descent seeds, deduplicated, projected to the lattice."""
    wanted = (
        ("table", table_config(cell)),
        ("heuristic", heuristic_config(cell, constants)),
        ("default", default_config(cell)),
    )
    result = []
    for tag, config in wanted:
        if config is None:
            continue
        seat = project(cell, config, constants)
        if seat is not None and all(seat.key != seen.key for _, seen in result):
            result.append((tag, seat))
    return result


def neighbors(
    cell: Cell,
    chosen: Config,
    constants: ContiguousKvcacheCostConstants,
    measured: set[tuple[int, int, int]],
) -> list[Config]:
    """The chosen config's unmeasured lattice neighbors, nearer first."""
    pool = [
        config
        for config in lattice(cell, constants)
        if config.key not in measured and config.key != chosen.key
    ]
    return sorted(
        pool,
        key=lambda config: (
            abs(math.log2(config.compute / chosen.compute)),
            abs(config.compute - chosen.compute),
            -config.compute,
        ),
    )


def pass2_seed(
    records: dict[tuple[int, int, int], list[dict]],
    lattice_keys: set[tuple[int, int, int]],
) -> Config | None:
    """The lattice config with the lowest mean time over the measured cases."""
    times = {
        key: [record["median_ms"] for record in group]
        for key, group in records.items()
        if key in lattice_keys
    }
    if not times:
        return None
    return Config(*min(times, key=lambda key: statistics.mean(times[key])))


def plan_entries(
    cell: Cell, constants: ContiguousKvcacheCostConstants
) -> list[tuple[str, Config]]:
    """Seeds plus enough neighbors to reach three, plus the raw table entry.

    The raw table entry keeps its measured stages and is added only when those
    differ from the pruned build, so it is a comparator that can falsify the
    stage pruning; it is never an oracle candidate.
    """
    entries = seeds(cell, constants)
    if contiguous_in_measured_domain(
        batch=cell.batch,
        capacity=cell.capacity,
        num_query_heads=cell.heads,
        num_kv_heads=cell.heads_k,
        head_dim=cell.head_dim,
    ):
        have = {config.key for _, config in entries}
        chosen = heuristic_config(cell, constants)
        for config in neighbors(cell, chosen, constants, have):
            if len(entries) >= 3:
                break
            entries.append(("neighbor", config))
            have.add(config.key)
    raw = table_config(cell)
    if (
        raw is not None
        and raw.stages != STAGES
        and all(raw.key != config.key for _, config in entries)
    ):
        entries.append(("table_raw", raw))
    return entries


def workload_lengths(cell: Cell, pattern: str, scale: str) -> tuple[int, ...]:
    """One workload's per-row total lengths, clipped to the capacity."""
    if pattern == "prior":
        return prior_lengths(cell)
    mean = max(1, cell.capacity // SCALE_DIVISOR[scale])
    weights = pattern_weights(pattern, cell.batch)
    lengths = split_budget(weights, cell.batch * mean)
    return tuple(min(max(length, 1), cell.capacity) for length in lengths)


def prior_lengths(cell: Cell) -> tuple[int, ...]:
    """The batch's prior quantiles at the cell's capacity.

    Each component contributes its 128 quantiles with their traffic share;
    the batch takes evenly spaced quantiles of that weighted sample. The
    appended token is added here, as the chooser's feature helper does.
    """
    draws = []
    for base in WORKLOAD_PRIOR:
        for component in base.components:
            share = base.weight * component.weight / 128.0
            for length in component.quantiles(
                capacity=cell.capacity, count=128
            ):
                draws.append((length, share))
    draws.sort()
    total = math.fsum(share for _, share in draws)
    lengths = []
    cursor = 0
    cumulative = draws[0][1]
    for index in range(cell.batch):
        target = (index + 0.5) / cell.batch * total
        while cursor < len(draws) - 1 and cumulative < target:
            cursor += 1
            cumulative += draws[cursor][1]
        lengths.append(int(round(draws[cursor][0])) + 1)
    return tuple(min(max(length, 1), cell.capacity) for length in lengths)


def workload_id(pattern: str, scale: str) -> str:
    return f"{pattern}@{scale}"


def workload_summary(lengths: tuple[int, ...]) -> dict:
    digest = hashlib.sha256(
        ",".join(str(length) for length in lengths).encode()
    ).hexdigest()[:16]
    return {
        "min": min(lengths),
        "max": max(lengths),
        "mean": round(statistics.mean(lengths), 2),
        "median": statistics.median(lengths),
        "digest": digest,
    }


def record_key(
    cell: Cell,
    config: Config,
    pattern: str,
    scale: str,
    length: int | None = None,
) -> str:
    tail = f"|T{length}" if length is not None else ""
    return (
        f"{cell.name}|{workload_id(pattern, scale)}"
        f"|{config.block}:{config.compute}:{config.stages}{tail}"
    )


# --------------------------------------------------------------------------
# Measurement harness (TPU)
# --------------------------------------------------------------------------


def stateful_step(compiled, ops, box):
    """One timing step that leaves the donated buffers in box["state"]."""

    def step(state):
        out, new_state = compiled(*state, *ops)
        box["state"] = new_state
        return out, new_state

    return step


class Harness:
    """Fresh contiguous kernel builds, one per (cell, config)."""

    def draw(self, shape, seed):
        import jax
        import jax.numpy as jnp

        key = jax.random.key(seed)
        return jax.device_put(
            jax.random.normal(key, shape, jnp.float32).astype(
                jnp.dtype(DTYPE_NAME)
            )
        )

    def build(self, cell: Cell, config: Config):
        """(compiled, state, operand_fn) for one cell and config."""
        import jax
        import jax.numpy as jnp

        from flywheel_tpu.softmax_attention.kernels.decode import (
            flash_attn_kvcache_pallas,
        )
        from flywheel_tpu.softmax_attention.variant import (
            Variant,
            fused_q_scale,
        )

        k_cache = self.draw(
            (cell.batch, cell.capacity, cell.heads_k, cell.head_dim), 1
        )
        v_cache = self.draw(
            (cell.batch, cell.capacity, cell.heads_k, cell.head_dim), 2
        )
        q = self.draw((cell.batch, cell.heads, cell.head_dim), 3)
        k_new = self.draw((cell.batch, cell.heads_k, cell.head_dim), 4)
        v_new = self.draw((cell.batch, cell.heads_k, cell.head_dim), 5)
        cache_batch_idx = jnp.arange(cell.batch, dtype=jnp.int32)
        variant = Variant(
            softmax_scale=float(1.0 / math.sqrt(cell.head_dim)),
            causal=True,
            window_size=(-1, -1),
            has_kv_scales=True,
        )
        scale = fused_q_scale(1.0 / math.sqrt(cell.head_dim), 0.0)
        q_scaled = (q.astype(jnp.float32) * scale).astype(q.dtype)
        kernel_config = (config.block, config.compute, config.stages, 1)

        def call(
            k_cache,
            v_cache,
            q_scaled,
            k_new,
            v_new,
            cache_seqlens,
            cache_batch_idx,
        ):
            out, k_out, v_out = flash_attn_kvcache_pallas(
                q_scaled,
                k_cache,
                v_cache,
                k_new,
                v_new,
                cache_seqlens,
                cache_batch_idx,
                has_new=True,
                variant=variant,
                interpret=False,
                kv_config=kernel_config,
                block_table=None,
                num_active=jnp.full((1,), cell.batch, jnp.int32),
                merged_cache=False,
                nheads_k=None,
                v_scale=jnp.float32(1.0),
                sinks=None,
            )
            return out, (k_out, v_out)

        jit_fn = jax.jit(call, donate_argnums=(0, 1))
        state = (k_cache, v_cache)

        def operands(lengths):
            return (
                q_scaled,
                k_new,
                v_new,
                jnp.asarray(lengths, jnp.int32) - 1,
                cache_batch_idx,
            )

        return jit_fn, state, operands

    def measure(
        self, cell: Cell, config: Config, lengths_by_case
    ) -> list[dict]:
        """Time one build on every (pattern, scale) workload."""
        import jax

        from benchmarks.common.timing import time_call

        jax.clear_caches()
        records = []
        start = time.perf_counter()
        try:
            jit_fn, state, operands = self.build(cell, config)
            first = lengths_by_case[0][2]
            compiled = jit_fn.lower(*state, *operands(first)).compile()
            compile_s = time.perf_counter() - start
            after = state
            for pattern, scale, lengths in lengths_by_case:
                record = self.record(cell, config, pattern, scale, lengths)
                record["compile_s"] = compile_s
                ops = operands(lengths)
                out = compiled(*after, *ops)
                jax.block_until_ready(out)
                carry = {}
                step = stateful_step(compiled, ops, carry)
                timing, _ = time_call(step, out[1])
                after = carry["state"]
                record.update(
                    status="ok",
                    median_ms=timing["median_ms"],
                    samples_ms=timing["samples_ms"],
                    iters=timing["iters"],
                )
                records.append(record)
        except Exception as error:  # pylint: disable=broad-except
            message = f"{type(error).__name__}: {error}"[:500]
            for pattern, scale, lengths in lengths_by_case:
                record = self.record(cell, config, pattern, scale, lengths)
                record.update(status="error", error=message)
                records.append(record)
        finally:
            jax.clear_caches()
        return records

    @staticmethod
    def record(
        cell: Cell, config: Config, pattern: str, scale: str, lengths
    ) -> dict:
        return {
            "schedule": "contiguous",
            "cell": cell.name,
            "hq": cell.heads,
            "hk": cell.heads_k,
            "head_dim": cell.head_dim,
            "batch": cell.batch,
            "capacity": cell.capacity,
            "config": list(config.key),
            "pattern": pattern,
            "scale": scale,
            "workload": workload_id(pattern, scale),
            "lengths": workload_summary(tuple(lengths)),
            "key": record_key(cell, config, pattern, scale),
        }


# --------------------------------------------------------------------------
# JSONL I/O
# --------------------------------------------------------------------------


def fallback_key(record: dict) -> str:
    """A stable key for records written before keys were stamped."""
    if "cell" in record:
        cell = record["cell"]
    else:
        cell = (
            f"h{record.get('hq')}k{record.get('hk')}"
            f"d{record.get('d', record.get('head_dim'))}"
            f"b{record.get('batch')}s{record.get('capacity')}"
        )
    config = record.get("config")
    if config is None:
        return f"{cell}|floor"
    tail = ""
    if "length" in record:
        tail += f"|T{record['length']}"
    if "workload" in record:
        tail += f"|{record['workload']}"
    return f"{cell}|{'-'.join(map(str, config))}{tail}"


def read_jsonl(path: pathlib.Path) -> dict[str, dict]:
    records = {}
    if not path.exists():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        records[record.get("key") or fallback_key(record)] = record
    return records


def write_json(path: pathlib.Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _json_default(value):
    return value.item() if hasattr(value, "item") else value


def append_jsonl(path: pathlib.Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as sink:
        sink.write(json.dumps(record) + "\n")
        sink.flush()


# --------------------------------------------------------------------------
# Measurement modes
# --------------------------------------------------------------------------


def cases_for(cell: Cell) -> list[tuple[str, str, tuple[int, ...]]]:
    return [
        (pattern, scale, workload_lengths(cell, pattern, scale))
        for pattern, scale in CASES
    ]


def measure(
    mode: str,
    cell_specs,
    out: pathlib.Path,
    constants: ContiguousKvcacheCostConstants,
    max_seconds: float | None,
    max_compiles: int,
    lengths_for=None,
) -> None:
    """Measure a plan, JSONL checkpointed, with an optional second pass.

    sweep takes each screening cell's lattice at fixed lengths; validate
    takes each cell's plan entries and the workload vectors, then one
    coordinate-descent pass over the best measured lattice config, by mean
    time over the cell's workload cases.
    """
    path = out / f"{mode}.jsonl"
    done = read_jsonl(path)
    cells = cells_from_spec(cell_specs)
    harness = Harness()
    started = time.perf_counter()
    compiles = len({
        (record.get("cell"), tuple(record["config"]))
        for record in done.values()
        if "config" in record
    })

    def can_measure() -> bool:
        if max_seconds is not None and (
            time.perf_counter() - started >= max_seconds
        ):
            print("time budget reached", flush=True)
            return False
        if compiles >= max_compiles:
            print("compile budget reached", flush=True)
            return False
        return True

    def one(cell: Cell, config: Config, cell_cases) -> bool:
        nonlocal compiles
        pending = []
        for pattern, scale, vector in cell_cases:
            if mode == "sweep":
                key = (
                    f"{cell.name}|T{vector}"
                    f"|{config.block}:{config.compute}:{config.stages}"
                )
            else:
                key = record_key(cell, config, pattern, scale)
            if key not in done:
                pending.append((pattern, scale, vector, key))
        if not pending:
            return True
        if not can_measure():
            return False
        records = harness.measure(
            cell, config, [(p, s, v) for p, s, v, _ in pending]
        )
        for record, (_, _, _, key) in zip(records, pending):
            record["key"] = key
            append_jsonl(path, record)
            done[key] = record
        compiles += 1
        print(
            f"{cell.name} {config.key}"
            f" status={records[0].get('status')}"
            f" times={[round(r.get('median_ms', 0.0), 4)
                        for r in records]}",
            flush=True,
        )
        return True

    if mode == "sweep":
        for cell in cells:
            cell_cases = (("fixed", "fixed", lengths_for(cell)),)
            for config in lattice(cell, constants):
                if not one(cell, config, cell_cases):
                    return
        print(f"measured {compiles} configs", flush=True)
        return
    print("pass 1: plan entries", flush=True)
    for cell in cells:
        cell_cases = cases_for(cell)
        for _, config in plan_entries(cell, constants):
            if not one(cell, config, cell_cases):
                return
    print("pass 2: best seed's unmeasured neighbors", flush=True)
    by_cell = defaultdict(lambda: defaultdict(list))
    for record in done.values():
        if record.get("status") != "ok" or "config" not in record:
            continue
        by_cell[record.get("cell")][tuple(record["config"])].append(record)
    for cell in cells:
        records = by_cell.get(cell.name, {})
        measured = set(records)
        if len(measured) >= 5:
            continue
        lattice_keys = {config.key for config in lattice(cell, constants)}
        chosen = pass2_seed(records, lattice_keys)
        if chosen is None:
            continue
        for config in neighbors(cell, chosen, constants, measured):
            if len(measured) >= 5:
                break
            if not one(cell, config, cases_for(cell)):
                return
            if any(
                record.get("status") == "ok"
                and record.get("cell") == cell.name
                and tuple(record.get("config", ())) == config.key
                for record in done.values()
            ):
                measured.add(config.key)
    print(f"measured {compiles} configs", flush=True)


# --------------------------------------------------------------------------
# Analysis and fit (host)
# --------------------------------------------------------------------------


def feature_rows(records: dict[str, dict]) -> list[dict]:
    """The screening records with their model features."""
    rows = []
    for record in records.values():
        if record.get("status") != "ok" or "median_ms" not in record:
            continue
        if "config" not in record or "length" not in record:
            continue
        block, compute, stages = record["config"]
        length = int(record["length"])
        batch = record["batch"]
        heads = record["hq"]
        head_dim = record.get("head_dim", record.get("d"))
        fragments = math.ceil(length / compute)
        rows.append({
            "shape": (heads, record["hk"], head_dim, batch, record["capacity"]),
            "cell": record.get("cell", fallback_key(record)),
            "length": length,
            "time": record["median_ms"],
            "block": block,
            "compute": compute,
            "stages": stages,
            "batch": batch,
            "items_total": batch * math.ceil(length / block),
            "frag_total": batch * fragments,
            "compwork_total": batch * heads * head_dim * compute * fragments,
            "comprows_total": batch * heads * compute * fragments,
        })
    return rows


def resolve_floor(
    records: dict[str, dict], explicit: float | None
) -> tuple[float, str]:
    if explicit is not None:
        return explicit, "explicit"
    floors = [
        record["median_ms"]
        for record in records.values()
        if "median_ms" in record and "config" not in record
    ]
    if floors:
        return min(floors), "floor probe"
    times = [
        record["median_ms"]
        for record in records.values()
        if record.get("status") == "ok" and "median_ms" in record
    ]
    return min(times), "min observed"


def reduced_rows(
    rows: list[dict], floor_ms: float, tolerance: float
) -> list[dict]:
    """Above-floor rows that are on the pruned lattice."""
    kept = []
    for row in rows:
        if row["stages"] != STAGES:
            continue
        if row["batch"] < 2 or row["shape"][1] < 2:
            continue
        if row["time"] <= floor_ms * tolerance:
            continue
        pairs = legal_pairs(row["shape"], CONTIGUOUS_MAX_BLOCK_KV, 0.8)
        if (row["block"], row["compute"]) not in pairs:
            continue
        kept.append(row)
    return kept


def visible_groups(
    rows: list[dict], min_spread: float
) -> tuple[list[list[dict]], list[list[dict]]]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["shape"], row["length"])].append(row)
    visible, ties = [], []
    for group in groups.values():
        if len(group) < 2:
            continue
        base = min(row["time"] for row in group)
        spread = (max(row["time"] for row in group) - base) / base
        (visible if spread >= min_spread else ties).append(group)
    return visible, ties


def solve(design, target):
    import numpy as np

    matrix = np.asarray(design, float)
    values = np.asarray(target, float)
    beta, _, rank, _ = np.linalg.lstsq(matrix, values, rcond=None)
    error = matrix @ beta - values
    dof = len(values) - rank
    covariance = None
    if dof > 0:
        covariance = (float(error @ error) / dof) * np.linalg.pinv(
            matrix.T @ matrix
        )
    return beta, rank, error, covariance


def excess_fit(
    rows: list[dict], features: tuple[str, ...], label: str, min_spread: float
) -> dict | None:
    """Within-(shape, length) excess fit with the given feature columns."""
    import numpy as np

    visible, ties = visible_groups(rows, min_spread)
    design, target, group_sets = [], [], []
    for group in visible:
        means = {
            name: statistics.mean(row[name] for row in group)
            for name in features
        }
        mean_time = statistics.mean(row["time"] for row in group)
        for row in group:
            design.append([row[name] - means[name] for name in features])
            target.append(row["time"] - mean_time)
        group_sets.append(group)
    if len(design) < len(features) + 1:
        print(f"  {label}: too few visible points ({len(design)})")
        return None
    beta, rank, error, covariance = solve(design, target)
    summary = {
        "label": label,
        "features": list(features),
        "visible_groups": len(visible),
        "tie_groups": len(ties),
        "points": len(design),
        "rank": int(rank),
        "coefficients": dict(zip(features, map(float, beta))),
        "rmse_us": 1000 * float(np.sqrt((error**2).mean())),
        "max_us": 1000 * float(abs(error).max()),
    }
    if covariance is not None:
        summary["se"] = {
            name: float(math.sqrt(max(covariance[i, i], 0.0)))
            for i, name in enumerate(features)
        }
        summary["t"] = {
            name: (
                float(beta[i] / summary["se"][name])
                if summary["se"][name]
                else 0.0
            )
            for i, name in enumerate(features)
        }
    matrix = np.asarray(design, float)
    scale = np.maximum(np.abs(matrix).max(axis=0), 1e-12)
    if len(features) > 1:
        summary["condition"] = float(np.linalg.cond(matrix / scale))
        summary["correlations"] = {
            f"{features[i]}/{features[j]}": float(
                np.corrcoef((matrix / scale)[:, i], (matrix / scale)[:, j])[
                    0, 1
                ]
            )
            for i in range(len(features))
            for j in range(i + 1, len(features))
        }
    correct = 0
    for group in group_sets:
        best = min(group, key=lambda row: row["time"])
        chosen = min(
            group,
            key=lambda row: sum(
                beta[i] * row[name] for i, name in enumerate(features)
            ),
        )
        correct += chosen is best
    summary["argmin_agreement"] = f"{correct}/{len(group_sets)}"
    print(
        f"  {label}: {summary['visible_groups']} visible groups,"
        f" {summary['tie_groups']} ties, {summary['points']} points,"
        f" rank {summary['rank']}"
    )
    print(
        "    "
        + ", ".join(
            f"{name}={value:.4e}"
            for name, value in summary["coefficients"].items()
        )
    )
    if "se" in summary:
        print(
            "    "
            + ", ".join(
                f"{name}: SE {summary['se'][name]:.3e} t"
                f" {summary['t'][name]:.2f}"
                for name in features
            )
        )
    if "condition" in summary:
        print(
            f"    within-group condition {summary['condition']:.2f}"
            f"  correlations {summary['correlations']}"
        )
    print(
        f"    RMSE {summary['rmse_us']:.2f} us"
        f"  max {summary['max_us']:.2f} us"
        f"  argmin {summary['argmin_agreement']}"
    )
    return summary


def floor_analysis(rows: list[dict], floor_ms: float, tolerance: float) -> dict:
    bound = [row for row in rows if row["time"] <= floor_ms * tolerance]
    above = [row for row in rows if row["time"] > floor_ms * tolerance]
    return {
        "floor_ms": floor_ms,
        "tolerance": tolerance,
        "floor_bound": len(bound),
        "above_floor": len(above),
        "min_above_ms": min((row["time"] for row in above), default=None),
    }


def stage_ratios(rows: list[dict]) -> dict:
    groups = defaultdict(dict)
    for row in rows:
        key = (row["shape"], row["length"], row["block"], row["compute"])
        groups[key][row["stages"]] = row["time"]
    ratios = defaultdict(list)
    for by_stage in groups.values():
        if STAGES in by_stage:
            for stages, value in by_stage.items():
                if stages != STAGES:
                    ratios[f"S{stages}/S2"].append(value / by_stage[STAGES])
    return {
        label: {
            "n": len(values),
            "min": min(values),
            "median": statistics.median(values),
            "max": max(values),
        }
        for label, values in sorted(ratios.items())
    }


def cliff_analysis(records: dict[str, dict]) -> dict:
    """The contiguous SMEM cliff: the fast points and the budget."""
    points = []
    for record in records.values():
        if record.get("status") != "ok" or "median_ms" not in record:
            continue
        config = record.get("config")
        if (record.get("hq"), record.get("hk"), record.get("batch")) != (
            2,
            2,
            128,
        ):
            continue
        if (
            config is None
            or tuple(config[:2]) != (128, 128)
            or record.get("length") != 2048
        ):
            continue
        smem = kvcache_smem_bytes(
            config[0],
            1,
            batch=record["batch"],
            capacity=record["capacity"],
            page_size=None,
            append=True,
        )
        points.append({
            "capacity": record["capacity"],
            "smem_fraction": smem / SMEM_LIMIT_BYTES,
            "time_ms": record["median_ms"],
        })
    points.sort(key=lambda point: point["capacity"])
    if not points:
        return {"points": [], "budget_fraction": None, "cliff_reached": None}
    fastest = min(point["time_ms"] for point in points)
    fast = [
        point
        for point in points
        if point["time_ms"] <= CLIFF_TOLERANCE * fastest
    ]
    slow = [
        point
        for point in points
        if point["time_ms"] > CLIFF_TOLERANCE * fastest
    ]
    return {
        "points": points,
        "budget_fraction": max(point["smem_fraction"] for point in fast),
        "cliff_reached": bool(slow),
    }


def screening_table(rows: list[dict]) -> list[dict]:
    table = []
    groups = defaultdict(list)
    for row in rows:
        groups[(row["shape"], row["length"])].append(row)
    for (shape, length), group in sorted(groups.items()):
        table.append({
            "shape": list(shape),
            "length": length,
            "configs": {
                f"{row['block']}:{row['compute']}:{row['stages']}": round(
                    row["time"], 6
                )
                for row in sorted(group, key=lambda row: row["time"])
            },
        })
    return table


def load_constants(path: pathlib.Path) -> ContiguousKvcacheCostConstants:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return ContiguousKvcacheCostConstants(
        c_item=float(payload.get("c_item", 0.0)),
        c_fragment=float(payload["c_fragment"]),
        c_compute_row=float(payload["c_compute_row"]),
        max_block_kv=int(payload.get("max_block_kv", CONTIGUOUS_MAX_BLOCK_KV)),
        smem_budget_fraction=float(
            payload.get(
                "smem_budget_fraction",
                ContiguousKvcacheCostConstants.smem_budget_fraction,
            )
        ),
        calibrated_on=str(payload.get("calibrated_on", "")),
    )


def load_records(paths) -> dict[str, dict]:
    records = {}
    for path in paths:
        records.update(read_jsonl(pathlib.Path(path)))
    return records


def analyze(args) -> None:
    records = load_records(args.jsonl)
    rows = feature_rows(records)
    print(f"records {len(records)} screening-ok {len(rows)}")
    counts = defaultdict(lambda: {"configs": set(), "lengths": set()})
    for row in rows:
        counts[row["shape"]]["configs"].add(
            (row["block"], row["compute"], row["stages"])
        )
        counts[row["shape"]]["lengths"].add(row["length"])
    for shape, cell in sorted(counts.items()):
        print(
            f"  h{shape[0]}k{shape[1]}d{shape[2]} b{shape[3]}"
            f" cap{shape[4]}: {len(cell['configs'])} configs x"
            f" {len(cell['lengths'])} lengths"
        )
    floor_ms, floor_source = resolve_floor(records, args.floor_ms)
    floor = floor_analysis(rows, floor_ms, args.floor_tolerance)
    print(f"floor {floor_ms:.6f} ms ({floor_source}): {floor}")
    ratios = stage_ratios(rows)
    print(f"stage ratios {ratios}")
    reduced = reduced_rows(rows, floor_ms, args.floor_tolerance)
    print(f"reduced lattice: {len(reduced)} of {len(rows)} rows")
    fits = {}
    for label, features in (
        ("fragment + Hq*d compute work", ("frag_total", "compwork_total")),
        ("fragment + Hq compute rows", ("frag_total", "comprows_total")),
        ("fragment only", ("frag_total",)),
    ):
        result = excess_fit(reduced, features, label, args.min_spread)
        if result is not None:
            fits[label] = result
    full = excess_fit(
        [row for row in rows if row["batch"] >= 2 and row["shape"][1] >= 2],
        ("items_total", "frag_total", "compwork_total"),
        "full lattice (items confounded with block size)",
        args.min_spread,
    )
    cliff = cliff_analysis(records)
    if cliff["points"]:
        print(f"SMEM cliff {cliff}")
    write_json(
        pathlib.Path(args.out) / "analysis.json",
        {
            "floor": floor,
            "floor_source": floor_source,
            "stages": ratios,
            "reduced_rows": len(reduced),
            "fits": fits,
            "full_lattice": full,
            "cliff": cliff,
            "screening": screening_table(rows),
        },
    )


def fit(args) -> None:
    records = load_records(args.jsonl)
    rows = feature_rows(records)
    if not rows:
        raise SystemExit("no ok screening records")
    floor_ms, floor_source = resolve_floor(records, args.floor_ms)
    reduced = reduced_rows(rows, floor_ms, args.floor_tolerance)
    work = excess_fit(
        reduced,
        ("frag_total", "compwork_total"),
        "production model, Hq*d compute work",
        args.min_spread,
    )
    rows_form = excess_fit(
        reduced,
        ("frag_total", "comprows_total"),
        "alternate model, Hq compute rows",
        args.min_spread,
    )
    if work is None:
        raise SystemExit("the reduced lattice has no visible groups")
    cliff = cliff_analysis(records)
    payload = {
        "c_item": 0.0,
        "c_fragment": work["coefficients"]["frag_total"],
        "c_compute_row": work["coefficients"]["compwork_total"],
        "compute_scaling": "hq*d",
        "max_block_kv": CONTIGUOUS_MAX_BLOCK_KV,
        "stages": STAGES,
        "smem_budget_fraction": (
            cliff["budget_fraction"]
            if cliff["budget_fraction"] is not None
            else CONTIGUOUS_SMEM_BUDGET_FRACTION
        ),
        "calibrated_on": "TPU v6e bf16 contiguous decode",
        "floor_ms": floor_ms,
        "floor_source": floor_source,
        "fit": work,
        "alternate_rows_form": rows_form,
        "cliff": cliff,
    }
    write_json(pathlib.Path(args.out) / "fit.json", payload)
    print(f"wrote {pathlib.Path(args.out) / 'fit.json'}")


# --------------------------------------------------------------------------
# Held-out report (host)
# --------------------------------------------------------------------------


def heldout_comparators(
    cell: Cell, constants: ContiguousKvcacheCostConstants
) -> dict[str, Config | None]:
    """The table, unpruned-table and analytic-default comparators.

    The table and default comparators are projected to their measured-lattice
    seats, the configs production can run. table_raw keeps the tuned entry's
    measured stages, so it exists only when the stage pruning changed it; it
    can then falsify that pruning.
    """
    table = table_config(cell)
    default = default_config(cell)
    return {
        "table": None if table is None else project(cell, table, constants),
        "table_raw": (
            None if table is None or table.stages == STAGES else table
        ),
        "default": project(cell, default, constants) or default,
    }


def report(args) -> None:
    constants = load_constants(pathlib.Path(args.constants))
    records = read_jsonl(pathlib.Path(args.out) / "validate.jsonl")
    ok = [
        record
        for record in records.values()
        if record.get("status") == "ok" and "median_ms" in record
    ]
    if not ok:
        raise SystemExit("no held-out measurements")
    cells = cells_from_spec(HELDOUT_CELLS)
    rows = []
    for cell in cells:
        measured = [record for record in ok if record["cell"] == cell.name]
        if not measured:
            continue
        in_domain = contiguous_in_measured_domain(
            batch=cell.batch,
            capacity=cell.capacity,
            num_query_heads=cell.heads,
            num_kv_heads=cell.heads_k,
            head_dim=cell.head_dim,
        )
        lattice_keys = {config.key for config in lattice(cell, constants)}
        pick = heuristic_config(cell, constants) if in_domain else None
        comparators = heldout_comparators(cell, constants)
        for pattern, scale in CASES:
            vectors = [
                record
                for record in measured
                if record["pattern"] == pattern and record["scale"] == scale
            ]
            if not vectors:
                continue
            oracle_pool = [
                record
                for record in vectors
                if tuple(record["config"]) in lattice_keys
            ]
            if not oracle_pool:
                continue
            oracle = min(oracle_pool, key=lambda record: record["median_ms"])
            row = {
                "cell": cell.name,
                "shape": list(cell.shape),
                "in_domain": in_domain,
                "workload": workload_id(pattern, scale),
                "oracle_ms": oracle["median_ms"],
                "oracle_config": oracle["config"],
                "lattice_configs": len(oracle_pool),
                "best_found": True,
            }
            if pick is not None:
                chosen = [
                    record
                    for record in oracle_pool
                    if tuple(record["config"]) == pick.key
                ]
                if chosen:
                    row["heuristic_ms"] = chosen[0]["median_ms"]
                    row["heuristic_config"] = chosen[0]["config"]
                    row["regret"] = (
                        chosen[0]["median_ms"] / oracle["median_ms"] - 1
                    )
                    row["picked_oracle"] = (
                        chosen[0]["config"] == oracle["config"]
                    )
            for tag, config in comparators.items():
                if config is None:
                    continue
                found = [
                    record
                    for record in vectors
                    if tuple(record["config"]) == config.key
                ]
                if found:
                    row[f"{tag}_ms"] = found[0]["median_ms"]
                    row[f"{tag}_config"] = found[0]["config"]
                    row[f"{tag}_regret"] = (
                        found[0]["median_ms"] / oracle["median_ms"] - 1
                    )
            rows.append(row)
    write_json(pathlib.Path(args.out) / "validation.json", rows)
    print_summary(rows)


def print_summary(rows: list[dict]) -> None:
    in_domain = [row for row in rows if row["in_domain"]]
    regrets = [row["regret"] for row in in_domain if "regret" in row]
    if regrets:
        print(
            f"heuristic regret: n={len(regrets)}"
            f" mean {100 * statistics.mean(regrets):.2f}%"
            f" max {100 * max(regrets):.2f}%"
        )
    by_case = defaultdict(list)
    for row in in_domain:
        if "regret" in row:
            by_case[row["workload"]].append(row["regret"])
    for case, values in sorted(by_case.items()):
        print(
            f"  {case}: mean {100 * statistics.mean(values):.2f}%"
            f" max {100 * max(values):.2f}% (n={len(values)})"
        )
    picks = [
        row["picked_oracle"] for row in in_domain if "picked_oracle" in row
    ]
    if picks:
        print(f"  pick equals measured best: {sum(picks)}/{len(picks)}")
    by_dim = defaultdict(list)
    for row in in_domain:
        if "regret" in row:
            by_dim[row["shape"][2]].append(row["regret"])
    for head_dim, values in sorted(by_dim.items()):
        print(
            f"  d{head_dim}: mean {100 * statistics.mean(values):.2f}%"
            f" max {100 * max(values):.2f}% (n={len(values)})"
        )
    for tag in ("table", "table_raw", "default"):
        values = [
            row[f"{tag}_regret"] for row in in_domain if f"{tag}_regret" in row
        ]
        if values:
            print(
                f"{tag} comparator: mean"
                f" {100 * statistics.mean(values):.2f}%"
                f" max {100 * max(values):.2f}% (n={len(values)})"
            )
    raw_wins = [
        (row["cell"], row["workload"], round(100 * row["table_raw_regret"], 2))
        for row in in_domain
        if row.get("table_raw_regret", 1.0) < 0.0
    ]
    if raw_wins:
        print(f"  unpruned stages beat every two-stage seat: {raw_wins}")
    controls = [row for row in rows if not row["in_domain"]]
    for row in controls:
        print(
            f"control {row['cell']} {row['workload']}: oracle"
            f" {row['oracle_ms']:.6f} ms {row['oracle_config']},"
            f" table {row.get('table_ms')},"
            f" default {row.get('default_ms')}"
        )


# --------------------------------------------------------------------------
# Plan and preflight
# --------------------------------------------------------------------------


def plan(args) -> None:
    constants = load_constants(pathlib.Path(args.constants))
    payload = {"heldout": [], "screening": [], "workloads": {}}
    total = 0
    for cell in cells_from_spec(HELDOUT_CELLS):
        entries = plan_entries(cell, constants)
        total += len(entries)
        table = table_config(cell)
        payload["heldout"].append({
            "cell": cell.name,
            "shape": list(cell.shape),
            "in_domain": contiguous_in_measured_domain(
                batch=cell.batch,
                capacity=cell.capacity,
                num_query_heads=cell.heads,
                num_kv_heads=cell.heads_k,
                head_dim=cell.head_dim,
            ),
            "table": None if table is None else list(table.key),
            "entries": [
                {"tag": tag, "config": list(config.key)}
                for tag, config in entries
            ],
        })
        payload["workloads"][cell.name] = [
            {
                "case": workload_id(pattern, scale),
                "summary": workload_summary(
                    workload_lengths(cell, pattern, scale)
                ),
            }
            for pattern, scale in CASES
        ]
    for cell in cells_from_spec(SCREEN_CELLS):
        payload["screening"].append({
            "cell": cell.name,
            "shape": list(cell.shape),
            "pairs": [list(config.key) for config in lattice(cell, constants)],
        })
    write_json(pathlib.Path(args.out) / "plan.json", payload)
    print(f"held-out plan entries {total} over {len(HELDOUT_CELLS)} cells")
    for cell in payload["heldout"]:
        print(
            f"  {cell['cell']} domain={cell['in_domain']}"
            f" table={cell['table']} entries={cell['entries']}"
        )


def preflight(args) -> None:
    constants = load_constants(pathlib.Path(args.constants))
    failures = []
    checked = 0
    for cell in cells_from_spec(HELDOUT_CELLS + SCREEN_CELLS):
        if cell.cache_bytes() > HBM_CACHE_BUDGET_BYTES:
            failures.append({
                "cell": cell.name,
                "reason": f"caches {cell.cache_bytes()} bytes",
            })
        for config in lattice(cell, constants):
            checked += 1
            try:
                validate_kvcache_config(
                    config.key,
                    num_query_heads=cell.heads,
                    num_kv_heads=cell.heads_k,
                    head_dim=cell.head_dim,
                    capacity=cell.capacity,
                    kv_itemsize=ITEMSIZE,
                    batch=cell.batch,
                    page_size=None,
                )
            except ValueError as error:
                failures.append({
                    "cell": cell.name,
                    "config": list(config.key),
                    "reason": str(error),
                })
            smem_budget = int(constants.smem_budget_fraction * SMEM_LIMIT_BYTES)
            smem = kvcache_smem_bytes(
                config.block,
                1,
                batch=cell.batch,
                capacity=cell.capacity,
                page_size=None,
                append=True,
            )
            if smem > smem_budget:
                failures.append({
                    "cell": cell.name,
                    "config": list(config.key),
                    "reason": f"SMEM {smem} over budget {smem_budget}",
                })
    for cell in cells_from_spec(HELDOUT_CELLS):
        for tag, config in plan_entries(cell, constants):
            vmem = kvcache_config_vmem_bytes(
                config.block,
                config.compute,
                config.stages,
                1,
                num_query_heads=cell.heads,
                num_kv_heads=cell.heads_k,
                head_dim=cell.head_dim,
                kv_itemsize=ITEMSIZE,
                batch=cell.batch,
            )
            if vmem > constants.vmem_fraction * 100 * 1024**2:
                failures.append({
                    "cell": cell.name,
                    "tag": tag,
                    "config": list(config.key),
                    "reason": f"VMEM {vmem} over fraction",
                })
    write_json(
        pathlib.Path(args.out) / "preflight.json",
        {
            "checked": checked,
            "failures": failures,
        },
    )
    print(f"preflight {checked} lattice configs, {len(failures)} failures")
    if failures:
        print(failures[:5])
        raise SystemExit(1)
    cell = cells_from_spec(HELDOUT_CELLS)[0]
    config = heuristic_config(cell, constants)
    vector = workload_lengths(cell, "uniform", "quarter")
    harness = Harness()
    repeats = harness.measure(
        cell,
        config,
        [("uniform", "quarter", vector), ("uniform", "quarter", vector)],
    )
    first, second = repeats[0], repeats[1]
    if "median_ms" not in first or "median_ms" not in second:
        error = first.get("error") or second.get("error") or "no timing"
        raise SystemExit(f"repeat measure failed: {error}")
    ratio = max(first["median_ms"], second["median_ms"]) / min(
        first["median_ms"], second["median_ms"]
    )
    print(
        f"repeat check {cell.name} {config.key}:"
        f" {first['median_ms']:.6f} / {second['median_ms']:.6f}"
        f" = {ratio:.3f}"
    )
    write_json(
        pathlib.Path(args.out) / "repeat.json",
        {
            "cell": cell.name,
            "config": list(config.key),
            "ratio": ratio,
            "first_ms": first["median_ms"],
            "second_ms": second["median_ms"],
        },
    )


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        required=True,
        choices=(
            "analyze",
            "plan",
            "preflight",
            "sweep",
            "validate",
            "fit",
            "report",
        ),
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path(
            "benchmarks/softmax_attention/results/"
            "contiguous_kvcache_calibration"
        ),
    )
    parser.add_argument("--jsonl", nargs="+", default=[])
    parser.add_argument(
        "--constants", default=None, help="fit.json for plan/preflight/report."
    )
    parser.add_argument("--floor-ms", type=float, default=None)
    parser.add_argument("--floor-tolerance", type=float, default=1.05)
    parser.add_argument("--min-spread", type=float, default=0.01)
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--max-compiles", type=int, default=36)
    parser.add_argument(
        "--lengths", default=None, help="sweep lengths, comma separated."
    )
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "analyze":
        analyze(args)
    elif args.mode == "plan":
        plan(args)
    elif args.mode == "preflight":
        preflight(args)
    elif args.mode == "fit":
        fit(args)
    elif args.mode == "report":
        report(args)
    else:
        constants = load_constants(pathlib.Path(args.constants))
        if args.mode == "sweep":
            explicit = (
                [int(value) for value in args.lengths.split(",")]
                if args.lengths
                else None
            )
            lengths_for = (
                (lambda cell, values=tuple(explicit): values)
                if explicit
                else (
                    lambda cell: (
                        cell.capacity // 4,
                        cell.capacity // 2,
                        cell.capacity,
                    )
                )
            )
            measure(
                "sweep",
                SCREEN_CELLS,
                args.out,
                constants,
                args.max_seconds,
                args.max_compiles,
                lengths_for=lengths_for,
            )
        else:
            measure(
                "validate",
                HELDOUT_CELLS,
                args.out,
                constants,
                args.max_seconds,
                args.max_compiles,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
