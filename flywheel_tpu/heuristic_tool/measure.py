"""Time the configs that smoke compiled, on this machine.

``measure`` refuses to run without this round's ``smoke.jsonl`` (exit 4). It
times only candidates whose smoke status is ``ok``: a config the build already
refused has no time to record. The operator's ``measure_probe`` runs in this
process, under the local flock. A machine without a TPU cannot time a kernel;
log in there and run this command on that machine.

Measurements from earlier rounds are kept: a new row for the same
(cell, config) replaces the old one.
"""

from __future__ import annotations

import pathlib
import sys
from typing import Any

from . import contract, smoke, store


def plan_from_smoke(
    op: Any, cells: list[dict], smoke_table: dict[tuple[str, str], dict]
) -> tuple[list[dict], list[dict]]:
    """(plans to time, configs smoke rejected)."""
    plans: list[dict] = []
    skipped: list[dict] = []
    for row in cells:
        cell, shape = row["cell"], row["shape"]
        for config in op.legal(shape):
            record = smoke_table.get((cell, store.config_key(config)))
            if record is None:
                # Note (david): the smoke of this round should cover every
                # legal config; a missing row means the lattice changed after
                # smoke. Refuse to guess.
                raise contract.ContractError(
                    f"cell {cell!r} config {config} has no smoke record; "
                    "rerun smoke after changing legal()"
                )
            if record.get("status") != smoke.OK:
                skipped.append({"cell": cell, "config": config, "smoke": record})
                continue
            plans.append({"cell": cell, "shape": shape, "config": config})
    return plans, skipped


def merge_measurements(exp: pathlib.Path, records: list[dict]) -> list[dict]:
    existing, _ = store.measurement_map(exp)
    merged = dict(existing)
    for record in records:
        key = (record["cell"], store.config_key(record["config"]))
        prev = merged.get(key)
        if prev is not None:
            record = dict(record)
            repeats = list(prev.get("repeats_ms") or [])
            if prev.get("median_ms") is not None:
                repeats.append(float(prev["median_ms"]))
            if record.get("median_ms") is not None:
                repeats.append(float(record["median_ms"]))
            record["repeats_ms"] = repeats
            samples = list(prev.get("samples_ms") or [])
            samples.extend(record.get("samples_ms") or [])
            record["samples_ms"] = samples
        merged[key] = record
    ordered = [merged[key] for key in sorted(merged)]
    store.write_measurements(exp, ordered)
    return ordered


def _record(
    op: Any,
    plan: dict,
    ms: float | None,
    error: str = "",
    status: str = smoke.OK,
    *,
    samples_ms: list[float] | None = None,
    compile_s: float | None = None,
) -> dict:
    return {
        "cell": plan["cell"],
        "config": plan["config"],
        "shape": plan["shape"],
        "status": status,
        "median_ms": ms,
        "samples_ms": list(samples_ms or []),
        "compile_s": compile_s,
        "repeat": int(plan.get("repeat", 0)),
        "error": error[:200],
        "kind": "measure",
    }


def run_local(
    op: Any,
    exp: pathlib.Path,
    plans: list[dict],
    *,
    warmup: int,
    iters: int,
    rounds: int,
    out=sys.stdout,
) -> list[dict]:
    probe = getattr(op, "measure_probe", None)
    if not callable(probe):
        raise contract.ContractError(
            f"{op.name}: local measure needs measure_probe(shape, config, "
            "warmup, iters, rounds), which the contract does not provide"
        )
    records: list[dict] = []
    for index, plan in enumerate(plans, 1):
        try:
            ms = float(
                probe(plan["shape"], plan["config"], warmup, iters, rounds)
            )
        except Exception as exc:  # noqa: BLE001 - a failed timing is data
            status = smoke.classify(exc)
            record = _record(
                op,
                plan,
                None,
                f"{type(exc).__name__}: {exc}",
                status,
            )
        else:
            record = _record(op, plan, ms)
        records.append(record)
        print(
            f"measure [{index}/{len(plans)}] {record['cell']} "
            f"{record['config']} {record['status']} "
            + (f"{record['median_ms']:.4f} ms" if record["median_ms"] else ""),
            file=out,
        )
    merge_measurements(exp, records)
    return records


def load_plan(path: pathlib.Path) -> list[dict]:
    """Read an explicit (shape, config) plan, bypassing ``legal()``.

    Accepts the runner's ``{"plans": [...]}`` JSON or a JSONL of rows with
    ``shape`` and ``config``. This is the lattice-completeness escape hatch:
    a config the operator's ``legal()`` dropped can still be timed.
    """
    import json

    if path.suffix == ".json":
        payload = json.loads(path.read_text())
        rows = payload.get("plans", []) if isinstance(payload, dict) else payload
    else:
        rows, problems = store.read_jsonl(path)
        if problems:
            raise contract.ContractError("; ".join(problems))
    plans: list[dict] = []
    for index, row in enumerate(rows, 1):
        if "shape" not in row or "config" not in row:
            raise contract.ContractError(
                f"{path}: plan row {index} has no shape/config"
            )
        cell = row.get("cell") or store.shape_to_cell(row["shape"])
        plans.append(
            {"cell": store.safe_cell(str(cell)), "shape": row["shape"],
             "config": row["config"],
             "repeat": int(row.get("repeat", 0))}
        )
    return plans


def run(
    op: Any,
    exp: pathlib.Path,
    *,
    cells_file: pathlib.Path | None = None,
    plan_file: pathlib.Path | None = None,
    lock_path: str = store.DEFAULT_LOCK,
    lock_wait: float = 0.0,
    warmup: int = 3,
    iters: int = 5,
    rounds: int = 5,
    out=sys.stdout,
) -> int:
    if plan_file is not None:
        plans = load_plan(pathlib.Path(plan_file))
        skipped: list[dict] = []
        if not plans:
            print(f"measure: {plan_file} has no plans", file=out)
            return 0
    else:
        plans = []
        skipped = []
        if not store.smoke_path(exp).exists():
            raise contract.ToolError(
                f"no smoke.jsonl at {store.smoke_path(exp)}; run `smoke` first",
                4,
            )
        cells_file = cells_file or store.cells_path(exp)
        if not cells_file.exists():
            raise contract.ToolError(
                f"no cells file at {cells_file}; run `smoke` first", 4
            )
        try:
            cells = store.load_cells(cells_file)
        except ValueError as exc:
            raise contract.ToolError(str(exc), 4) from exc
        smoke_table, problems = store.smoke_map(store.smoke_path(exp))
        if problems:
            raise contract.ContractError("; ".join(problems))
        plans, skipped = plan_from_smoke(op, cells, smoke_table)
        if skipped:
            print(
                f"measure: {len(skipped)} configs skipped because smoke "
                "rejected them",
                file=out,
            )
        if not plans:
            print("measure: nothing to time", file=out)
            return 0

    handle = store.acquire_lock(lock_path, lock_wait)
    try:
        records = run_local(
            op,
            exp,
            plans,
            warmup=warmup,
            iters=iters,
            rounds=rounds,
            out=out,
        )
    finally:
        store.release_lock(handle)
    ok = sum(1 for record in records if record.get("status") == smoke.OK)
    print(
        f"measure: {ok}/{len(records)} configs timed; "
        f"measurements in {store.measurements_dir(exp)}",
        file=out,
    )
    return 0
