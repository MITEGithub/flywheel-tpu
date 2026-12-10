"""Expand the legal lattice, compile every candidate once, record outcomes.

``smoke`` runs on the TPU. It takes the shared flock, calls the operator's
``compile_probe`` for each legal ``(shape, config)``, and writes one JSONL row
per candidate:

    {"cell": ..., "config": ..., "status": "ok"|"oom"|"error", "error": ...}

A status other than ``ok`` keeps that candidate out of ``fit``. A cell whose
remaining legal set is empty is listed as unusable and excluded from the fit.
Compile failures are reported, never fixed: the operator's ``legal()`` is the
thing to tighten, and that is a human edit.

The command exits 0 even when some candidates OOM. Only a busy lock is a
non-zero exit (3). Run it on the machine that has the TPU.
"""

from __future__ import annotations

import pathlib
import signal
import sys
from typing import Any

from . import contract, store

OK = "ok"
OOM = "oom"
ERROR = "error"


def expand_plans(op: Any, cells: list[dict]) -> list[dict]:
    """One plan per legal (cell, config), in the operator's order."""
    plans: list[dict] = []
    for row in cells:
        cell, shape = row["cell"], row["shape"]
        try:
            legal = op.legal(shape)
        except Exception as exc:  # noqa: BLE001 - report the operator's error
            raise contract.ContractError(
                f"legal({shape}) for cell {cell!r} raised "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        for config in legal:
            plans.append(
                {"cell": cell, "shape": shape, "config": config}
            )
    return plans


def classify_from_text(text: str) -> str:
    """Map an error string to the smoke status vocabulary."""
    lowered = text.lower()
    if "oom" in lowered or "out of memory" in lowered or "resource exhausted" in lowered:
        return OOM
    return ERROR


def classify(exc: BaseException) -> str:
    return classify_from_text(f"{type(exc).__name__}: {exc}")


def _probe_with_timeout(probe, shape, config, timeout: float):
    """Run one compile probe, optionally under SIGALRM (main thread only)."""
    if not timeout:
        probe(shape, config)
        return
    previous = signal.signal(signal.SIGALRM, _raise_timeout)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        probe(shape, config)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _raise_timeout(signum, frame):  # noqa: ARG001
    raise TimeoutError(f"compile did not finish within the timeout")


def probe_record(op: Any, plan: dict, timeout: float = 0.0) -> dict:
    probe = getattr(op, "compile_probe", None)
    if not callable(probe):
        raise contract.ContractError(
            f"{op.name}: smoke needs compile_probe(shape, config), which the "
            "contract does not provide"
        )
    record = {
        "cell": plan["cell"],
        "config": plan["config"],
        "status": OK,
        "error": "",
        "shape": plan["shape"],
    }
    try:
        _probe_with_timeout(probe, plan["shape"], plan["config"], timeout)
    except Exception as exc:  # noqa: BLE001 - compilation failures are data
        record["status"] = classify(exc)
        record["error"] = f"{type(exc).__name__}: {exc}"[:200]
    return record


def summarize(records: list[dict], plans: list[dict]) -> str:
    """The "which configs OOM on which shapes" report."""
    counts = {OK: 0, OOM: 0, ERROR: 0}
    for record in records:
        counts[record["status"]] = counts.get(record["status"], 0) + 1
    cells = len({plan["cell"] for plan in plans})
    lines = [
        f"smoke: {len(records)} configs over {cells} cells -- "
        f"{counts[OK]} ok, {counts[OOM]} oom, {counts[ERROR]} error"
    ]
    failures = [r for r in records if r["status"] != OK]
    if not failures:
        return "\n".join(lines)
    lines.append("")
    lines.append("failed candidates (legal() allowed them, the build did not):")
    for record in failures:
        shape = record.get("shape", {})
        shape_text = " ".join(
            f"{key}={shape[key]}" for key in sorted(shape)
        )
        lines.append(
            f"  {record['status']:>5}  cell={record['cell']}  "
            f"[{shape_text}]  config={record['config']}  "
            f"{record['error']}"
        )
    lines.append("")
    lines.append("by config (which shapes a config fails on):")
    grouped: dict[str, list[str]] = {}
    for record in failures:
        grouped.setdefault(store.config_key(record["config"]), []).append(
            record["cell"]
        )
    for key, cell_names in sorted(grouped.items()):
        lines.append(f"  {key}: {sorted(set(cell_names))}")
    per_cell: dict[str, list[str]] = {}
    for record in failures:
        per_cell.setdefault(record["cell"], []).append(
            f"{record['config']} {record['status']}"
        )
    lines.append("")
    lines.append("by cell (which configs a shape fails on):")
    for cell, items in sorted(per_cell.items()):
        lines.append(f"  {cell}: {', '.join(items)}")
    return "\n".join(lines)


def run(
    op: Any,
    exp: Any,
    *,
    cells_file: Any | None = None,
    lock_path: str = store.DEFAULT_LOCK,
    lock_wait: float = 0.0,
    timeout: float = 0.0,
    limit: int | None = None,
    out=sys.stdout,
) -> int:
    cells_file = pathlib.Path(cells_file) if cells_file else store.cells_path(exp)
    if not cells_file.exists():
        raise contract.ContractError(
            f"no cells file at {cells_file}; write one JSON object per line: "
            '{"cell": "name", "shape": {...}}'
        )
    try:
        cells = store.load_cells(cells_file)
    except ValueError as exc:
        raise contract.ContractError(str(exc)) from exc
    if not cells:
        print(f"smoke: {cells_file} has no cells", file=out)
        store.write_jsonl(store.smoke_path(exp), [])
        return 0
    plans = expand_plans(op, cells)
    if limit is not None:
        plans = plans[:limit]
    if not plans:
        print("smoke: the legal set of every cell is empty", file=out)
        store.write_jsonl(store.smoke_path(exp), [])
        return 0

    handle = store.acquire_lock(lock_path, lock_wait)
    try:
        records: list[dict] = []
        # Note (david): truncate before the first probe, then append, so a
        # crash mid-run leaves the candidates already tried on disk.
        store.write_jsonl(store.smoke_path(exp), [])
        for index, plan in enumerate(plans, 1):
            record = probe_record(op, plan, timeout)
            records.append(record)
            store.append_jsonl(store.smoke_path(exp), record)
            print(
                f"smoke [{index}/{len(plans)}] {record['cell']} "
                f"{record['config']} {record['status']}",
                file=out,
            )
    finally:
        store.release_lock(handle)

    print("", file=out)
    print(summarize(records, plans), file=out)
    return 0
