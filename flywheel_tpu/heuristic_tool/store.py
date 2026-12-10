"""The on-disk layout of one heuristic experiment, and safe JSON I/O.

One run is one directory:

    results/<op>_heuristic/<date>/
      cells.jsonl                 the fit shapes (the "fit set")
      smoke.jsonl                 compile outcomes of this round
      measurements/<cell>.jsonl   one timed record per (cell, config)
      model.json                  fitted weights
      heldout_cells.jsonl         the frozen scoring batch
      frozen_predictions.json     picks, written before the batch is measured
      scores.json                 regrets of that batch
      burned_cells.json           cells that already produced a score
      write_back.json             what write-back changed

The cell id of a shape is its sorted key/value pairs, so it is stable across
processes and readable in a filename (``d_k128-d_v128-...-seq4096``). The
sorted canonical JSON is the de-duplication key; if two different shapes ever
slug to the same id, loading refuses instead of silently merging them.
"""

from __future__ import annotations

import datetime
import fcntl
import hashlib
import json
import os
import pathlib
import re
import time
from typing import Any, Iterable

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_LOCK = "/tmp/flywheel-tpu.lock"


# --------------------------------------------------------------------------
# paths


def repo_root() -> pathlib.Path:
    return REPO_ROOT


def default_exp(op: str, today: datetime.date | None = None) -> pathlib.Path:
    day = (today or datetime.datetime.now(datetime.UTC).date()).strftime(
        "%Y%m%d"
    )
    return REPO_ROOT / "results" / f"{op}_heuristic" / day


def resolve_exp(exp: str | pathlib.Path | None, op: str) -> pathlib.Path:
    path = default_exp(op) if exp is None else pathlib.Path(exp)
    return path if path.is_absolute() else (REPO_ROOT / path)


def cells_path(exp: pathlib.Path) -> pathlib.Path:
    return exp / "cells.jsonl"


def smoke_path(exp: pathlib.Path) -> pathlib.Path:
    return exp / "smoke.jsonl"


def measurements_dir(exp: pathlib.Path) -> pathlib.Path:
    return exp / "measurements"


def model_path(exp: pathlib.Path) -> pathlib.Path:
    return exp / "model.json"


def heldout_cells_path(exp: pathlib.Path) -> pathlib.Path:
    return exp / "heldout_cells.jsonl"


def frozen_path(exp: pathlib.Path) -> pathlib.Path:
    return exp / "frozen_predictions.json"


def scores_path(exp: pathlib.Path) -> pathlib.Path:
    return exp / "scores.json"


def burned_path(exp: pathlib.Path) -> pathlib.Path:
    return exp / "burned_cells.json"


def writeback_path(exp: pathlib.Path) -> pathlib.Path:
    return exp / "write_back.json"


# --------------------------------------------------------------------------
# canonical JSON and cell ids


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _value_token(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    text = str(value)
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)


def shape_to_cell(shape: dict) -> str:
    """A readable, filename-safe id from the sorted shape keys."""
    return "-".join(
        f"{key}{_value_token(shape[key])}" for key in sorted(shape)
    )


def safe_cell(name: str) -> str:
    """Make an existing cell id (e.g. a source ``shape_key``) filename-safe."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "cell"


def config_key(config: Any) -> str:
    return canonical(config)


# --------------------------------------------------------------------------
# safe JSON / JSONL


def read_jsonl(path: pathlib.Path) -> tuple[list[dict], list[str]]:
    """Parse a JSONL file, skipping blank and malformed lines.

    Returns ``(rows, problems)``. A missing file is empty, not an error; the
    caller decides whether absence is meaningful. ``problems`` holds one
    human-readable line per skipped record.
    """
    rows: list[dict] = []
    problems: list[str] = []
    if not path.exists():
        return rows, problems
    for number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            problems.append(f"{path}:{number}: bad JSON ({exc.msg})")
            continue
        if not isinstance(row, dict):
            problems.append(f"{path}:{number}: expected a JSON object")
            continue
        rows.append(row)
    return rows, problems


def read_json(path: pathlib.Path) -> Any | None:
    """Load a JSON file; a missing or empty file is None, a bad file raises."""
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return None
    return json.loads(text)


def write_text_atomic(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json(path: pathlib.Path, payload: Any) -> None:
    write_text_atomic(path, json.dumps(payload, indent=2, sort_keys=False) + "\n")


def write_jsonl(path: pathlib.Path, rows: Iterable[dict]) -> None:
    write_text_atomic(
        path, "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    )


def append_jsonl(path: pathlib.Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


# --------------------------------------------------------------------------
# hashes


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    return sha256_bytes(path.read_bytes())


def sha256_json(payload: Any) -> str:
    return sha256_bytes(canonical(payload).encode("utf-8"))


def measurements_sha256(exp: pathlib.Path) -> str | None:
    """A digest over every measurement file, name and content, in order."""
    directory = measurements_dir(exp)
    if not directory.is_dir():
        return None
    digest = hashlib.sha256()
    files = sorted(directory.glob("*.jsonl"))
    if not files:
        return None
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


# --------------------------------------------------------------------------
# cells, smoke, measurements, burned


def load_cells(path: pathlib.Path) -> list[dict]:
    """Read cells.jsonl into ``[{"cell": id, "shape": {...}}, ...]``.

    A line may be either ``{"cell": ..., "shape": {...}}`` or a bare shape
    dict. Duplicate shapes collapse; two shapes that slug to the same id are
    an error.
    """
    rows, problems = read_jsonl(path)
    if problems:
        raise ValueError("; ".join(problems))
    cells: list[dict] = []
    seen: dict[str, str] = {}
    for row in rows:
        shape = row.get("shape", row)
        if not isinstance(shape, dict) or not shape:
            raise ValueError(f"{path}: a cell needs a non-empty shape object")
        key = canonical(shape)
        cell = row.get("cell") or shape_to_cell(shape)
        if not isinstance(cell, str) or not cell:
            raise ValueError(f"{path}: a cell id must be a non-empty string")
        previous = seen.get(cell)
        if previous is not None and previous != key:
            raise ValueError(
                f"{path}: shapes {previous} and {key} share the cell id "
                f"{cell!r}; give one of them an explicit cell name"
            )
        if previous is not None:
            continue
        seen[cell] = key
        cells.append({"cell": cell, "shape": shape})
    return cells


def cells_by_cell(path: pathlib.Path) -> dict[str, dict]:
    return {row["cell"]: row["shape"] for row in load_cells(path)}


def smoke_map(path: pathlib.Path) -> tuple[dict[tuple[str, str], dict], list[str]]:
    """(cell, config_key) -> smoke record, plus parse problems."""
    rows, problems = read_jsonl(path)
    out: dict[tuple[str, str], dict] = {}
    for row in rows:
        cell = row.get("cell")
        if not isinstance(cell, str) or "config" not in row:
            problems.append(f"{path}: smoke row without cell/config")
            continue
        out[(cell, config_key(row["config"]))] = row
    return out, problems


def measurement_map(
    exp: pathlib.Path,
) -> tuple[dict[tuple[str, str], dict], list[str]]:
    """(cell, config_key) -> measurement record over measurements/*.jsonl."""
    rows, problems = read_jsonl_from_dir(measurements_dir(exp))
    out: dict[tuple[str, str], dict] = {}
    for row in rows:
        cell = row.get("cell")
        if not isinstance(cell, str) or "config" not in row:
            problems.append(f"{exp}: measurement row without cell/config")
            continue
        out[(cell, config_key(row["config"]))] = row
    return out, problems


def read_jsonl_from_dir(directory: pathlib.Path) -> tuple[list[dict], list[str]]:
    rows: list[dict] = []
    problems: list[str] = []
    if not directory.is_dir():
        return rows, problems
    for path in sorted(directory.glob("*.jsonl")):
        file_rows, file_problems = read_jsonl(path)
        rows.extend(file_rows)
        problems.extend(file_problems)
    return rows, problems


def write_measurements(exp: pathlib.Path, records: Iterable[dict]) -> None:
    """Replace measurements/ with one file per cell, preserving record order."""
    by_cell: dict[str, list[dict]] = {}
    for record in records:
        by_cell.setdefault(record["cell"], []).append(record)
    directory = measurements_dir(exp)
    directory.mkdir(parents=True, exist_ok=True)
    for old in directory.glob("*.jsonl"):
        old.unlink()
    for cell, rows in by_cell.items():
        write_jsonl(directory / f"{cell}.jsonl", rows)


def load_burned(path: pathlib.Path) -> set[str]:
    if not path.exists():
        return set()
    payload = read_json(path)
    if payload is None:
        return set()
    if isinstance(payload, list):
        return {str(item) for item in payload}
    return {str(item) for item in payload.get("cells", [])}


def burn_cells(path: pathlib.Path, cells: Iterable[str]) -> set[str]:
    burned = load_burned(path)
    burned.update(cells)
    write_json(
        path,
        {
            "cells": sorted(burned),
            "updated_at_utc": utc_now(),
            "note": "cells that already produced a score; not a fresh "
            "held-out batch any more",
        },
    )
    return burned


def utc_now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------
# the TPU lock


class LockUnavailable(Exception):
    """The TPU lock was busy (CLI exit code 3)."""


def acquire_lock(path: str | pathlib.Path, wait: float = 0.0):
    """Take an exclusive flock, waiting at most ``wait`` seconds.

    Returns an open file object that holds the lock; close it to release. A
    non-zero ``wait`` is the only case where this blocks.
    """
    handle = open(path, "a+", encoding="utf-8")  # noqa: SIM115 - held by caller
    deadline = time.monotonic() + max(0.0, float(wait))
    while True:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return handle
        except BlockingIOError:
            if time.monotonic() >= deadline:
                handle.close()
                raise LockUnavailable(
                    f"TPU lock {path} is held; another smoke/measure is running"
                ) from None
            time.sleep(0.1)


def release_lock(handle) -> None:
    try:
        fcntl.flock(handle, fcntl.LOCK_UN)
    finally:
        handle.close()
