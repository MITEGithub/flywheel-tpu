"""Import existing measurement JSONL into an experiment directory.

Before this existed, moving an operator's screen file into the tool meant
hand-writing a converter for ``cells.jsonl`` and one file per cell under
``measurements/``. This command does it from the records already on disk.

It accepts either an event log ("event": "measurement" / "error", as the FWD
distance script writes) or plain measurement rows. A row needs ``shape`` and
``config``; ``median_ms`` is required for a timed row. Error events are kept
as failed measurements so ``fit`` excludes them the same way it excludes a
rejected config.

Importing merges: existing ``cells.jsonl`` and ``measurements/`` are read
first, then the new rows replace the same (cell, config). A cell id that maps
to two different shapes is refused. Rows are not checked against ``legal()``:
an off-lattice row is reported by ``fit`` instead of being dropped silently.
"""

from __future__ import annotations

import pathlib
from typing import Any

from . import contract, smoke, store


def _cell_id(row: dict, shape: dict) -> str:
    name = row.get("cell") or row.get("shape_key")
    if isinstance(name, str) and name:
        # Keep the readable key but make it a safe filename.
        return store.safe_cell(name)
    return store.shape_to_cell(shape)


def _record_status(row: dict) -> str:
    status = row.get("status")
    if isinstance(status, str) and status:
        return status
    if row.get("event") == "error":
        return smoke.classify_from_text(str(row.get("error", "")))
    return smoke.OK


def load_source(path: pathlib.Path) -> tuple[list[dict], list[str]]:
    rows, problems = store.read_jsonl(path)
    usable: list[dict] = []
    for row in rows:
        event = row.get("event")
        if event not in (None, "measurement", "error"):
            continue
        if "shape" not in row or "config" not in row:
            problems.append(
                f"{path}: a row has no shape/config and was skipped"
            )
            continue
        usable.append(row)
    return usable, problems


def run(
    op: Any, exp: pathlib.Path, source: pathlib.Path, *, out=None
) -> int:
    import sys as _sys

    out = out or _sys.stdout
    if not source.exists():
        raise contract.ToolError(f"no source JSONL at {source}", 4)
    rows, problems = load_source(source)
    if problems:
        raise contract.ContractError("; ".join(problems))
    if not rows:
        raise contract.ToolError(f"{source} has no measurement rows", 4)

    # Existing experiment state, so an import can add to it.
    cells_by_cell: dict[str, dict] = {}
    if store.cells_path(exp).exists():
        for row in store.load_cells(store.cells_path(exp)):
            cells_by_cell[row["cell"]] = row["shape"]
    existing, bad = store.measurement_map(exp)
    if bad:
        raise contract.ContractError("; ".join(bad))
    merged: dict[tuple[str, str], dict] = dict(existing)

    imported = 0
    timed = 0
    for row in rows:
        shape = row["shape"]
        config = row["config"]
        cell = _cell_id(row, shape)
        previous = cells_by_cell.get(cell)
        if previous is not None and store.canonical(previous) != store.canonical(
            shape
        ):
            raise contract.ContractError(
                f"cell id {cell!r} maps to two shapes; pass an explicit cell"
            )
        cells_by_cell[cell] = shape
        status = _record_status(row)
        median = row.get("median_ms")
        if status == smoke.OK and median in (None, 0):
            status = smoke.ERROR
        merged[(cell, store.config_key(config))] = {
            "cell": cell,
            "config": config,
            "shape": shape,
            "status": status,
            "median_ms": None if median is None else float(median),
            "error": str(row.get("error", ""))[:200],
            "kind": "import",
        }
        imported += 1
        if status == smoke.OK:
            timed += 1

    store.write_jsonl(
        store.cells_path(exp),
        [
            {"cell": cell, "shape": shape}
            for cell, shape in sorted(cells_by_cell.items())
        ],
    )
    store.write_measurements(exp, [merged[key] for key in sorted(merged)])
    print(
        f"imported {imported} rows ({timed} timed) from {source} into {exp}: "
        f"{len(cells_by_cell)} cells",
        file=out,
    )
    return 0
