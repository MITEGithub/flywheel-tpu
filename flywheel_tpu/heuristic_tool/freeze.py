"""Write the held-out picks before their batch is measured.

The design makes freezing an action, not a command: it happens after ``fit``
and before the held-out measurement. This module exposes it as ``freeze`` so
the workflow is scriptable, but the rule is unchanged: the picks are on disk,
with their sha256, before a single held-out time is taken.

A held-out shape may not appear in the fit set (cells.jsonl) or in
burned_cells.json. The frozen file carries a digest of its own predictions so
``score`` can tell whether someone edited them after freezing.
"""

from __future__ import annotations

from typing import Any

from . import contract, store


def _heldout_core(payload: dict) -> dict:
    """The part of the frozen file that its payload digest covers."""
    return {
        "model_sha256": payload["model_sha256"],
        "predictions": payload["predictions"],
        "cells": payload["cells"],
    }


def build(
    op: Any, exp: Any, heldout_cells: list[dict], model: dict
) -> dict:
    weights = model["weights"]
    fit_cells = set()
    cells_file = store.cells_path(exp)
    if cells_file.exists():
        fit_cells = {
            store.canonical(row["shape"]) for row in store.load_cells(cells_file)
        }
    burned = store.load_burned(store.burned_path(exp))

    collisions: list[str] = []
    for row in heldout_cells:
        cell = row["cell"]
        if store.canonical(row["shape"]) in fit_cells:
            collisions.append(f"{cell}: already in the fit set")
        if cell in burned:
            collisions.append(f"{cell}: already burned")
    if collisions:
        raise contract.ToolError(
            "held-out cells overlap the fit set or burned cells:\n  "
            + "\n  ".join(collisions),
            2,
        )

    predictions: dict[str, Any] = {}
    cells: dict[str, dict] = {}
    for row in heldout_cells:
        cell, shape = row["cell"], row["shape"]
        pick, ranked = contract.predicted_pick(op, weights, shape)
        predictions[cell] = pick
        cells[cell] = {
            "shape": shape,
            "legal": [
                contract.config_as_list(config)
                for config in op.legal(shape)
            ],
            "cost_order": [
                {"config": config, "cost": float(cost)}
                for config, cost in ranked
            ],
            "infeasible": pick is None,
        }

    payload = {
        "frozen_at_utc": store.utc_now(),
        "model_sha256": store.sha256_file(store.model_path(exp)),
        "op": op.name,
        "chip": op.chip_dtype_key[0],
        "dtype": op.chip_dtype_key[1],
        "predictions": predictions,
        "cells": cells,
    }
    payload["payload_sha256"] = store.sha256_json(_heldout_core(payload))
    return payload


def run(
    op: Any, exp: Any, heldout_file, *, out=None
) -> dict:
    import sys as _sys

    out = out or _sys.stdout
    import pathlib

    heldout_file = pathlib.Path(heldout_file)
    model = store.read_json(store.model_path(exp))
    if model is None:
        raise contract.ToolError(
            f"no model.json at {store.model_path(exp)}; run `fit` first", 4
        )
    weights = model.get("weights") or {}
    missing = [key for key in op.feature_keys if key not in weights]
    if missing:
        raise contract.ContractError(
            f"model.json is missing weights {missing}"
        )
    if not heldout_file.exists():
        raise contract.ToolError(
            f"no held-out cells file at {heldout_file}", 2
        )
    try:
        heldout_cells = store.load_cells(heldout_file)
    except ValueError as exc:
        raise contract.ToolError(str(exc), 2) from exc
    if not heldout_cells:
        raise contract.ToolError(
            f"{heldout_file} has no held-out cells", 2
        )

    payload = build(op, exp, heldout_cells, model)
    store.write_jsonl(store.heldout_cells_path(exp), heldout_cells)
    frozen = store.frozen_path(exp)
    store.write_json(frozen, payload)

    file_sha = store.sha256_file(frozen)
    print(
        f"froze {len(heldout_cells)} held-out cells -> {frozen}",
        file=out,
    )
    print(f"payload sha256: {payload['payload_sha256']}", file=out)
    print(f"file sha256:    {file_sha}", file=out)
    for cell, pick in payload["predictions"].items():
        print(f"  {cell}: {pick}", file=out)
    return payload
