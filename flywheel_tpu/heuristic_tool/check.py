"""Check a held-out candidate batch before it is frozen or measured.

Choosing a fresh batch used to mean eyeballing ``shape_key`` strings against
old measurement logs by hand. That is exactly how a burned shape gets reused.
``check`` compares each candidate's canonical shape against:

  * the experiment's fit set (``cells.jsonl``);
  * the experiment's burned cells;
  * every ``--seen`` JSONL (a screen/held-out log or a cells file).

It also reports a candidate with no legal config. Exit 0 means the batch is
safe to freeze; exit 1 means at least one shape was seen or has no legal
config. Nothing is written.
"""

from __future__ import annotations

import pathlib
from typing import Any

from . import contract, store


def _shapes_in(path: pathlib.Path) -> dict[str, str]:
    """canonical shape -> a readable provenance label."""
    rows, problems = store.read_jsonl(path)
    if problems:
        raise contract.ContractError("; ".join(problems))
    out: dict[str, str] = {}
    for row in rows:
        shape = row.get("shape")
        if isinstance(shape, dict) and shape:
            out.setdefault(
                store.canonical(shape),
                row.get("cell") or row.get("shape_key") or path.name,
            )
    return out


def run(
    op: Any,
    exp: pathlib.Path,
    cells_file: pathlib.Path,
    seen_files: list[pathlib.Path],
    *,
    out=None,
) -> int:
    import sys as _sys

    out = out or _sys.stdout
    if not cells_file.exists():
        raise contract.ToolError(f"no candidate cells at {cells_file}", 2)
    try:
        candidates = store.load_cells(cells_file)
    except ValueError as exc:
        raise contract.ToolError(str(exc), 2) from exc
    if not candidates:
        raise contract.ToolError(f"{cells_file} has no cells", 2)

    seen: dict[str, str] = {}
    if store.cells_path(exp).exists():
        for key, label in _shapes_in(store.cells_path(exp)).items():
            seen.setdefault(key, f"fit set ({label})")
    for path in seen_files:
        if not path.exists():
            raise contract.ToolError(f"no --seen file at {path}", 2)
        for key, label in _shapes_in(path).items():
            seen.setdefault(key, f"{path.name}:{label}")
    burned = store.load_burned(store.burned_path(exp))

    problems = 0
    duplicate: dict[str, int] = {}
    for row in candidates:
        shape, cell = row["shape"], row["cell"]
        key = store.canonical(shape)
        duplicate[key] = duplicate.get(key, 0) + 1
        provenance = seen.get(key)
        legal = op.legal(shape)
        if provenance is not None:
            print(f"SEEN      {cell}: also in {provenance}", file=out)
            problems += 1
        if cell in burned:
            print(f"BURNED    {cell}: id is in burned_cells.json", file=out)
            problems += 1
        if not legal:
            print(f"NO-LEGAL  {cell}: legal() returned nothing", file=out)
            problems += 1
    for key, count in duplicate.items():
        if count > 1:
            print(f"DUPLICATE {key}: appears {count} times", file=out)
            problems += 1

    total = sum(len(op.legal(row["shape"])) for row in candidates)
    print(
        f"check: {len(candidates)} candidate cells, {total} legal configs, "
        f"{len(seen)} seen shapes, {problems} problem(s)",
        file=out,
    )
    if not problems:
        print("check: batch is fresh; safe to freeze", file=out)
    return 1 if problems else 0
