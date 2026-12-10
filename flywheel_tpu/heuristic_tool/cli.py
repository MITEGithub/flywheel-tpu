"""``python -m flywheel_tpu.heuristic_tool <command>``.

Commands and their exit codes (design section 4):

  list     0, or 2 when the operator contract is incomplete
  smoke    0 even with OOM; 3 when the TPU lock is busy
  measure  0; 4 without this round's smoke
  fit      0; 4 without a successful measurement
  freeze   0 (the design calls this an action, not a command; see README)
  score    0; 1 when a picked config was not measured or did not build
  iterate  0; 5 when the new legal set has an untested config
  write    0; 4 without this round's score, 6 when a marker is missing

``fit``/``iterate``/``list``/``freeze``/``score``/``write`` import the
operator on CPU only (JAX_PLATFORMS=cpu). ``smoke`` and ``measure`` are the
only commands that may claim the TPU.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import traceback

from . import (
    check,
    contract,
    fit,
    freeze,
    ingest,
    measure,
    ops,
    score,
    smoke,
    store,
    writeback,
)

# Note (david): commands that must never claim the TPU. smoke and measure
# run on the machine that has one, so they are not in this set.
CPU_COMMANDS = {
    "list",
    "import",
    "check",
    "fit",
    "freeze",
    "score",
    "iterate",
    "write",
}


def _common() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--op",
        default=argparse.SUPPRESS,
        metavar="OP",
        help=(
            "operator: a built-in name ("
            + ", ".join(ops.names())
            + "), a dotted module (my_pkg.my_op), or a .py path. An external "
            "module must expose a module-level OP (see docs/heuristic_tool.md)"
        ),
    )
    parser.add_argument(
        "--exp",
        default=argparse.SUPPRESS,
        help="experiment directory (default results/<op>_heuristic/<date>)",
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    common = _common()
    parser = argparse.ArgumentParser(
        prog="python -m flywheel_tpu.heuristic_tool",
        description="Maintain block-size heuristic prices for one operator.",
        parents=[common],
    )
    parser.add_argument(
        "--traceback",
        action="store_true",
        help="print the full traceback of an unexpected failure",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, help_text: str) -> argparse.ArgumentParser:
        return sub.add_parser(name, parents=[common], help=help_text)

    p = add("list", "print each shape's legal config count; no compile")
    p.add_argument("--cells", default=None, help="cells JSONL override")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument(
        "--verbose", action="store_true", help="list every legal config"
    )

    p = add("import", "import an existing measurement JSONL into the experiment")
    p.add_argument(
        "--source", required=True, help="measurement JSONL to import"
    )

    p = add("check", "verify a held-out batch is fresh before freezing")
    p.add_argument("--cells", required=True, help="candidate cells JSONL")
    p.add_argument(
        "--seen",
        action="append",
        default=[],
        help="a JSONL whose shapes must not be reused (repeatable)",
    )

    p = add("smoke", "compile every legal config once (TPU)")
    p.add_argument(
        "--cells", default=None, help="cells JSONL override (e.g. held-out)"
    )
    p.add_argument("--lock", default=store.DEFAULT_LOCK)
    p.add_argument("--lock-wait", type=float, default=0.0)
    p.add_argument("--timeout", type=float, default=0.0)
    p.add_argument("--limit", type=int, default=None)

    p = add("measure", "time the configs smoke accepted (TPU)")
    p.add_argument(
        "--cells",
        default=None,
        help="cells JSONL override (measure a held-out batch)",
    )
    p.add_argument(
        "--plan",
        default=None,
        help="explicit {shape, config} plan (JSON or JSONL); skips the "
        "smoke gate and the legal() lattice, for lattice-completeness checks",
    )
    p.add_argument("--lock", default=store.DEFAULT_LOCK)
    p.add_argument("--lock-wait", type=float, default=0.0)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--rounds", type=int, default=5)

    p = add("fit", "solve the prices and write model.json (CPU)")
    p.add_argument(
        "--fail-on-excluded",
        action="store_true",
        help="exit 6 when legal() excludes a measured config that beats "
        "every in-lattice config on that shape",
    )
    p.add_argument(
        "--sweep",
        default=None,
        help="JSON file of {name, overrides} variants; score each by LOSO "
        "and write nothing (no model.json)",
    )
    p = add("freeze", "write frozen_predictions.json for a held-out batch")
    p.add_argument(
        "--cells",
        required=True,
        help="held-out cells JSONL; copied into the experiment",
    )
    add("score", "join the frozen picks to measurements")
    add("iterate", "re-solve prices with new features, no remeasure")
    p = add("write", "replace the price literal between the markers")
    p.add_argument(
        "--yes",
        action="store_true",
        help="I chose write-back for this round",
    )
    p.add_argument(
        "--confirm-over-threshold",
        action="store_true",
        help="second confirmation when max regret is above 2%%",
    )
    p.add_argument("--dry-run", action="store_true")
    return parser


def _list(op, exp, args, out) -> int:
    if getattr(args, "cells", None):
        cells_file = pathlib.Path(args.cells)
        if not cells_file.is_absolute():
            cells_file = store.repo_root() / cells_file
    else:
        cells_file = store.cells_path(exp)
    if not cells_file.exists():
        print(
            f"list: no cells file at {cells_file}; nothing to expand. "
            'Create one JSON object per line: {"cell": "name", "shape": '
            "{...}}",
            file=out,
        )
        return 0
    try:
        cells = store.load_cells(cells_file)
    except ValueError as exc:
        raise contract.ContractError(str(exc)) from exc
    total = 0
    widest = (0, "")
    for row in cells:
        legal = op.legal(row["shape"])
        total += len(legal)
        if len(legal) > widest[0]:
            widest = (len(legal), row["cell"])
        print(f"{row['cell']}: {len(legal)} legal configs", file=out)
        if not legal:
            continue
        if getattr(args, "verbose", False) or len(legal) <= 12:
            for config in legal:
                print(f"    {config}", file=out)
        else:
            print(
                f"    {len(legal)} configs; rerun with --verbose to list them",
                file=out,
            )
    print(
        f"list: {len(cells)} cells, {total} legal configs "
        f"(widest {widest[1]}: {widest[0]}; "
        f"default_config {op.default_config})",
        file=out,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "op"):
        parser.error("--op is required (before or after the command)")
    if args.command in CPU_COMMANDS:
        os.environ["JAX_PLATFORMS"] = "cpu"

    try:
        # validate() may return a wrapper (an operator without features() gets
        # the generic workload basis); every command below must use it.
        op = contract.validate(ops.get(args.op))
        # Default experiment directory uses the operator's own name, not the
        # --op spelling: a .py path would otherwise put slashes in the path.
        exp = store.resolve_exp(getattr(args, "exp", None), op.name)
        cells_override = getattr(args, "cells", None)
        if cells_override:
            cells_override = pathlib.Path(cells_override)
            if not cells_override.is_absolute():
                cells_override = store.repo_root() / cells_override

        if args.command == "list":
            return _list(op, exp, args, sys.stdout)
        if args.command == "import":
            source = pathlib.Path(args.source)
            if not source.is_absolute():
                source = store.repo_root() / source
            return ingest.run(op, exp, source)
        if args.command == "check":
            cells_file = pathlib.Path(args.cells)
            if not cells_file.is_absolute():
                cells_file = store.repo_root() / cells_file
            seen = []
            for name in args.seen:
                path = pathlib.Path(name)
                seen.append(
                    path if path.is_absolute() else store.repo_root() / path
                )
            return check.run(op, exp, cells_file, seen)
        if args.command == "smoke":
            return smoke.run(
                op,
                exp,
                cells_file=cells_override,
                lock_path=args.lock,
                lock_wait=args.lock_wait,
                timeout=args.timeout,
                limit=args.limit,
            )
        if args.command == "measure":
            plan_file = None
            if getattr(args, "plan", None):
                plan_file = pathlib.Path(args.plan)
                if not plan_file.is_absolute():
                    plan_file = store.repo_root() / plan_file
            return measure.run(
                op,
                exp,
                cells_file=cells_override,
                plan_file=plan_file,
                lock_path=args.lock,
                lock_wait=args.lock_wait,
                warmup=args.warmup,
                iters=args.iters,
                rounds=args.rounds,
            )
        if args.command == "fit":
            if getattr(args, "sweep", None):
                sweep_file = pathlib.Path(args.sweep)
                if not sweep_file.is_absolute():
                    sweep_file = store.repo_root() / sweep_file
                spec = store.read_json(sweep_file)
                if spec is None or "variants" not in spec:
                    raise contract.ToolError(
                        f"{sweep_file} has no 'variants' list", 4
                    )
                fit.sweep(op, exp, spec["variants"])
                return 0
            fit.fit(
                op,
                exp,
                strict_lattice=getattr(args, "fail_on_excluded", False),
            )
            return 0
        if args.command == "freeze":
            freeze.run(op, exp, args.cells)
            return 0
        if args.command == "score":
            return score.run(op, exp)
        if args.command == "iterate":
            fit.iterate(op, exp)
            return 0
        if args.command == "write":
            return writeback.run(
                op,
                exp,
                yes=args.yes,
                confirm_over_threshold=args.confirm_over_threshold,
                dry_run=args.dry_run,
            )
        parser.error(f"unknown command {args.command!r}")
    except store.LockUnavailable as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    except contract.ToolError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - the CLI boundary
        if getattr(args, "traceback", False):
            traceback.print_exc()
        else:
            print(
                f"error: {type(exc).__name__}: {exc} "
                "(rerun with --traceback for details)",
                file=sys.stderr,
            )
        return 1
    return 0
