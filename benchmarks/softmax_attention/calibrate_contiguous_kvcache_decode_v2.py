#!/usr/bin/env python3
"""Fresh-cell measurement, fit, freeze and score for contiguous decode v2.

This drives the redesigned contiguous model (see
docs/contiguous_kvcache_heuristic_design.md): items and full fragments price
the kernel's two block paths, and two VMEM-occupancy terms price the staged
cache buffers. It reuses the screening harness of
calibrate_contiguous_kvcache_decode.py: one fresh jit per (cell, config), then
every workload timed on that build, one JSONL line per record so a killed run
resumes.

Modes:
  plan    host; write the fit and held-out cell specs, workloads and lattices.
  sweep   TPU; measure every legal config at every workload of one group.
  fit     host; nonnegative relative-error LSQ over the exact per-row
          features, with LOSO on the exact and deployment (prior-expected)
          ranking paths, reported for the acceptance prior@cap workload and
          the out-of-prior stress workloads.
  freeze  host; write the held-out picks and their sha256 before measuring.
  score   host; per-workload regret against the measured full-lattice oracle.

Acceptance is pre-registered: the deployment prior workload (prior@cap) is
the acceptance set; the eight uniform/spiky/longtail/pareto quarter/half
workloads are out-of-prior diagnostics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys
import time

from benchmarks.softmax_attention.calibrate_contiguous_kvcache_decode import (
    CASES,
    Cell,
    Config,
    Harness,
    cells_from_spec,
    read_jsonl,
    workload_summary,
)
from flywheel_tpu.softmax_attention.config import vmem_limit_bytes
from flywheel_tpu.softmax_attention.kernels.decode import (
    kvcache_config_vmem_bytes,
)
from flywheel_tpu.softmax_attention.kvcache_decode_calibration import (
    NUM_KV_STAGES,
    ContiguousKvcacheCostConstants,
    contiguous_candidate_configs,
    prior_contiguous_occupancy_terms,
)

# Fresh shapes, disjoint from H1-H10 (the consumed held-outs), the screening
# cells S1-S6 and from each other. (name, query heads, kv heads, head_dim,
# batch, capacity).
FIT_CELLS = (
    ("F1", 8, 2, 128, 16, 4096),
    ("F2", 16, 8, 128, 32, 2048),
    ("F3", 4, 4, 256, 8, 8192),
    ("F4", 32, 8, 128, 8, 8192),
    ("F5", 16, 16, 256, 4, 2048),
    ("F6", 8, 4, 256, 16, 4096),
    ("F7", 8, 8, 128, 16, 32768),
    ("F8", 4, 2, 128, 2, 2048),
    # 2026-12-03 stability cells. G6/G7/G8 replace the three most sensitive
    # fit cells (F8/F5/F7) with fresh static shapes, so the occupancy
    # coefficients do not rest on one cell each. Disjoint from F1-F8 and
    # from the unburned held-out V1-V5.
    ("G6", 4, 2, 128, 8, 4096),
    ("G7", 16, 16, 128, 4, 4096),
    ("G8", 8, 8, 128, 8, 32768),
)

HELDOUT_CELLS = (
    ("V1", 8, 8, 256, 32, 4096),
    ("V2", 16, 2, 128, 64, 8192),
    ("V3", 16, 16, 256, 16, 16384),
    ("V4", 32, 16, 128, 32, 2048),
    ("V5", 4, 4, 128, 128, 4096),
)

ACCEPTANCE_WORKLOAD = "prior@cap"
TERMS = ("items", "full", "occ_item", "occ_stage")


def lattice(cell: Cell) -> tuple[Config, ...]:
    constants = ContiguousKvcacheCostConstants(
        c_item=0.0,
        c_full_fragment=0.0,
        c_partial_fragment=0.0,
        c_key=0.0,
    )
    return tuple(
        Config(block, compute, NUM_KV_STAGES)
        for block, compute in contiguous_candidate_configs(
            batch=cell.batch,
            capacity=cell.capacity,
            num_query_heads=cell.heads,
            num_kv_heads=cell.heads_k,
            head_dim=cell.head_dim,
            kv_itemsize=2,
            constants=constants,
        )
    )


def group_specs(name: str) -> tuple:
    if name == "fit":
        return FIT_CELLS
    if name == "heldout":
        return HELDOUT_CELLS
    raise SystemExit(f"unknown group {name!r}")


def cell_cases(cell: Cell):
    """The group's workloads, from the shared screening generator."""
    from benchmarks.softmax_attention.calibrate_contiguous_kvcache_decode import (
        cases_for,
    )

    return cases_for(cell)


def plan(args) -> None:
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = {}
    for group in ("fit", "heldout"):
        cells = cells_from_spec(group_specs(group))
        entries = []
        for cell in cells:
            cases = cell_cases(cell)
            entries.append({
                "cell": cell.name,
                "shape": {
                    "heads": cell.heads,
                    "heads_k": cell.heads_k,
                    "head_dim": cell.head_dim,
                    "batch": cell.batch,
                    "capacity": cell.capacity,
                },
                "configs": [list(config.key) for config in lattice(cell)],
                "workloads": [
                    {
                        "id": f"{pattern}@{scale}",
                        "summary": workload_summary(tuple(lengths)),
                        "lengths": list(lengths),
                    }
                    for pattern, scale, lengths in cases
                ],
            })
        payload[group] = entries
        total = sum(len(entry["configs"]) for entry in entries)
        print(f"{group}: {len(entries)} cells, {total} configs", flush=True)
    path = out / "cells.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"cells.json sha256 {digest}", flush=True)


def sweep(args) -> None:
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.group}.jsonl"
    done = read_jsonl(path)
    cells = cells_from_spec(group_specs(args.group))
    harness = Harness()
    started = time.perf_counter()
    compiles = len({
        (record.get("cell"), tuple(record["config"]))
        for record in done.values()
        if "config" in record
    })
    for cell in cells:
        cases = cell_cases(cell)
        for config in lattice(cell):
            pending = []
            for pattern, scale, lengths in cases:
                key = (
                    f"{cell.name}|{pattern}@{scale}"
                    f"|{config.block}:{config.compute}:{config.stages}"
                )
                if key not in done:
                    pending.append((pattern, scale, lengths, key))
            if not pending:
                continue
            if args.max_compiles and compiles >= args.max_compiles:
                print("compile budget reached", flush=True)
                return
            if args.max_seconds and (
                time.perf_counter() - started >= args.max_seconds
            ):
                print("time budget reached", flush=True)
                return
            records = harness.measure(
                cell, config, [(p, s, v) for p, s, v, _ in pending]
            )
            by_id = {f"{p}@{s}": list(v) for p, s, v in cases}
            for record, (pattern, scale, _, key) in zip(records, pending):
                # The vector is the row's total length including the new
                # token, which is exactly what the cost model reads.
                record["lengths_vector"] = by_id[f"{pattern}@{scale}"]
                record["key"] = key
                with path.open("a", encoding="utf-8") as sink:
                    sink.write(json.dumps(record) + "\n")
                done[key] = record
            compiles += 1
            print(
                f"{cell.name} {config.key}"
                f" status={records[0].get('status')}"
                f" times={[round(r.get('median_ms', 0.0), 4) for r in records]}",
                flush=True,
            )
    print(f"measured {compiles} configs", flush=True)


def row_terms(
    total_lengths, block_kv: int, compute_block: int
) -> tuple[float, float]:
    """Exact (items, full fragments) of one vector.

    A row's partial-block fragments and computed keys are no longer selection
    terms of the occupancy model; only the item count and the straight-line
    full-fragment count enter it.
    """
    items = full = 0.0
    for total in total_lengths:
        count = math.ceil(total / block_kv)
        fragments = math.ceil(total / compute_block)
        remainder = total - (count - 1) * block_kv
        part = math.ceil(remainder / compute_block)
        items += count
        full += fragments - part
    return items, full


def occupancy_fraction(block_kv: int, compute_block: int, record: dict) -> float:
    """The kernel's VMEM scratch over the chip limit, a static shape function."""
    return kvcache_config_vmem_bytes(
        block_kv,
        compute_block,
        NUM_KV_STAGES,
        1,
        num_query_heads=record["hq"],
        num_kv_heads=record["hk"],
        head_dim=record["head_dim"],
        kv_itemsize=2,
        batch=record["batch"],
    ) / vmem_limit_bytes()


def occupancy_features(
    items: float, block_kv: int, occurrence: float, *, batch: int, heads_k: int
) -> tuple[float, float]:
    """(occ_item, occ_stage) from an exact or prior-mean item count."""
    return (
        items * occurrence / batch,
        block_kv * items * occurrence * heads_k,
    )


def design_row(record: dict) -> dict | None:
    if record.get("status") != "ok" or "median_ms" not in record:
        return None
    block, compute, stages = record["config"]
    if stages != NUM_KV_STAGES:
        return None
    total_lengths = record.get("lengths_vector")
    if not total_lengths:
        return None
    items, full = row_terms(total_lengths, block, compute)
    occurrence = occupancy_fraction(block, compute, record)
    occ_item, occ_stage = occupancy_features(
        items,
        block,
        occurrence,
        batch=record["batch"],
        heads_k=record["hk"],
    )
    return {
        "cell": record["cell"],
        "cell_key": (
            record["cell"], record["hq"], record["hk"], record["head_dim"],
            record["batch"], record["capacity"],
        ),
        "workload": record["workload"],
        "block": block,
        "compute": compute,
        "time": record["median_ms"],
        "features": [items, full, occ_item, occ_stage],
    }


def load_rows(path: pathlib.Path) -> list[dict]:
    rows = []
    for record in read_jsonl(path).values():
        row = design_row(record)
        if row is not None:
            rows.append(row)
    return rows


def nnls_relative(rows: list[dict], features=None) -> dict:
    """Nonnegative relative-error least squares with ridge 1e-8.

    Each row's design and label are divided by its measured time, so the
    residual is the relative time error. The ridge rows keep the solve
    proper when a column is nearly zero.
    """
    import numpy as np
    from scipy.optimize import nnls

    columns = features or list(range(4))
    matrix = np.asarray(
        [[row["features"][i] for i in columns] for row in rows], float
    )
    target = np.asarray([row["time"] for row in rows], float)
    scaled = np.hstack([matrix, np.ones((len(rows), 1))]) / target[:, None]
    scaled[:, -1] = 1.0
    design = scaled[:, :-1]
    label = scaled[:, -1]
    scale = np.maximum(np.abs(design).max(axis=0), 1e-12)
    ridge = math.sqrt(1e-8)
    augmented = np.vstack([design / scale, ridge * np.eye(design.shape[1])])
    weights, _ = nnls(augmented, np.concatenate([label, np.zeros(design.shape[1])]))
    beta = weights / scale
    return {
        "beta": beta,
        "terms": [TERMS[i] for i in columns],
        "condition": float(np.linalg.cond(design / scale)),
    }


def predict(row: dict, beta, deployment_features=None) -> float:
    features = deployment_features if deployment_features is not None else row["features"]
    return float(sum(b * f for b, f in zip(beta, features)))


def grouped(rows: list[dict]):
    groups = {}
    for row in rows:
        groups.setdefault(row["cell_key"], []).append(row)
    return groups


def rank_regrets(
    groups, beta, feature_fn=None, cells=None
) -> list[dict]:
    """Per (cell, workload) regret of the cost-model argmin vs measured best."""
    out = []
    for key, group in groups.items():
        if cells is not None and key[0] not in cells:
            continue
        by_workload = {}
        for row in group:
            by_workload.setdefault(row["workload"], []).append(row)
        for workload, candidates in by_workload.items():
            if len(candidates) < 2:
                continue
            oracle = min(row["time"] for row in candidates)
            def cost(row):
                features = feature_fn(row) if feature_fn else row["features"]
                return float(sum(b * f for b, f in zip(beta, features)))
            pick = min(candidates, key=cost)
            out.append({
                "cell": key[0],
                "workload": workload,
                "block": pick["block"],
                "compute": pick["compute"],
                "regret": pick["time"] / oracle - 1.0,
            })
    return out


def summarize(regrets: list[dict]) -> dict:
    if not regrets:
        return {}
    values = [item["regret"] for item in regrets]
    return {
        "n": len(values),
        "mean": sum(values) / len(values),
        "max": max(values),
        "exact": sum(value < 1e-9 for value in values),
    }


def expected_feature_map(groups) -> dict[int, list[float]]:
    """Deployment (prior-expected) features for every measured row."""
    expected = {}
    for key, group in groups.items():
        _, heads, heads_k, head_dim, batch, capacity = key
        for row in group:
            expected[id(row)] = list(prior_contiguous_occupancy_terms(
                row["block"],
                row["compute"],
                batch=batch,
                capacity=capacity,
                num_query_heads=heads,
                num_kv_heads=heads_k,
                head_dim=head_dim,
                kv_itemsize=2,
            ))
    return expected


def with_features(rows: list[dict], features_fn) -> list[dict]:
    return [dict(row, features=features_fn(row)) for row in rows]


def fit_path(groups, expected, target: str) -> dict:
    """One pre-declared fit variant and its deployment-path LOSO."""
    rows = [row for group in groups.values() for row in group]
    if target == "exact":
        design = rows
    else:
        design = with_features(rows, lambda row: expected[id(row)])
    model = nnls_relative(design)
    beta = [float(value) for value in model["beta"]]
    deployment = rank_regrets(
        groups, beta, feature_fn=lambda row: expected[id(row)]
    )
    loso = []
    for held in groups:
        train = [
            row for key, group in groups.items() if key != held
            for row in group
        ]
        if len(train) < 5:
            continue
        if target == "expected":
            train = with_features(train, lambda row: expected[id(row)])
        local = nnls_relative(train)
        local_beta = [float(value) for value in local["beta"]]
        loso.extend(rank_regrets(
            {held: groups[held]}, local_beta,
            feature_fn=lambda row: expected[id(row)],
        ))
    mape = sum(
        abs(predict(row, beta, expected[id(row)]) - row["time"]) / row["time"]
        for row in rows
    ) / len(rows)

    def split(regrets):
        acceptance = [
            item for item in regrets
            if item["workload"] == ACCEPTANCE_WORKLOAD
        ]
        stress = [
            item for item in regrets
            if item["workload"] != ACCEPTANCE_WORKLOAD
        ]
        return acceptance, stress

    deployment_acceptance, deployment_stress = split(deployment)
    loso_acceptance, loso_stress = split(loso)
    return {
        "target": target,
        "model": model,
        "beta": beta,
        "deployment_regret": summarize(deployment),
        "loso_deployment_regret": summarize(loso),
        "acceptance_regret": summarize(deployment_acceptance),
        "stress_regret": summarize(deployment_stress),
        "loso_acceptance_regret": summarize(loso_acceptance),
        "loso_stress_regret": summarize(loso_stress),
        "mape": mape,
    }


def fit(args) -> None:
    path = pathlib.Path(args.results)
    rows = load_rows(path)
    print(f"{len(rows)} fit rows")
    groups = grouped(rows)
    for key, group in sorted(groups.items()):
        print(f"  {key[0]}: {len(group)} rows, {len({r['workload'] for r in group})} workloads")
    expected = expected_feature_map(groups)

    variants = {
        target: fit_path(groups, expected, target)
        for target in ("exact", "expected")
    }
    for target, result in variants.items():
        print(
            f"{target}-fit: cond {result['model']['condition']:.2f}"
            f" MAPE {100 * result['mape']:.2f}%"
            f" acceptance {result['acceptance_regret']}"
            f" stress {result['stress_regret']}"
            f" LOSO acceptance {result['loso_acceptance_regret']}"
            f" LOSO stress {result['loso_stress_regret']}"
        )
        for name, value in zip(result["model"]["terms"], result["beta"]):
            print(f"  {name} = {value:.6e}")

    # Pre-registered selection: smallest LOSO deployment max, then mean.
    def key(item):
        loso = item[1]["loso_deployment_regret"]
        return (loso.get("max", float("inf")), loso.get("mean", float("inf")))

    target, chosen = min(variants.items(), key=key)
    beta = chosen["beta"]
    exact_regrets = rank_regrets(groups, beta)
    print(
        f"chosen fit target {target};"
        f" in-sample deployment {chosen['deployment_regret']};"
        f" exact {summarize(exact_regrets)}"
    )

    payload = {
        "terms": chosen["model"]["terms"],
        "coefficients": beta,
        "fit_target": target,
        "condition": chosen["model"]["condition"],
        "fit_rows": len(rows),
        "fit_cells": [key for key in groups],
        "mape": chosen["mape"],
        "exact_regret": summarize(exact_regrets),
        "deployment_regret": chosen["deployment_regret"],
        "loso_deployment_regret": chosen["loso_deployment_regret"],
        "acceptance_regret": chosen["acceptance_regret"],
        "stress_regret": chosen["stress_regret"],
        "loso_acceptance_regret": chosen["loso_acceptance_regret"],
        "loso_stress_regret": chosen["loso_stress_regret"],
        "variants": {
            name: {
                "coefficients": result["beta"],
                "condition": result["model"]["condition"],
                "mape": result["mape"],
                "deployment_regret": result["deployment_regret"],
                "loso_deployment_regret": result["loso_deployment_regret"],
                "acceptance_regret": result["acceptance_regret"],
                "stress_regret": result["stress_regret"],
                "loso_acceptance_regret": result["loso_acceptance_regret"],
                "loso_stress_regret": result["loso_stress_regret"],
            }
            for name, result in variants.items()
        },
        "fit_file": str(path),
    }
    out = pathlib.Path(args.model)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")


def constants_from(model_path: pathlib.Path) -> ContiguousKvcacheCostConstants:
    payload = json.loads(model_path.read_text(encoding="utf-8"))
    values = dict(zip(payload["terms"], payload["coefficients"]))
    return ContiguousKvcacheCostConstants(
        c_item=values["items"],
        c_full_fragment=values["full"],
        c_partial_fragment=0.0,
        c_key=0.0,
        c_occ_item=values["occ_item"],
        c_occ_stage=values["occ_stage"],
        calibrated_on="TPU v6e bfloat16, contiguous decode v2 occupancy, 2026-12-03",
    )


def freeze(args) -> None:
    results = pathlib.Path(args.heldout_results)
    if results.exists() and results.stat().st_size:
        raise SystemExit(
            f"refusing to freeze: {results} already exists; held-out is burned"
        )
    constants = constants_from(pathlib.Path(args.model))
    cells = cells_from_spec(HELDOUT_CELLS)
    predictions = []
    for cell in cells:
        scored = []
        for config in lattice(cell):
            items, full, occ_item, occ_stage = prior_contiguous_occupancy_terms(
                config.block, config.compute,
                batch=cell.batch, capacity=cell.capacity,
                num_query_heads=cell.heads,
                num_kv_heads=cell.heads_k,
                head_dim=cell.head_dim,
                kv_itemsize=2,
            )
            cost = (
                constants.c_item * items
                + constants.c_full_fragment * full
                + constants.c_occ_item * occ_item
                + constants.c_occ_stage * occ_stage
            )
            scored.append((cost, config))
        pick = min(scored, key=lambda item: (item[0], -item[1].block, -item[1].compute))
        predictions.append({
            "cell": cell.name,
            "shape": list(cell.shape),
            "pick": list(pick[1].key),
            "cost": pick[0],
            "ranked": [
                {"config": list(config.key), "cost": cost}
                for cost, config in sorted(scored, key=lambda item: item[0])
            ],
        })
        print(f"{cell.name} pick {pick[1].key} cost {pick[0]:.6e}")
    out = pathlib.Path(args.predictions)
    out.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps({"frozen_unix": time.time(), "predictions": predictions}, indent=2)
    out.write_text(body + "\n", encoding="utf-8")
    print(f"predictions sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}")


def score(args) -> None:
    predictions = json.loads(pathlib.Path(args.predictions).read_text())
    picks = {entry["cell"]: tuple(entry["pick"]) for entry in predictions["predictions"]}
    records = read_jsonl(pathlib.Path(args.results))
    by_cell_workload = {}
    for record in records.values():
        if record.get("status") != "ok" or "median_ms" not in record:
            continue
        key = (record["cell"], record["workload"])
        by_cell_workload.setdefault(key, []).append(record)
    rows = []
    for (cell, workload), group in by_cell_workload.items():
        if cell not in picks:
            continue
        oracle_record = min(group, key=lambda r: r["median_ms"])
        chosen = [r for r in group if tuple(r["config"]) == picks[cell]]
        if not chosen:
            rows.append({"cell": cell, "workload": workload, "status": "not_measured"})
            continue
        rows.append({
            "cell": cell,
            "workload": workload,
            "pick": list(picks[cell]),
            "oracle": list(oracle_record["config"]),
            "oracle_ms": oracle_record["median_ms"],
            "pick_ms": chosen[0]["median_ms"],
            "regret": chosen[0]["median_ms"] / oracle_record["median_ms"] - 1.0,
        })
    acceptance = [row for row in rows if row.get("workload") == ACCEPTANCE_WORKLOAD and "regret" in row]
    stress = [row for row in rows if row.get("workload") != ACCEPTANCE_WORKLOAD and "regret" in row]
    expected_cells = {spec[0] for spec in HELDOUT_CELLS}
    missing = sorted(
        expected_cells - {row["cell"] for row in acceptance}
    )
    payload = {
        "acceptance_workload": ACCEPTANCE_WORKLOAD,
        "acceptance": summarize(acceptance),
        "stress": summarize(stress),
        "missing_acceptance_cells": missing,
        "complete": not missing,
        "rows": rows,
    }
    print(json.dumps({k: v for k, v in payload.items() if k != "rows"}, indent=2))
    for row in rows:
        print(
            f"  {row['cell']:>3} {row['workload']:<18}"
            f" pick {row.get('pick')} oracle {row.get('oracle')}"
            f" regret {100 * row.get('regret', float('nan')):.3f}%"
            f" {row.get('status', '')}"
        )
    out = pathlib.Path(args.score)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--out", required=True)
    p.set_defaults(func=plan)
    p = sub.add_parser("sweep")
    p.add_argument("--group", choices=("fit", "heldout"), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument("--max-compiles", type=int, default=0)
    p.set_defaults(func=sweep)
    p = sub.add_parser("fit")
    p.add_argument("--results", required=True)
    p.add_argument("--model", required=True)
    p.set_defaults(func=fit)
    p = sub.add_parser("freeze")
    p.add_argument("--model", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--heldout-results", required=True)
    p.set_defaults(func=freeze)
    p = sub.add_parser("score")
    p.add_argument("--results", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--score", required=True)
    p.set_defaults(func=score)
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
