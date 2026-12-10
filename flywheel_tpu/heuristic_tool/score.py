"""Join the frozen picks to the held-out measurements.

``score`` never refits. It checks the frozen file's digest and the model it
was frozen against, then for every held-out cell compares the predicted
config's measured time with the fastest measured legal config on that shape.

If a predicted config was never measured, or the build failed, the cell goes
to ``failures``, the command exits 1, and no percentage is printed: one
missing cell must not be hidden inside an average. A complete round writes
scores.json and burns its cells; burned cells can never be a fresh held-out
batch again (they can still be re-scored against the same frozen file).
"""

from __future__ import annotations

from typing import Any

from . import contract, smoke, store

SUGGESTED_MAX_REGRET = 0.02


def _failures_message(failures: list[dict]) -> str:
    lines = [
        f"score: {len(failures)} cell(s) could not be scored; no percentage:"
    ]
    for failure in failures:
        lines.append(
            f"  {failure['cell']}: {failure['reason']} "
            f"(config={failure.get('config')})"
        )
    return "\n".join(lines)


def run(op: Any, exp: Any, *, out=None) -> int:
    import sys as _sys

    out = out or _sys.stdout
    frozen_file = store.frozen_path(exp)
    frozen = store.read_json(frozen_file)
    if frozen is None:
        raise contract.ToolError(
            f"no frozen predictions at {frozen_file}; run `freeze` before "
            "measuring the held-out batch",
            2,
        )
    core = {
        "model_sha256": frozen.get("model_sha256"),
        "predictions": frozen.get("predictions"),
        "cells": frozen.get("cells"),
    }
    if store.sha256_json(core) != frozen.get("payload_sha256"):
        raise contract.ToolError(
            "frozen_predictions.json payload sha256 does not match; the picks "
            "changed after they were frozen",
            2,
        )
    model = store.read_json(store.model_path(exp))
    if model is None:
        raise contract.ToolError(
            f"no model.json at {store.model_path(exp)}", 2
        )
    model_sha = store.sha256_file(store.model_path(exp))
    if model_sha != frozen.get("model_sha256"):
        raise contract.ToolError(
            "model.json changed after the predictions were frozen; freeze a "
            "new batch against this model (the old score is not this round's)",
            2,
        )

    measurements, bad = store.measurement_map(exp)
    if bad:
        raise contract.ToolError("; ".join(bad), 2)
    smoke_table, _ = store.smoke_map(store.smoke_path(exp))
    smoke_present = store.smoke_path(exp).exists()
    weights = model["weights"]

    scored: list[dict] = []
    failures: list[dict] = []
    cost_pairs: list[tuple[float, float]] = []
    for cell, frozen_cell in frozen["cells"].items():
        shape = frozen_cell["shape"]
        predicted = frozen["predictions"].get(cell)
        legal = op.legal(shape)
        legal_keys = {store.config_key(config): config for config in legal}
        if predicted is None:
            failures.append(
                {
                    "cell": cell,
                    "config": None,
                    "reason": "no legal config on this shape",
                }
            )
            continue
        key = store.config_key(predicted)
        if key not in legal_keys:
            failures.append(
                {
                    "cell": cell,
                    "config": predicted,
                    "reason": "predicted config is no longer legal",
                }
            )
            continue
        record = measurements.get((cell, key))
        if record is None:
            failures.append(
                {
                    "cell": cell,
                    "config": predicted,
                    "reason": "predicted config was never measured",
                }
            )
            continue
        if record.get("status") != smoke.OK or record.get("median_ms") in (
            None,
            0,
        ):
            failures.append(
                {
                    "cell": cell,
                    "config": predicted,
                    "reason": f"predicted config did not compile/run "
                    f"({record.get('status')})",
                }
            )
            continue
        if smoke_present:
            smoke_record = smoke_table.get((cell, key))
            if smoke_record is not None and (
                smoke_record.get("status") != smoke.OK
            ):
                failures.append(
                    {
                        "cell": cell,
                        "config": predicted,
                        "reason": "predicted config failed smoke",
                    }
                )
                continue

        # Oracle: fastest measured legal config whose build is known good.
        measured_legal = []
        for other_key, other_config in legal_keys.items():
            other = measurements.get((cell, other_key))
            if other is None or other.get("status") != smoke.OK:
                continue
            if other.get("median_ms") in (None, 0):
                continue
            if smoke_present:
                smoke_record = smoke_table.get((cell, other_key))
                if smoke_record is not None and (
                    smoke_record.get("status") != smoke.OK
                ):
                    continue
            measured_legal.append((other_config, float(other["median_ms"])))
        if not measured_legal:
            failures.append(
                {
                    "cell": cell,
                    "config": predicted,
                    "reason": "no legal config on this shape has a good "
                    "measurement",
                }
            )
            continue
        oracle_config, oracle_ms = min(
            measured_legal, key=lambda item: item[1]
        )
        pick_ms = float(record["median_ms"])
        # Deployment boundary: the cost/rank report describes the cost the
        # deployed heuristic uses, so these calls keep the default
        # selection=True and take predict_features when the operator has it.
        # They do not choose the pick (that is frozen), but the comparison is
        # a scoring output, not a fit diagnostic, so the length prior applies.
        cost_pick = contract.predicted_cost(op, weights, shape, predicted)
        cost_oracle = contract.predicted_cost(
            op, weights, shape, oracle_config
        )
        cost_pairs.append((cost_pick, pick_ms))
        cost_pairs.extend(
            (
                contract.predicted_cost(op, weights, shape, other_config),
                other_ms,
            )
            for other_config, other_ms in measured_legal
        )
        scored.append(
            {
                "cell": cell,
                "shape": shape,
                "config": predicted,
                "measured_ms": pick_ms,
                "oracle_config": oracle_config,
                "oracle_ms": oracle_ms,
                "regret": pick_ms / oracle_ms - 1.0,
                "model_cost": cost_pick,
                "oracle_model_cost": cost_oracle,
                "cost_ratio": cost_pick / cost_oracle if cost_oracle else None,
                "time_ratio": pick_ms / oracle_ms,
            }
        )

    # Round 5: per-cell model cost vs measured time. The prices are unitless,
    # so a single through-origin scale over every measured legal config of
    # this batch turns cost into milliseconds. A cell whose cost ratio and
    # time ratio disagree is a ranking failure; one whose price error is large
    # while the ratio agrees is a pricing (level) error.
    scale = None
    if cost_pairs:
        denominator = sum(cost * cost for cost, _ in cost_pairs)
        if denominator:
            scale = (
                sum(cost * ms for cost, ms in cost_pairs) / denominator
            )
    if scale:
        for item in scored:
            item["predicted_ms"] = scale * item["model_cost"]
            item["oracle_predicted_ms"] = scale * item["oracle_model_cost"]
            item["price_error"] = (
                item["predicted_ms"] / item["measured_ms"] - 1.0
            )
            item["oracle_price_error"] = (
                item["oracle_predicted_ms"] / item["oracle_ms"] - 1.0
            )
            item["rank_agrees"] = (
                (item["cost_ratio"] - 1.0) * (item["time_ratio"] - 1.0) >= 0
            )

    if not scored and not failures:
        raise contract.ToolError(
            "frozen_predictions.json has no cells to score", 2
        )
    payload = {
        "op": op.name,
        "chip": op.chip_dtype_key[0],
        "dtype": op.chip_dtype_key[1],
        "model_sha256": model_sha,
        "frozen_file_sha256": store.sha256_file(frozen_file),
        "frozen_payload_sha256": frozen.get("payload_sha256"),
        "evaluated_at_utc": store.utc_now(),
        "mean_regret": None,
        "max_regret": None,
        "mean_regret_percent": None,
        "max_regret_percent": None,
        "exact": 0,
        "suggested_max_regret": SUGGESTED_MAX_REGRET,
        "within_suggestion": None,
        "cells": scored,
        "failures": failures,
    }
    if scored and not failures:
        regrets = [item["regret"] for item in scored]
        payload.update(
            {
                "mean_regret": float(sum(regrets) / len(regrets)),
                "max_regret": float(max(regrets)),
                "mean_regret_percent": float(
                    sum(regrets) / len(regrets) * 100
                ),
                "max_regret_percent": float(max(regrets) * 100),
                "exact": int(sum(1 for value in regrets if value <= 1e-9)),
                "within_suggestion": max(regrets) <= SUGGESTED_MAX_REGRET,
            }
        )
        if scale:
            errors = [
                abs(item["price_error"]) for item in scored
            ]
            payload["cost_vs_time"] = {
                "scale_ms_per_cost": scale,
                "mean_abs_price_error": float(sum(errors) / len(errors)),
                "max_abs_price_error": float(max(errors)),
                "rank_agrees": int(
                    sum(1 for item in scored if item["rank_agrees"])
                ),
                "cells": len(scored),
            }
    store.write_json(store.scores_path(exp), payload)
    store.burn_cells(
        store.burned_path(exp), list(frozen["cells"].keys())
    )

    if failures:
        print(_failures_message(failures), file=out)
        print(f"wrote {store.scores_path(exp)} (failures only)", file=out)
        return 1
    print(
        f"score: {len(scored)} cells, mean regret "
        f"{payload['mean_regret_percent']:.3f}%, max "
        f"{payload['max_regret_percent']:.3f}%, exact {payload['exact']}",
        file=out,
    )
    summary = payload.get("cost_vs_time")
    if summary:
        print(
            f"cost vs measured time (scale {summary['scale_ms_per_cost']:.4g} "
            f"ms per cost unit): mean |price error| "
            f"{summary['mean_abs_price_error']:.2%}, max "
            f"{summary['max_abs_price_error']:.2%}, ranks agree "
            f"{summary['rank_agrees']}/{summary['cells']}",
            file=out,
        )
        for item in scored:
            tag = "agree" if item["rank_agrees"] else "RANK MISMATCH"
            print(
                f"  {item['cell']}: pick pred "
                f"{item['predicted_ms']:.4f} / meas "
                f"{item['measured_ms']:.4f} ms "
                f"({item['price_error']:+.2%}); oracle pred "
                f"{item['oracle_predicted_ms']:.4f} / meas "
                f"{item['oracle_ms']:.4f} ms "
                f"({item['oracle_price_error']:+.2%}); cost ratio "
                f"{item['cost_ratio']:.3f} vs time ratio "
                f"{item['time_ratio']:.3f} ({tag})",
                file=out,
            )
    if not payload["within_suggestion"]:
        print(
            "max regret is above the 2% suggested line: "
            "write-back is not recommended without an explicit second "
            "confirmation",
            file=out,
        )
    print(f"wrote {store.scores_path(exp)}", file=out)
    return 0
