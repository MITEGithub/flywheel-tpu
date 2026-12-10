"""The generic workload-only cost basis for operators without features()."""

from __future__ import annotations

import pytest

from flywheel_tpu.heuristic_tool import (
    contract,
    fit,
    freeze,
    score,
    store,
    writeback,
)
from tests.heuristic_tool import conftest

TRUE = {"shape_scale": 0.001, "config_scale": 0.5, "const": 2.0}
CONFIGS = [[16, 1], [32, 1], [32, 2]]


class NoFeatures:
    """Only the members item 2 says a user must supply."""

    name = "generic"
    chip_dtype_key = ("TPU test", "bfloat16")
    default_config = [16, 1]

    def __init__(self, price):
        self.price = price

    def legal(self, shape):
        return [list(config) for config in CONFIGS]

    def price_source(self):
        return contract.PriceSource(
            self.price.name, conftest.BEGIN, conftest.END
        )

    def render_prices(self, weights, structural):
        del structural
        return "VALUES = {\n" + "".join(
            f'    "{key}": {float(weights[key])!r},\n'
            for key in contract.GENERIC_FEATURE_KEYS
        ) + "}\n"


def test_generic_keys_are_fixed():
    assert contract.GENERIC_FEATURE_KEYS == (
        "shape_scale", "config_scale", "const"
    )


def test_generic_feature_formulas():
    shape = {
        "n": 2,
        "width": 8,
        "nested": {"k": 3},
        "flag": True,
        "name": "ignored",
    }
    terms = contract.generic_features(shape, {"tile": 4, "chunk": 1})
    assert terms == {"shape_scale": 48.0, "config_scale": 4.0, "const": 1.0}


def test_generic_features_with_no_numbers_are_zero():
    terms = contract.generic_features({}, ["x", None])
    assert terms == {"shape_scale": 0.0, "config_scale": 0.0, "const": 1.0}


def test_validate_installs_generic_features(price_repo):
    _, price = price_repo
    base = NoFeatures(price)
    op = contract.validate(base)
    assert op.feature_keys == contract.GENERIC_FEATURE_KEYS
    assert op.features({"n": 2}, [32, 2]) == contract.generic_features(
        {"n": 2}, [32, 2]
    )
    # Everything else still reaches the user's object.
    assert op.name == "generic"
    assert op.default_config == [16, 1]
    assert op.legal({}) == [[16, 1], [32, 1], [32, 2]]
    assert contract.is_builtin(op) is False


def test_features_stays_authoritative_when_present(price_repo):
    _, price = price_repo
    base = conftest.FakeOp(price)
    op = contract.validate(base)
    assert op is base
    assert op.feature_keys == ("fixed", "scale")
    assert op.features({"n": 1, "width": 8}, [16, 1])["fixed"] == 1.0


def _true_time(shape, config) -> float:
    terms = contract.generic_features(shape, config)
    return sum(TRUE[key] * terms[key] for key in contract.GENERIC_FEATURE_KEYS)


def _write_experiment(exp, shape_list):
    rows = [
        {"cell": store.shape_to_cell(shape), "shape": shape}
        for shape in shape_list
    ]
    store.write_jsonl(store.cells_path(exp), rows)
    smoke = []
    measurements = []
    for row in rows:
        for config in CONFIGS:
            common = {"cell": row["cell"], "config": config}
            smoke.append({**common, "status": "ok", "error": ""})
            measurements.append(
                {
                    **common,
                    "shape": row["shape"],
                    "status": "ok",
                    "median_ms": _true_time(row["shape"], config),
                    "error": "",
                    "kind": "measure",
                }
            )
    store.write_jsonl(store.smoke_path(exp), smoke)
    store.write_measurements(exp, measurements)


def test_full_chain_without_features(price_repo, tmp_path):
    repo, price = price_repo
    exp = tmp_path / "exp"
    fit_cells = [
        {"n": n, "width": w}
        for n, w in [(1, 8), (2, 8), (1, 16), (4, 8), (2, 16), (4, 16)]
    ]
    heldout_cells = [{"n": 3, "width": 8}, {"n": 5, "width": 16}]
    _write_experiment(exp, fit_cells)

    op = contract.validate(NoFeatures(price))
    payload = fit.fit(op, exp)
    for key, value in TRUE.items():
        assert payload["weights"][key] == pytest.approx(value, rel=1e-3)
    assert payload["feature_keys"] == list(contract.GENERIC_FEATURE_KEYS)
    assert payload["fit"]["mape"] < 1e-3

    heldout = tmp_path / "heldout.jsonl"
    store.write_jsonl(
        heldout,
        [
            {"cell": store.shape_to_cell(shape), "shape": shape}
            for shape in heldout_cells
        ],
    )
    freeze.run(op, exp, heldout)

    existing, _ = store.measurement_map(exp)
    records = [record for _, record in sorted(existing.items())]
    for shape in heldout_cells:
        cell = store.shape_to_cell(shape)
        for config in op.legal(shape):
            records.append(
                {
                    "cell": cell,
                    "config": config,
                    "shape": shape,
                    "status": "ok",
                    "median_ms": _true_time(shape, config),
                    "error": "",
                    "kind": "measure",
                }
            )
    store.write_measurements(exp, records)

    assert score.run(op, exp) == 0
    scores = store.read_json(store.scores_path(exp))
    assert scores["max_regret"] == pytest.approx(0.0, abs=1e-12)

    # write still needs render_prices(), which is orthogonal to features().
    assert writeback.run(op, exp, yes=True, repo_root=repo) == 0
    text = price.read_text()
    for key in contract.GENERIC_FEATURE_KEYS:
        assert f'"{key}"' in text
