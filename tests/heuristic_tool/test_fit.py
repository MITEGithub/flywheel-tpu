"""The least-squares solve, structural rows, iterate's untested guard."""

from __future__ import annotations

import numpy as np
import pytest

from flywheel_tpu.heuristic_tool import contract, fit, store
from tests.heuristic_tool import conftest


def test_solve_weights_recovers_nonnegative_prices():
    A = np.array([[1.0, 0.0], [1.0, 2.0], [1.0, 5.0]])
    b = A @ np.array([3.0, 0.5])
    weights, condition, live = fit.solve_weights(A, b)
    assert np.allclose(weights, [3.0, 0.5], rtol=1e-6)
    assert live.tolist() == [True, True]
    assert np.isfinite(condition)


def test_solve_weights_does_not_go_negative():
    # The second target is noisy in the direction that would want a negative
    # second price.
    A = np.array([[1.0, 0.0], [1.0, 10.0]])
    b = np.array([1.0, 5.0])
    weights, _, _ = fit.solve_weights(A, b)
    assert weights[1] >= 0


def test_fit_recovers_prices_and_skips_structural_rows(exp, op):
    payload = fit.fit(op, exp)
    assert payload["op"] == "fake"
    assert payload["weights"]["fixed"] == pytest.approx(5.0, rel=1e-6)
    assert payload["weights"]["scale"] == pytest.approx(0.002, rel=1e-6)
    assert payload["fit"]["structural_rows_excluded"] == 2
    assert payload["fit"]["mape"] < 1e-5
    assert payload["fit"]["in_sample_shape_regret"]["max"] < 1e-9
    assert payload["fit"]["loo_shape_regret"]["cells"] > 0
    assert store.model_path(exp).exists()


def test_fit_pins_fixed_weights_and_solves_only_free_columns(
    tmp_path, price_repo
):
    _, price = price_repo

    class FixedOp(type(conftest.FakeOp(price))):
        fixed_weights = {"fixed": 5.0}

    op = FixedOp(price)
    exp = tmp_path / "fixed_exp"
    exp.mkdir()
    conftest.write_experiment(exp, op, conftest.FIT_CELLS)
    payload = fit.fit(op, exp)
    # The pinned price is carried through unchanged...
    assert payload["fixed_weights"] == {"fixed": 5.0}
    assert payload["weights"]["fixed"] == 5.0
    # ...and the free column is recovered from the residual target.
    assert payload["weights"]["scale"] == pytest.approx(0.002, rel=1e-6)
    assert payload["fit"]["mape"] < 1e-6


def test_fixed_weights_key_outside_feature_keys_is_a_contract_error(
    price_repo,
):
    _, price = price_repo
    op = conftest.FakeOp(price)
    op.fixed_weights = {"nope": 1.0}
    with pytest.raises(contract.ContractError, match="fixed_weights"):
        contract.validate(op)


def test_fixed_weights_round_trip_through_load_model(tmp_path, price_repo):
    _, price = price_repo

    class FixedOp(type(conftest.FakeOp(price))):
        fixed_weights = {"fixed": 5.0}

    op = FixedOp(price)
    exp = tmp_path / "roundtrip"
    exp.mkdir()
    conftest.write_experiment(exp, op, conftest.FIT_CELLS)
    fit.fit(op, exp)
    payload = fit.load_model(exp, op)
    assert payload["fixed_weights"] == {"fixed": 5.0}


def test_fit_without_measurements_exits_4(tmp_path, op):
    exp = tmp_path / "empty"
    store.write_jsonl(
        store.cells_path(exp), [{"cell": "c", "shape": {"n": 1, "width": 8}}]
    )
    with pytest.raises(contract.ToolError) as excinfo:
        fit.fit(op, exp)
    assert excinfo.value.exit_code == 4


def test_fit_drops_smoke_rejected_rows(exp, op):
    rows, _ = store.read_jsonl(store.smoke_path(exp))
    rows[0]["status"] = "oom"
    store.write_jsonl(store.smoke_path(exp), rows)
    payload = fit.fit(op, exp)
    assert payload["fit"]["rejected_by_smoke"] >= 1


def test_iterate_refuses_a_legal_config_with_no_measurement(exp, op):
    class Grown(type(op)):
        def legal(self, shape):
            return super().legal(shape) + [[64, 1]]

    grown = Grown(op.price_file)
    fit.fit(op, exp)
    with pytest.raises(contract.ToolError) as excinfo:
        fit.iterate(grown, exp)
    assert excinfo.value.exit_code == 5
    assert "no measurement" in str(excinfo.value)


def test_iterate_accepts_when_every_legal_config_is_known(exp, op):
    fit.fit(op, exp)
    payload = fit.iterate(op, exp)
    assert payload["fit"]["generation"] == "iterate"


def test_iterate_accepts_a_smoke_rejected_new_config(exp, op):
    class Grown(type(op)):
        def legal(self, shape):
            return super().legal(shape) + [[64, 1]]

    grown = Grown(op.price_file)
    rows, _ = store.read_jsonl(store.smoke_path(exp))
    for shape in conftest.FIT_CELLS:
        rows.append(
            {
                "cell": store.shape_to_cell(shape),
                "config": [64, 1],
                "status": "oom",
                "error": "synthetic",
            }
        )
    store.write_jsonl(store.smoke_path(exp), rows)
    fit.fit(op, exp)
    payload = fit.iterate(grown, exp)
    assert payload["fit"]["generation"] == "iterate"
