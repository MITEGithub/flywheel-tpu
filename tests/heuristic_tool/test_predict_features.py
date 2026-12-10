"""The optional predict_features hook: fit on features, select on the prior."""

from __future__ import annotations

import json

import pytest

from flywheel_tpu.heuristic_tool import contract, fit, freeze, score, store
from tests.heuristic_tool import conftest


class DistributionOp(conftest.FakeOp):
    """A fake distribution operator.

    ``features`` is the work on the measured shape (so the fake times fit
    exactly); ``predict_features`` is a different, distribution-based cost
    that prefers chunk=2 instead of chunk=1.
    """

    name = "fake-dist"

    def predict_features(self, shape: dict, config) -> dict[str, float]:
        tile, chunk = config
        return {
            "fixed": 1.0,
            "scale": float(tile * (3 - chunk)),
        }


def test_fit_design_matrix_uses_features(exp, op):
    dist = DistributionOp(op.price_file)
    payload = fit.fit(dist, exp)
    # The measurements were generated from FakeOp.features, so recovering the
    # true prices proves the solve used features() and not predict_features().
    assert payload["weights"]["fixed"] == pytest.approx(5.0, rel=1e-6)
    assert payload["weights"]["scale"] == pytest.approx(0.002, rel=1e-6)


def test_predicted_cost_boundary(price_repo):
    _, price = price_repo
    dist = DistributionOp(price)
    weights = {"fixed": 5.0, "scale": 0.002}
    shape = {"n": 3, "width": 8}

    deploy = contract.predicted_cost(dist, weights, shape, [16, 2])
    diagnostic = contract.predicted_cost(
        dist, weights, shape, [16, 2], selection=False
    )
    feature_cost = 5.0 + 0.002 * dist.features(shape, [16, 2])["scale"]
    predict_cost = (
        5.0 + 0.002 * dist.predict_features(shape, [16, 2])["scale"]
    )
    assert deploy == pytest.approx(predict_cost)
    assert diagnostic == pytest.approx(feature_cost)
    assert deploy != pytest.approx(diagnostic)


def test_freeze_selects_with_predict_features(exp, op, tmp_path):
    dist = DistributionOp(op.price_file)
    fit.fit(dist, exp)
    heldout = tmp_path / "heldout.jsonl"
    conftest.write_heldout(heldout, conftest.HELDOUT_CELLS)

    payload = freeze.run(dist, exp, heldout)
    assert payload["predictions"]
    for pick in payload["predictions"].values():
        assert pick == [16, 2]


def test_without_predict_features_selection_is_unchanged(exp, op, tmp_path):
    fit.fit(op, exp)
    heldout = tmp_path / "heldout.jsonl"
    conftest.write_heldout(heldout, conftest.HELDOUT_CELLS)

    payload = freeze.run(op, exp, heldout)
    for pick in payload["predictions"].values():
        assert pick == [16, 1]


def test_score_reports_predict_features_costs(exp, op, tmp_path):
    dist = DistributionOp(op.price_file)
    fit.fit(dist, exp)
    heldout = tmp_path / "heldout.jsonl"
    conftest.write_heldout(heldout, conftest.HELDOUT_CELLS)
    freeze.run(dist, exp, heldout)
    conftest.measure_cells(exp, dist, conftest.HELDOUT_CELLS)

    assert score.run(dist, exp) == 0
    scores = json.loads(store.scores_path(exp).read_text())
    model = json.loads(store.model_path(exp).read_text())
    weights = model["weights"]
    for cell in scores["cells"]:
        deploy = contract.predicted_cost(
            dist, weights, cell["shape"], cell["config"]
        )
        diagnostic = contract.predicted_cost(
            dist, weights, cell["shape"], cell["config"], selection=False
        )
        assert cell["model_cost"] == pytest.approx(deploy)
        assert cell["model_cost"] != pytest.approx(diagnostic)


def test_predict_features_key_mismatch_is_reported(price_repo):
    _, price = price_repo

    class Wrong(DistributionOp):
        def predict_features(self, shape, config):
            return {"fixed": 1.0}

    op = Wrong(price)
    with pytest.raises(contract.ContractError, match="predict_features"):
        contract.predicted_cost(op, {"fixed": 1.0}, {}, [16, 1])
    with pytest.raises(contract.ContractError, match="predict_features"):
        contract.predicted_pick(op, {"fixed": 1.0}, {})


def test_validate_accepts_missing_or_callable_predict_features(price_repo):
    _, price = price_repo
    contract.validate(conftest.FakeOp(price))
    contract.validate(DistributionOp(price))


def test_validate_rejects_non_callable_predict_features(price_repo):
    _, price = price_repo
    op = conftest.FakeOp(price)
    op.predict_features = {"fixed": 1.0}
    with pytest.raises(contract.ContractError, match="predict_features"):
        contract.validate(op)
