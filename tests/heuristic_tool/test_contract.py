"""The contract surface and the shared prediction helpers."""

from __future__ import annotations

import pytest

from flywheel_tpu.heuristic_tool import contract


class Broken:
    name = "broken"
    chip_dtype_key = ("TPU test", "bfloat16")
    default_config = [1]
    feature_keys = ("a",)


def test_missing_methods_is_a_contract_error():
    # features() is no longer required: an operator without it gets the
    # generic workload basis (see test_generic_features.py). legal() is still
    # required, and an external operator gets the explicit message.
    with pytest.raises(contract.ContractError) as excinfo:
        contract.validate(Broken())
    message = str(excinfo.value)
    assert "legal()" in message
    assert "must supply its own" in message
    assert "price_source()" in message


def test_bad_feature_keys_is_a_contract_error(price_repo):
    from tests.heuristic_tool.conftest import FakeOp

    _, price = price_repo
    op = FakeOp(price)
    op.feature_keys = ("fixed", "fixed")
    with pytest.raises(contract.ContractError, match="feature_keys"):
        contract.validate(op)


def test_fixed_weights_accepts_a_feature_key(price_repo):
    from tests.heuristic_tool.conftest import FakeOp

    _, price = price_repo
    op = FakeOp(price)
    op.fixed_weights = {"fixed": 5.0}
    assert contract.validate(op) is op


def test_fixed_weights_rejects_an_unknown_key(price_repo):
    from tests.heuristic_tool.conftest import FakeOp

    _, price = price_repo
    op = FakeOp(price)
    op.fixed_weights = {"nope": 1.0}
    with pytest.raises(contract.ContractError, match="fixed_weights"):
        contract.validate(op)


def test_fixed_weights_rejects_a_non_finite_value(price_repo):
    from tests.heuristic_tool.conftest import FakeOp

    _, price = price_repo
    op = FakeOp(price)
    op.fixed_weights = {"fixed": float("inf")}
    with pytest.raises(contract.ContractError, match="fixed_weights"):
        contract.validate(op)


def test_predicted_pick_is_deterministic_and_cheapest(price_repo):
    from tests.heuristic_tool.conftest import FakeOp

    _, price = price_repo
    op = FakeOp(price)
    contract.validate(op)
    weights = {"fixed": 5.0, "scale": 0.002}
    pick, ranked = contract.predicted_pick(op, weights, {"n": 1, "width": 8})
    assert pick == [16, 1]
    assert ranked == sorted(ranked, key=lambda item: item[1])


def test_structural_factor_defaults_to_one(price_repo):
    from tests.heuristic_tool.conftest import FakeOp

    _, price = price_repo
    op = FakeOp(price)

    class NoFactor:
        def legal(self, shape):
            return []

        def features(self, shape, config):
            return {}

    assert contract.structural_factor(NoFactor(), {}, [1]) == 1.0
    assert (
        contract.structural_factor(op, {"n": 1, "width": 8, "cliff": 1}, [32, 1])
        == 2.0
    )


def test_feature_key_mismatch_is_reported(price_repo):
    from tests.heuristic_tool.conftest import FakeOp

    _, price = price_repo
    op = FakeOp(price)

    class Wrong(FakeOp):
        def features(self, shape, config):
            return {"fixed": 1.0}

    with pytest.raises(contract.ContractError, match="missing"):
        contract.predicted_cost(Wrong(price), {"fixed": 1.0}, {}, [16, 1])
