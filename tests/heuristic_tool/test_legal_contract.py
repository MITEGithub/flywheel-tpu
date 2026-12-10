"""built-in vs user-supplied legal(): explicit in the contract, not prose."""

from __future__ import annotations

import pytest

from flywheel_tpu.heuristic_tool import contract, ops


def _price_source():
    return contract.PriceSource("price.py", "# begin", "# end")


class ExternalNoLegal:
    name = "external-no-legal"
    chip_dtype_key = ("TPU test", "bfloat16")
    default_config = [1]

    def price_source(self):
        return _price_source()


class ExternalNoLegalWithFeatures(ExternalNoLegal):
    feature_keys = ("a",)

    def features(self, shape, config):
        return {"a": 1.0}


class BuiltinNoLegal(ExternalNoLegal):
    builtin = True


def test_external_operator_must_supply_legal():
    for base in (ExternalNoLegal(), ExternalNoLegalWithFeatures()):
        with pytest.raises(contract.ContractError) as excinfo:
            contract.validate(base)
        message = str(excinfo.value)
        assert "external operator must supply its own legal(shape)" in message
        assert "no generic default" in message


def test_builtin_missing_legal_says_it_is_a_registry_bug():
    with pytest.raises(contract.ContractError) as excinfo:
        contract.validate(BuiltinNoLegal())
    message = str(excinfo.value)
    assert "built-in operator has no legal()" in message
    assert "external operator" not in message


def test_registry_marks_in_tree_operators():
    op = ops.get("gdn")
    assert contract.is_builtin(op) is True
    assert callable(op.legal)


def test_external_ops_are_not_builtin():
    assert contract.is_builtin(ExternalNoLegal()) is False


def test_features_without_feature_keys_is_still_an_error():
    class MissingKeys(ExternalNoLegal):
        def legal(self, shape):
            return [[1]]

        def features(self, shape, config):
            return {"a": 1.0}

    with pytest.raises(contract.ContractError, match="feature_keys"):
        contract.validate(MissingKeys())
