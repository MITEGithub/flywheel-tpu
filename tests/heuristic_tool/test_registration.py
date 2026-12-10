"""--op resolving built-in names, dotted modules and .py paths."""

from __future__ import annotations

import textwrap

import pytest

from flywheel_tpu.heuristic_tool import cli, contract, ops, store

MODULE_SOURCE = textwrap.dedent(
    """
    from flywheel_tpu.heuristic_tool.contract import PriceSource


    class Op:
        name = "ext"
        chip_dtype_key = ("TPU test", "bfloat16")
        default_config = [16, 1]

        def legal(self, shape):
            return [[16, 1], [32, 2]]

        def price_source(self):
            return PriceSource("price.py", "# begin", "# end")


    OP = Op()
    """
)


def _write_module(path):
    path.write_text(MODULE_SOURCE)
    return path


def test_builtin_names_are_marked(tmp_path):
    assert ops.names() == (
        "kda",
        "gdn",
        "fwd",
        "fwd_varlen",
        "paged",
        "bwd",
        "kvcache",
        "kvcache_contiguous",
        "mla_decode",
        "mla_prefill",
    )
    for name in ops.names():
        op = ops.get(name)
        assert op.name == name
        assert contract.is_builtin(op) is True
        assert callable(op.legal)
        assert callable(op.features)


def test_loads_a_py_path(tmp_path):
    module = _write_module(tmp_path / "user_op.py")
    op = ops.get(str(module))
    assert op.name == "ext"
    assert contract.is_builtin(op) is False
    validated = contract.validate(op)
    assert validated.feature_keys == contract.GENERIC_FEATURE_KEYS


def test_loads_a_dotted_module(tmp_path, monkeypatch):
    _write_module(tmp_path / "user_dotted.py")
    monkeypatch.syspath_prepend(str(tmp_path))
    op = ops.get("user_dotted")
    assert op.name == "ext"
    validated = contract.validate(op)
    assert validated.features({"n": 2}, [16, 1])["config_scale"] == 16.0


def test_missing_op_object_is_a_contract_error(tmp_path):
    module = tmp_path / "no_op.py"
    module.write_text("x = 1\n")
    with pytest.raises(
        contract.ToolError, match="does not define OP"
    ) as excinfo:
        ops.get(str(module))
    assert excinfo.value.exit_code == 2


def test_missing_file_is_a_contract_error(tmp_path):
    with pytest.raises(contract.ToolError, match="does not exist") as excinfo:
        ops.get(str(tmp_path / "nope.py"))
    assert excinfo.value.exit_code == 2


def test_unknown_bare_name_lists_the_builtins():
    with pytest.raises(contract.ToolError, match="kda, gdn, fwd") as excinfo:
        ops.get("no_such_operator")
    assert excinfo.value.exit_code == 2


def test_cli_help_lists_builtins():
    text = cli.build_parser().format_help()
    for name in ops.names():
        assert name in text


def test_cli_accepts_an_external_path(tmp_path, capsys):
    module = _write_module(tmp_path / "user_op.py")
    exp = tmp_path / "exp"
    store.write_jsonl(
        store.cells_path(exp),
        [{"cell": "one", "shape": {"n": 2, "width": 4}}],
    )
    code = cli.main(["--op", str(module), "list", "--exp", str(exp)])
    printed = capsys.readouterr().out
    assert code == 0
    assert "one: 2 legal configs" in printed
    # The generic basis is what a later fit would use.
    assert "default_config [16, 1]" in printed
