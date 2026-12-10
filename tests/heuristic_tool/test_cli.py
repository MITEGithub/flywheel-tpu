"""The command surface and exit codes."""

from __future__ import annotations

from flywheel_tpu.heuristic_tool import cli, ops, store
from tests.heuristic_tool import conftest

KDA_SHAPE = {
    "n_kq": 16,
    "n_v": 16,
    "d_k": 128,
    "d_v": 128,
    "kernel_size": 4,
    "nseqs": 1,
    "seq": 4096,
}


def test_list_prints_legal_counts_for_kda(tmp_path, capsys):
    exp = tmp_path / "exp"
    store.write_jsonl(
        store.cells_path(exp),
        [{"cell": "one", "shape": KDA_SHAPE}],
    )
    code = cli.main(["--op", "kda", "list", "--exp", str(exp)])
    printed = capsys.readouterr().out
    assert code == 0
    assert "one: " in printed
    assert "legal configs" in printed
    assert "default_config" in printed


def test_op_flag_after_the_command_also_works(tmp_path, capsys):
    exp = tmp_path / "exp"
    store.write_jsonl(
        store.cells_path(exp),
        [{"cell": "one", "shape": KDA_SHAPE}],
    )
    code = cli.main(["list", "--op", "kda", "--exp", str(exp)])
    assert code == 0
    assert "one: " in capsys.readouterr().out


def test_list_with_no_cells_file_is_not_an_error(tmp_path, capsys):
    exp = tmp_path / "exp"
    code = cli.main(["--op", "kda", "list", "--exp", str(exp)])
    assert code == 0
    assert "no cells file" in capsys.readouterr().out


def test_incomplete_contract_exits_2(tmp_path, monkeypatch, capsys):
    class Broken:
        name = "broken"
        chip_dtype_key = ("TPU test", "bfloat16")
        default_config = [1]
        feature_keys = ("a",)

    monkeypatch.setattr(ops, "get", lambda name: Broken())
    code = cli.main(["--op", "kda", "list", "--exp", str(tmp_path / "exp")])
    assert code == 2
    assert "incomplete" in capsys.readouterr().err


def test_missing_op_exits_2(tmp_path):
    try:
        cli.main(["list", "--exp", str(tmp_path / "exp")])
    except SystemExit as exc:
        assert exc.code == 2
    else:  # pragma: no cover - parser.error always exits
        raise AssertionError("expected SystemExit")
