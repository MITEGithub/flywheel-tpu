"""Marker replacement, region-only verification, and revert on failure."""

from __future__ import annotations

import json
import subprocess

import pytest

from flywheel_tpu.heuristic_tool import contract, store, writeback
from tests.heuristic_tool import conftest


def _scores(exp, op):
    model = {
        "op": op.name,
        "chip": op.chip_dtype_key[0],
        "dtype": op.chip_dtype_key[1],
        "weights": dict(conftest.TRUE_WEIGHTS),
        "feature_keys": list(op.feature_keys),
        "structural_constants": op.structural_constants(),
    }
    store.write_json(store.model_path(exp), model)
    store.write_json(
        store.scores_path(exp),
        {
            "op": op.name,
            "model_sha256": store.sha256_file(store.model_path(exp)),
            "max_regret": 0.0,
            "failures": [],
            "suggested_max_regret": 0.02,
        },
    )


def test_find_markers_missing_reports_exit_6(tmp_path):
    source = contract.PriceSource(
        path="x.py", begin_marker=conftest.BEGIN, end_marker=conftest.END
    )
    with pytest.raises(contract.ToolError) as excinfo:
        writeback.find_markers(["x = 1\n"], source)
    assert excinfo.value.exit_code == 6
    assert conftest.END in str(excinfo.value)


def test_find_markers_rejects_duplicates():
    source = contract.PriceSource(
        path="x.py", begin_marker=conftest.BEGIN, end_marker=conftest.END
    )
    lines = [
        conftest.BEGIN + "\n",
        conftest.END + "\n",
        conftest.END + "\n",
    ]
    with pytest.raises(contract.ToolError, match="appears 2 times"):
        writeback.find_markers(lines, source)


def test_find_markers_in_the_real_kda_module():
    from flywheel_tpu.heuristic_tool.ops.kda import OP

    path = store.repo_root() / OP.price_source().path
    lines = path.read_text().splitlines(keepends=True)
    begin, end = writeback.find_markers(lines, OP.price_source())
    assert "TPU_V6_BF16 = KdaBlockHeuristic(" in lines[begin + 1]
    assert end > begin


def test_check_region_only_accepts_a_region_replacement():
    old = "a\nBEGIN\nold\nEND\nz\n"
    new = "a\nBEGIN\nnew\nnew2\nEND\nz\n"
    writeback.check_region_only(old, new, 1, 3, 2)


def test_check_region_only_rejects_a_change_outside():
    old = "a\nBEGIN\nold\nEND\nz\n"
    new = "a\nBEGIN\nnew\nEND\nz2\n"
    with pytest.raises(contract.ToolError, match="after the end marker"):
        writeback.check_region_only(old, new, 1, 3, 1)
    new_before = "a2\nBEGIN\nnew\nEND\nz\n"
    with pytest.raises(contract.ToolError, match="before the begin"):
        writeback.check_region_only(old, new_before, 1, 3, 1)


def test_hunks_within_rejects_a_hunk_before_the_region():
    hunks = [{"old_start": 1, "old_count": 1, "new_start": 1, "new_count": 1}]
    assert not writeback.hunks_within(hunks, begin_index=3, end_index=8,
                                      rendered_line_count=4)


def test_hunks_within_accepts_a_hunk_inside_the_region():
    hunks = [{"old_start": 5, "old_count": 2, "new_start": 5, "new_count": 2}]
    assert writeback.hunks_within(
        hunks, begin_index=3, end_index=8, rendered_line_count=4
    )


def test_parse_hunks():
    diff = (
        "diff --git a/x b/x\n"
        "--- a/x\n"
        "+++ b/x\n"
        "@@ -5,2 +5,3 @@\n"
        "@@ -20 +21 @@\n"
    )
    hunks = writeback.parse_hunks(diff)
    assert hunks == [
        {"old_start": 5, "old_count": 2, "new_start": 5, "new_count": 3},
        {"old_start": 20, "old_count": 1, "new_start": 21, "new_count": 1},
    ]


def test_write_replaces_the_whole_region_including_comments(
    tmp_path, op, price_repo
):
    repo, price = price_repo
    exp = tmp_path / "exp"
    exp.mkdir()
    _scores(exp, op)
    text = price.read_text().replace(
        'VALUES = {"fixed": 1.0, "scale": 0.0}\n',
        "# a stale comment inside the region\n"
        'VALUES = {"fixed": 1.0, "scale": 0.0}\n',
    )
    price.write_text(text)
    assert "stale comment" in text

    assert writeback.run(op, exp, yes=True, repo_root=repo) == 0
    after = price.read_text()
    assert "stale comment" not in after
    assert conftest.BEGIN in after and conftest.END in after
    assert "# a comment outside the markers" in after
    written = json.loads(store.writeback_path(exp).read_text())
    assert written["weights"] == conftest.TRUE_WEIGHTS


def test_write_refuses_a_missing_marker(tmp_path, op, price_repo):
    repo, price = price_repo
    exp = tmp_path / "exp"
    exp.mkdir()
    _scores(exp, op)
    price.write_text(price.read_text().replace(conftest.END + "\n", ""))
    with pytest.raises(contract.ToolError) as excinfo:
        writeback.run(op, exp, yes=True, repo_root=repo)
    assert excinfo.value.exit_code == 6


def test_write_reverts_when_git_diff_leaves_the_region(
    tmp_path, op, price_repo, monkeypatch
):
    repo, price = price_repo
    exp = tmp_path / "exp"
    exp.mkdir()
    _scores(exp, op)
    original = price.read_text()
    calls = {"diff": 0}
    real_git = writeback._git

    def fake_git(root, args):
        if args and args[0] == "diff":
            calls["diff"] += 1
            if calls["diff"] > 1:
                return subprocess.CompletedProcess(
                    args,
                    0,
                    "@@ -1 +1 @@\n",
                    "",
                )
        return real_git(root, args)

    monkeypatch.setattr(writeback, "_git", fake_git)
    with pytest.raises(contract.ToolError, match="outside the marker"):
        writeback.run(op, exp, yes=True, repo_root=repo)
    assert price.read_text() == original


def test_write_reverts_when_the_operator_tests_fail(
    tmp_path, op, price_repo, monkeypatch
):
    repo, price = price_repo
    exp = tmp_path / "exp"
    exp.mkdir()
    _scores(exp, op)
    original = price.read_text()

    def fail(op_arg, root):
        raise contract.ToolError("synthetic test failure", 1)

    monkeypatch.setattr(writeback, "run_tests", fail)
    with pytest.raises(contract.ToolError, match="synthetic"):
        writeback.run(op, exp, yes=True, repo_root=repo)
    assert price.read_text() == original


def test_write_dry_run_leaves_the_file_alone(tmp_path, op, price_repo, capsys):
    repo, price = price_repo
    exp = tmp_path / "exp"
    exp.mkdir()
    _scores(exp, op)
    original = price.read_text()
    assert (
        writeback.run(op, exp, yes=True, dry_run=True, repo_root=repo) == 0
    )
    assert price.read_text() == original
    assert "-" in capsys.readouterr().out
