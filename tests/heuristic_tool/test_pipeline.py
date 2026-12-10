"""fit -> freeze -> measure -> score -> write, with no TPU."""

from __future__ import annotations

import json

import pytest

from flywheel_tpu.heuristic_tool import contract, fit, freeze, score, store, writeback
from tests.heuristic_tool import conftest


def _frozen(exp, op, tmp_path, cells=None):
    heldout = tmp_path / "heldout.jsonl"
    conftest.write_heldout(heldout, cells or conftest.HELDOUT_CELLS)
    return freeze.run(op, exp, heldout)


def test_full_chain(exp, op, price_repo, tmp_path):
    repo, price = price_repo
    before = price.read_text()
    fit.fit(op, exp)
    payload = _frozen(exp, op, tmp_path)
    assert payload["predictions"]
    conftest.measure_cells(exp, op, conftest.HELDOUT_CELLS)

    assert score.run(op, exp) == 0
    scores = json.loads(store.scores_path(exp).read_text())
    assert scores["max_regret"] == pytest.approx(0.0, abs=1e-12)
    assert scores["failures"] == []

    assert (
        writeback.run(op, exp, yes=True, repo_root=repo) == 0
    )
    after = price.read_text()
    assert conftest.BEGIN in after and conftest.END in after
    assert "# a comment outside the markers" in after
    assert "AFTER = 1" in after
    assert "1.0, \"scale\": 0.0" not in after
    assert "\"fixed\": 4.99" in after
    assert store.writeback_path(exp).exists()
    assert before != after


def test_score_reports_cost_vs_time(exp, op, tmp_path, capsys):
    fit.fit(op, exp)
    _frozen(exp, op, tmp_path)
    conftest.measure_cells(exp, op, conftest.HELDOUT_CELLS)
    capsys.readouterr()

    assert score.run(op, exp) == 0
    printed = capsys.readouterr().out
    assert "cost vs measured time" in printed
    scores = json.loads(store.scores_path(exp).read_text())
    summary = scores["cost_vs_time"]
    assert summary["cells"] == len(scores["cells"])
    assert summary["rank_agrees"] == len(scores["cells"])
    for cell in scores["cells"]:
        assert cell["predicted_ms"] > 0
        assert "price_error" in cell and "oracle_price_error" in cell
        assert "cost_ratio" in cell and "time_ratio" in cell
        assert cell["rank_agrees"] is True


def test_score_fails_when_the_pick_was_not_measured(
    exp, op, tmp_path, capsys
):
    fit.fit(op, exp)
    payload = _frozen(exp, op, tmp_path)
    conftest.measure_cells(exp, op, conftest.HELDOUT_CELLS)

    cell = next(iter(payload["predictions"]))
    picked = payload["predictions"][cell]
    existing, _ = store.measurement_map(exp)
    kept = [
        record
        for (row_cell, key), record in existing.items()
        if not (row_cell == cell and key == store.config_key(picked))
    ]
    store.write_measurements(exp, kept)
    capsys.readouterr()  # discard the fit/freeze noise

    code = score.run(op, exp)
    printed = capsys.readouterr().out
    assert code == 1
    assert "no percentage" in printed
    assert "%," not in printed  # no mean/max percentage at all
    scores = json.loads(store.scores_path(exp).read_text())
    assert scores["mean_regret"] is None
    assert scores["max_regret"] is None
    assert scores["failures"]


def test_freeze_refuses_a_fit_shape(exp, op, tmp_path):
    fit.fit(op, exp)
    heldout = tmp_path / "overlap.jsonl"
    conftest.write_heldout(heldout, [conftest.FIT_CELLS[0]])
    with pytest.raises(contract.ToolError, match="fit set"):
        freeze.run(op, exp, heldout)


def test_freeze_refuses_a_burned_shape(exp, op, tmp_path):
    fit.fit(op, exp)
    cell = store.shape_to_cell(conftest.HELDOUT_CELLS[0])
    store.burn_cells(store.burned_path(exp), [cell])
    heldout = tmp_path / "burned.jsonl"
    conftest.write_heldout(heldout, [conftest.HELDOUT_CELLS[0]])
    with pytest.raises(contract.ToolError, match="burned"):
        freeze.run(op, exp, heldout)


def test_score_rejects_a_tampered_frozen_file(exp, op, tmp_path):
    fit.fit(op, exp)
    _frozen(exp, op, tmp_path)
    path = store.frozen_path(exp)
    payload = json.loads(path.read_text())
    cell = next(iter(payload["predictions"]))
    payload["predictions"][cell] = [32, 2]
    store.write_json(path, payload)
    with pytest.raises(contract.ToolError, match="sha256"):
        score.run(op, exp)


def test_write_requires_yes(exp, op, price_repo):
    repo, _ = price_repo
    fit.fit(op, exp)
    with pytest.raises(contract.ToolError) as excinfo:
        writeback.run(op, exp, repo_root=repo)
    assert excinfo.value.exit_code == 2


def test_write_requires_this_rounds_score(exp, op, price_repo):
    repo, _ = price_repo
    fit.fit(op, exp)
    with pytest.raises(contract.ToolError) as excinfo:
        writeback.run(op, exp, yes=True, repo_root=repo)
    assert excinfo.value.exit_code == 4


def test_model_change_after_freezing_is_refused(exp, op, tmp_path):
    fit.fit(op, exp)
    _frozen(exp, op, tmp_path)
    payload = json.loads(store.model_path(exp).read_text())
    payload["weights"]["fixed"] = 6.0
    store.write_json(store.model_path(exp), payload)
    with pytest.raises(contract.ToolError, match="model.json changed"):
        score.run(op, exp)
