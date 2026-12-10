"""Smoke expansion/aggregation and the measure gate, with fake probes."""

from __future__ import annotations

import io

import pytest

from flywheel_tpu.heuristic_tool import contract, measure, smoke, store
from tests.heuristic_tool import conftest


class ProbeOp(conftest.FakeOp):
    def compile_probe(self, shape, config):
        if config[0] == 32:
            raise RuntimeError("CompileTimeScopedVmemOom: synthetic")


class TimingOp(conftest.FakeOp):
    def compile_probe(self, shape, config):
        if config[0] == 32:
            raise RuntimeError("CompileTimeScopedVmemOom: synthetic")

    def measure_probe(self, shape, config, warmup, iters, rounds):
        return conftest.true_time(self, shape, config)


def test_smoke_writes_records_and_exits_zero_with_oom(tmp_path, op):
    exp = tmp_path / "exp"
    conftest.write_experiment(exp, op, conftest.FIT_CELLS[:2])
    probe = ProbeOp(op.price_file)
    code = smoke.run(
        probe,
        exp,
        lock_path=str(tmp_path / "lock"),
        out=io.StringIO(),
    )
    assert code == 0
    rows, problems = store.read_jsonl(store.smoke_path(exp))
    assert not problems
    assert len(rows) == 2 * 4
    assert sum(1 for row in rows if row["status"] == "oom") == 2 * 2
    text = smoke.summarize(rows, [{"cell": r["cell"]} for r in rows])
    assert "oom" in text
    assert "by config" in text


def test_smoke_reports_a_busy_lock(tmp_path, op):
    exp = tmp_path / "exp"
    conftest.write_experiment(exp, op, conftest.FIT_CELLS[:1])
    lock = tmp_path / "lock"
    holder = store.acquire_lock(lock)
    try:
        with pytest.raises(store.LockUnavailable):
            smoke.run(
                ProbeOp(op.price_file),
                exp,
                lock_path=str(lock),
                out=io.StringIO(),
            )
    finally:
        store.release_lock(holder)


def test_smoke_without_compile_probe_is_a_contract_error(tmp_path, op):
    exp = tmp_path / "exp"
    conftest.write_experiment(exp, op, conftest.FIT_CELLS[:1])
    with pytest.raises(contract.ContractError, match="compile_probe"):
        smoke.run(op, exp, lock_path=str(tmp_path / "lock"),
                  out=io.StringIO())


def test_measure_without_smoke_exits_4(tmp_path, op):
    exp = tmp_path / "exp"
    conftest.write_experiment(exp, op, conftest.FIT_CELLS[:1])
    store.smoke_path(exp).unlink()
    with pytest.raises(contract.ToolError) as excinfo:
        measure.run(op, exp, lock_path=str(tmp_path / "lock"))
    assert excinfo.value.exit_code == 4


def test_measure_skips_smoke_rejected_configs(tmp_path, op):
    exp = tmp_path / "exp"
    conftest.write_experiment(exp, op, conftest.FIT_CELLS[:1])
    rows, _ = store.read_jsonl(store.smoke_path(exp))
    rows[0]["status"] = "oom"
    store.write_jsonl(store.smoke_path(exp), rows)
    existing, _ = store.measurement_map(exp)
    skipped_key = (rows[0]["cell"], store.config_key(rows[0]["config"]))
    store.write_measurements(
        exp,
        [record for key, record in existing.items() if key != skipped_key],
    )
    timing = TimingOp(op.price_file)
    code = measure.run(
        timing,
        exp,
        lock_path=str(tmp_path / "lock"),
        out=io.StringIO(),
    )
    assert code == 0
    records, _ = store.measurement_map(exp)
    skipped = (rows[0]["cell"], store.config_key(rows[0]["config"]))
    assert skipped not in records


def test_plan_from_smoke_refuses_a_config_with_no_smoke(tmp_path, op):
    cells = [{"cell": "c", "shape": {"n": 1, "width": 8}}]
    with pytest.raises(contract.ContractError, match="no smoke record"):
        measure.plan_from_smoke(op, cells, {})


def test_measure_plan_bypasses_the_smoke_gate(tmp_path, op):
    import json

    exp = tmp_path / "exp"
    conftest.write_experiment(exp, op, conftest.FIT_CELLS[:1])
    store.smoke_path(exp).unlink()
    plan = tmp_path / "plan.json"
    shape = conftest.FIT_CELLS[0]
    plan.write_text(
        json.dumps(
            {"plans": [{"cell": "explicit", "shape": shape,
                        "config": [16, 1]}]}
        )
    )
    code = measure.run(
        TimingOp(op.price_file),
        exp,
        plan_file=plan,
        lock_path=str(tmp_path / "lock"),
        out=io.StringIO(),
    )
    assert code == 0
    records, _ = store.measurement_map(exp)
    assert ("explicit", store.config_key([16, 1])) in records


def test_load_plan_accepts_jsonl_and_names_cells(tmp_path):
    path = tmp_path / "plan.jsonl"
    store.write_jsonl(
        path, [{"shape": {"n": 1, "width": 8}, "config": [16, 1]}]
    )
    plans = measure.load_plan(path)
    assert plans[0]["cell"] == store.shape_to_cell({"n": 1, "width": 8})
    assert plans[0]["config"] == [16, 1]
