"""Disk layout, JSONL tolerance, cell ids, hashes."""

from __future__ import annotations

import json

import pytest

from flywheel_tpu.heuristic_tool import store


def test_read_jsonl_missing_and_empty(tmp_path):
    assert store.read_jsonl(tmp_path / "nope.jsonl") == ([], [])
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    assert store.read_jsonl(path) == ([], [])


def test_read_jsonl_skips_bad_lines(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(
        "\n"
        '{"a": 1}\n'
        "not json\n"
        "[1, 2]\n"
        '{"b": 2}\n'
    )
    rows, problems = store.read_jsonl(path)
    assert rows == [{"a": 1}, {"b": 2}]
    assert len(problems) == 2
    assert "bad JSON" in problems[0]


def test_load_cells_dedupes_and_rejects_collision(tmp_path):
    path = tmp_path / "cells.jsonl"
    store.write_jsonl(
        path,
        [
            {"shape": {"n": 1, "width": 8}},
            {"shape": {"n": 1, "width": 8}},
            {"cell": "named", "shape": {"n": 2, "width": 8}},
        ],
    )
    cells = store.load_cells(path)
    assert len(cells) == 2
    assert cells[1] == {"cell": "named", "shape": {"n": 2, "width": 8}}
    with pytest.raises(ValueError, match="share the cell id"):
        store.load_cells(
            _write(
                tmp_path / "bad.jsonl",
                [
                    {"cell": "same", "shape": {"n": 1}},
                    {"cell": "same", "shape": {"n": 2}},
                ],
            )
        )


def _write(path, rows):
    store.write_jsonl(path, rows)
    return path


def test_shape_to_cell_is_stable_and_sorted():
    first = store.shape_to_cell({"b": 2, "a": 1})
    second = store.shape_to_cell({"a": 1, "b": 2})
    assert first == second == "a1-b2"
    assert "/" not in store.shape_to_cell({"path": "a/b"})


def test_json_sha_is_key_order_independent():
    assert store.sha256_json({"a": 1, "b": 2}) == store.sha256_json(
        {"b": 2, "a": 1}
    )
    assert store.sha256_json({"a": 1}) != store.sha256_json({"a": 2})


def test_measurement_sha_changes_with_content(tmp_path):
    exp = tmp_path / "exp"
    assert store.measurements_sha256(exp) is None
    store.write_measurements(exp, [{"cell": "c", "config": [1], "status": "ok"}])
    first = store.measurements_sha256(exp)
    assert first
    store.write_measurements(exp, [{"cell": "c", "config": [1], "status": "ok"}])
    assert store.measurements_sha256(exp) == first
    store.write_measurements(
        exp, [{"cell": "c", "config": [1], "status": "ok", "median_ms": 2}]
    )
    assert store.measurements_sha256(exp) != first


def test_burn_cells_accumulates(tmp_path):
    path = tmp_path / "burned.json"
    store.burn_cells(path, ["a"])
    store.burn_cells(path, ["b", "a"])
    assert store.load_burned(path) == {"a", "b"}
    payload = json.loads(path.read_text())
    assert payload["cells"] == ["a", "b"]


def test_lock_is_exclusive(tmp_path):
    path = tmp_path / "lock"
    first = store.acquire_lock(path)
    try:
        with pytest.raises(store.LockUnavailable):
            store.acquire_lock(path, wait=0)
    finally:
        store.release_lock(first)
    second = store.acquire_lock(path)
    store.release_lock(second)
