"""The held-out freeze: cell keys round-trip, picks are on the lattice.

All host-side: no TPU build or measurement. The freeze script is loaded from
its path because benchmarks/ is not an installable package.
"""

import importlib.util
import json
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = REPO / "benchmarks/linear_attention/freeze_kda_heldout.py"


def load_script():
    spec = importlib.util.spec_from_file_location("freeze_kda_heldout", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


freeze = load_script()

if not freeze.DEFAULT_CELLS.exists():
    pytest.skip(
        "KDA calibration results are not committed to the repo: "
        f"{freeze.DEFAULT_CELLS}",
        allow_module_level=True,
    )


def frozen():
    model, factor, source = freeze.load_model(pathlib.Path("/nonexistent/model.json"))
    rows = freeze.load_cells(freeze.DEFAULT_CELLS)
    return rows, model, freeze.freeze(rows, model, factor, source)


def test_cell_key_round_trips():
    rows = freeze.load_cells(freeze.DEFAULT_CELLS)
    assert len(rows) == 14
    for row in rows:
        key = freeze.cell_key(row)
        assert key.startswith("kda-kq")
        assert key.endswith("-bf16")
        shape = freeze.shape_from_cell(key)
        assert shape == freeze.shape_of(row)
        assert freeze.cell_key(
            {**shape, "op": row["op"], "dtype": row["dtype"]}
        ) == key


def test_every_frozen_pick_is_in_its_own_lattice():
    _, _, payload = frozen()
    assert len(payload["cells"]) == 14
    assert any(entry.get("infeasible") for entry in payload["cells"].values())
    for key, entry in payload["cells"].items():
        if entry.get("infeasible"):
            assert entry["pick"] is None
            assert "lattice" not in entry
            continue
        lattice = [tuple(point) for point in entry["lattice"]]
        assert lattice
        assert tuple(entry["pick"]) in lattice
        assert [tuple(point) for point in entry["ranking"]] == sorted(
            lattice, key=lambda point: entry["costs"][f"{point[0]}x{point[1]}"]
        )
        # The recorded costs cover exactly the lattice.
        assert set(entry["costs"]) == {
            f"{tile}x{chunk}" for tile, chunk in lattice
        }
        assert entry["num_tokens"] == entry["shape"]["nseqs"] * entry["shape"]["seq"]


def test_json_has_both_the_mapping_and_the_rich_form(tmp_path):
    _, _, payload = frozen()
    path = tmp_path / "heldout_predictions.json"
    digest = freeze.write_payload(payload, path)

    import hashlib

    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    data = json.loads(path.read_text())
    assert data["frozen_at_utc"].endswith("Z")
    assert set(data["model"]["weights"]) == set(freeze.FEATURE_KEYS)
    assert data["model"]["source"]
    assert set(data["predictions"]) == set(data["cells"])
    for key, pick in data["predictions"].items():
        entry = data["cells"][key]
        assert pick == entry["pick"]
        for field in ("shape", "num_tokens", "lattice", "costs"):
            if entry.get("infeasible"):
                assert entry["pick"] is None
                break
            assert field in entry
        assert list(entry["shape"]) == list(freeze.SHAPE_KEYS)
