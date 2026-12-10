"""A CPU-only fake operator, so the whole chain runs without a TPU."""

from __future__ import annotations

import pathlib
import subprocess

import pytest

from flywheel_tpu.heuristic_tool import store
from flywheel_tpu.heuristic_tool.contract import PriceSource

FIT_CELLS = [
    {"n": 1, "width": 8},
    {"n": 2, "width": 8},
    {"n": 1, "width": 16},
    {"n": 4, "width": 8},
    {"n": 2, "width": 16, "cliff": 1},
    {"n": 4, "width": 16},
]
HELDOUT_CELLS = [
    {"n": 3, "width": 8},
    {"n": 5, "width": 16},
]
TRUE_WEIGHTS = {"fixed": 5.0, "scale": 0.002}
BEGIN = "# heuristic-tool:begin fake TPU test bfloat16"
END = "# heuristic-tool:end fake TPU test bfloat16"


class FakeOp:
    name = "fake"
    chip_dtype_key = ("TPU test", "bfloat16")
    default_config = [16, 1]
    feature_keys = ("fixed", "scale")

    def __init__(self, price_file: pathlib.Path):
        self.price_file = price_file

    def legal(self, shape: dict) -> list[list[int]]:
        return [[tile, chunk] for tile in (16, 32) for chunk in (1, 2)]

    def features(self, shape: dict, config) -> dict[str, float]:
        tile, chunk = config
        return {
            "fixed": 1.0,
            "scale": float(shape["n"] * shape["width"] * tile * chunk),
        }

    def structural_factor(self, shape: dict, config) -> float:
        if shape.get("cliff") and config[0] == 32:
            return 2.0
        return 1.0

    def structural_constants(self) -> dict:
        return {"cliff_factor": 2.0}

    def price_source(self) -> PriceSource:
        return PriceSource(
            path=self.price_file.name,
            begin_marker=BEGIN,
            end_marker=END,
        )

    def render_prices(self, weights, structural) -> str:
        return (
            "VALUES = {\n"
            f'    "fixed": {float(weights["fixed"])!r},\n'
            f'    "scale": {float(weights["scale"])!r},\n'
            "}\n"
        )

    def existing_tests(self):
        return ()


def true_time(op: FakeOp, shape: dict, config) -> float:
    terms = op.features(shape, config)
    base = sum(TRUE_WEIGHTS[key] * terms[key] for key in op.feature_keys)
    return base * op.structural_factor(shape, config)


def write_experiment(exp: pathlib.Path, op: FakeOp, cells) -> None:
    rows = [
        {"cell": store.shape_to_cell(shape), "shape": shape} for shape in cells
    ]
    store.write_jsonl(store.cells_path(exp), rows)
    smoke_rows = []
    measurements = []
    for row in rows:
        for config in op.legal(row["shape"]):
            common = {"cell": row["cell"], "config": config}
            smoke_rows.append({**common, "status": "ok", "error": ""})
            measurements.append(
                {
                    **common,
                    "shape": row["shape"],
                    "status": "ok",
                    "median_ms": true_time(op, row["shape"], config),
                    "error": "",
                    "kind": "measure",
                }
            )
    store.write_jsonl(store.smoke_path(exp), smoke_rows)
    store.write_measurements(exp, measurements)


def measure_cells(exp: pathlib.Path, op: FakeOp, cells) -> None:
    """Append true-time records for additional (held-out) shapes."""
    existing, _ = store.measurement_map(exp)
    records = [record for _, record in sorted(existing.items())]
    for shape in cells:
        cell = store.shape_to_cell(shape)
        for config in op.legal(shape):
            records.append(
                {
                    "cell": cell,
                    "config": config,
                    "shape": shape,
                    "status": "ok",
                    "median_ms": true_time(op, shape, config),
                    "error": "",
                    "kind": "measure",
                }
            )
    store.write_measurements(exp, records)


def write_heldout(path: pathlib.Path, cells) -> None:
    store.write_jsonl(
        path,
        [
            {"cell": store.shape_to_cell(shape), "shape": shape}
            for shape in cells
        ],
    )


@pytest.fixture
def price_repo(tmp_path):
    """A throwaway git repo with a price file carrying the markers."""
    repo = tmp_path / "repo"
    repo.mkdir()
    price = repo / "fake_prices.py"
    price.write_text(
        "class Fake:\n"
        "    pass\n"
        "\n"
        "# a comment outside the markers\n"
        f"{BEGIN}\n"
        'VALUES = {"fixed": 1.0, "scale": 0.0}\n'
        f"{END}\n"
        "\n"
        "AFTER = 1\n"
    )
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=repo, check=True
    )
    subprocess.run(
        ["git", "config", "user.name", "test"], cwd=repo, check=True
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        ["git", "commit", "-qm", "init"], cwd=repo, check=True
    )
    return repo, price


@pytest.fixture
def op(price_repo):
    _, price = price_repo
    return FakeOp(price)


@pytest.fixture
def exp(tmp_path, op):
    directory = tmp_path / "exp"
    directory.mkdir()
    write_experiment(directory, op, FIT_CELLS)
    return directory
