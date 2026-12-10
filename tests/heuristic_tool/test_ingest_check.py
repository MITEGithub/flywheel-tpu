"""The import/check/list upgrades and the FWD operator's host-side contract."""

from __future__ import annotations

import json
import math

import pytest

from flywheel_tpu.heuristic_tool import check, cli, ingest, ops, store
from flywheel_tpu.heuristic_tool.ops import fwd
from tests.heuristic_tool import conftest

SOURCE_ROW = {
    "event": "measurement",
    "shape": {"n": 1, "width": 8},
    "shape_key": "n1|w8",
    "config": [16, 1],
    "median_ms": 3.0,
    "status": "ok",
}


def _source(tmp_path, rows):
    path = tmp_path / "source.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_import_writes_cells_and_measurements(tmp_path, op):
    exp = tmp_path / "exp"
    source = _source(tmp_path, [
        SOURCE_ROW,
        {**SOURCE_ROW, "config": [32, 2], "median_ms": 5.0},
        {
            "event": "error",
            "shape": {"n": 2, "width": 8},
            "shape_key": "n2|w8",
            "config": [32, 1],
            "error": "JaxRuntimeError: RESOURCE_EXHAUSTED",
        },
    ])
    assert ingest.run(op, exp, source) == 0
    cells = store.load_cells(store.cells_path(exp))
    assert len(cells) == 2
    assert cells[0]["cell"] == "n1_w8"
    rows, problems = store.measurement_map(exp)
    assert not problems
    assert len(rows) == 3
    statuses = sorted(record["status"] for _, record in rows.items())
    assert statuses == ["error", "ok", "ok"]


def test_import_refuses_an_id_collision(tmp_path, op):
    exp = tmp_path / "exp"
    source = _source(tmp_path, [
        {**SOURCE_ROW, "shape": {"n": 1, "width": 8}},
        {**SOURCE_ROW, "shape": {"n": 1, "width": 16}},
    ])
    with pytest.raises(Exception, match="two shapes"):
        ingest.run(op, exp, source)


def test_check_reports_a_seen_shape(tmp_path, op):
    exp = tmp_path / "exp"
    fit_cells = tmp_path / "cells.jsonl"
    store.write_jsonl(fit_cells, [{"cell": "fit", "shape": {"n": 1, "width": 8}}])
    store.write_jsonl(store.cells_path(exp), store.read_jsonl(fit_cells)[0])
    candidate = tmp_path / "candidate.jsonl"
    store.write_jsonl(candidate, [
        {"cell": "fresh", "shape": {"n": 3, "width": 8}},
        {"cell": "old", "shape": {"n": 1, "width": 8}},
    ])
    assert check.run(op, exp, candidate, []) == 1
    fresh = tmp_path / "fresh.jsonl"
    store.write_jsonl(fresh, [{"cell": "fresh", "shape": {"n": 3, "width": 8}}])
    assert check.run(op, exp, fresh, []) == 0


def test_check_flags_seen_in_a_source_log(tmp_path, op):
    exp = tmp_path / "exp"
    seen = _source(tmp_path, [SOURCE_ROW])
    candidate = tmp_path / "candidate.jsonl"
    store.write_jsonl(
        candidate, [{"cell": "again", "shape": {"n": 1, "width": 8}}]
    )
    assert check.run(op, exp, candidate, [seen]) == 1


class _ManyOp(conftest.FakeOp):
    def legal(self, shape):
        return [[16, chunk, extra] for chunk in (1, 2) for extra in range(10)]


def test_list_aggregates_a_wide_lattice(tmp_path, monkeypatch, capsys):
    exp = tmp_path / "exp"
    store.write_jsonl(
        store.cells_path(exp), [{"cell": "wide", "shape": {"n": 1, "width": 8}}]
    )
    op = _ManyOp(tmp_path / "price.py")
    monkeypatch.setattr(ops, "get", lambda name: op)
    assert cli.main(["--op", "kda", "list", "--exp", str(exp)]) == 0
    printed = capsys.readouterr().out
    assert "wide: 20 legal configs" in printed
    assert "rerun with --verbose" in printed
    assert cli.main(
        ["--op", "kda", "list", "--exp", str(exp), "--verbose"]
    ) == 0
    verbose = capsys.readouterr().out
    assert sum(1 for line in verbose.splitlines() if line.startswith("    [16, ")) == 20


# ---- FWD legal / features ---------------------------------------------------


def _hm(heads, seq, dim, causal=True, kv=None, **extra):
    return {
        "token_major": False,
        "num_heads": heads,
        "num_kv_heads": heads if kv is None else kv,
        "seq_len": seq,
        "head_dim": dim,
        "causal": causal,
        "batch": None,
        "heads_outer_batch": None,
        **extra,
    }


def test_fwd_legal_counts_follow_the_physical_lattice():
    op = fwd.OP
    short = op.legal(_hm(128, 1024, 64))
    # block 1024 = whole axis; folds 1,2,4,8 under the d64 envelope; qc 256/512.
    assert len(short) == 8
    assert {config["head_fold"] for config in short} == {1, 2, 4, 8}
    long = op.legal(_hm(128, 4096, 64))
    # Round 2: blocks 2048, 1024 and 512 are all accepted (successive
    # halvings). block != seq, so a non-lane-paired fold is illegal: folds
    # {1}; qc {256, 512} for 2048/1024 and {256} for 512; kvc {512}.
    assert {config["head_fold"] for config in long} == {1}
    assert {config["q_block"] for config in long} == {2048, 1024, 512}
    assert len(long) == 5
    gqa = op.legal(_hm(12, 4096, 256, kv=4, heads_outer_batch=4))
    # GQA/heads-outer never folds; kvc 256 joins at d>=128.
    assert {config["head_fold"] for config in gqa} == {1}
    assert {config["kv_cblock"] for config in gqa} == {512, 256}


def test_fwd_legal_token_major_d64_always_folds():
    op = fwd.OP
    shape = {
        "token_major": True,
        "num_heads": 32,
        "num_kv_heads": 32,
        "seq_len": 2048,
        "head_dim": 64,
        "causal": True,
        "batch": 8,
        "heads_outer_batch": None,
    }
    folds = {config["head_fold"] for config in op.legal(shape)}
    # d64 envelope caps fold at 4 for a 2048-row block; lane pairing keeps
    # it even.
    assert folds == {2, 4}


def test_fwd_features_match_the_design_expressions():
    shape = _hm(8, 1024, 128)
    config = [1024, 1024, 256, 512, 2, 2, "head_dim_minor", False]
    terms = fwd.OP.features(shape, config)
    assert tuple(terms) == fwd.FEATURE_KEYS
    # Round 4: softmax/kv_dma/const were algebraically dead and are gone.
    assert set(terms) == {"program", "tiles", "q_dma", "mma"}
    n, s, d, f = 8.0, 1024.0, 128.0, 2.0
    causal_eff = 0.5 + 1024 / (2 * s)  # round 5: whole block, not compute tile
    width = fwd._width_factor(128, 1024, 256, 512, 2)
    folded = f ** fwd.FOLD_THETA[128]
    assert terms["program"] == pytest.approx((n / folded) * (s / 1024))
    assert terms["tiles"] == pytest.approx((n / folded) * (s / 1024) ** 2)
    assert terms["q_dma"] == pytest.approx(n * s * d)
    assert terms["mma"] == pytest.approx(2 * n * s * s * d * width * causal_eff)


def test_fwd_causal_factor_and_fold_effect():
    base = _hm(8, 1024, 128, causal=True)
    noncausal = _hm(8, 1024, 128, causal=False)
    config = [1024, 1024, 256, 512, 2, 2, "head_dim_minor", False]
    folded = [1024, 1024, 256, 512, 2, 4, "head_dim_minor", False]
    eager = fwd.OP.features(base, config)
    lazy = fwd.OP.features(noncausal, config)
    assert lazy["mma"] == pytest.approx(eager["mma"] / (0.5 + 1024 / 2048))
    # fold shrinks program and tiles by f^theta and nothing else.
    other = fwd.OP.features(base, folded)
    theta = fwd.FOLD_THETA[128]
    assert other["program"] == pytest.approx(eager["program"] * 2 ** (-theta))
    assert other["tiles"] == pytest.approx(eager["tiles"] * 2 ** (-theta))
    assert other["q_dma"] == pytest.approx(eager["q_dma"])
    assert other["mma"] == pytest.approx(eager["mma"])


def test_fwd_structural_factor_only_penalises_the_measured_cliff():
    shape = _hm(128, 2048, 64, causal=False)
    folded = [2048, 2048, 256, 512, 2, 4, "seq_minor", True]
    assert fwd.OP.structural_factor(shape, folded) == pytest.approx(2.4)
    causal = _hm(128, 2048, 64, causal=True)
    assert fwd.OP.structural_factor(causal, folded) == 1.0


def test_fit_lattice_audit_flags_an_excluded_faster_config(exp, op):
    import io

    from flywheel_tpu.heuristic_tool import fit, store

    cells = store.load_cells(store.cells_path(exp))
    cell, shape = cells[0]["cell"], cells[0]["shape"]
    existing, _ = store.measurement_map(exp)
    records = [record for _, record in sorted(existing.items())]
    records.append(
        {
            "cell": cell,
            "config": [8, 1],  # outside FakeOp.legal(), and cheaper
            "shape": shape,
            "status": "ok",
            "median_ms": 1.0,
            "error": "",
            "kind": "measure",
        }
    )
    store.write_measurements(exp, records)
    out = io.StringIO()
    payload = fit.fit(op, exp, out=out)
    text = out.getvalue()
    assert "lattice audit" in text
    assert "1 measured config(s) are excluded" in text
    assert payload["fit"]["excluded_faster"][0]["cell"] == cell

    with pytest.raises(Exception) as excinfo:
        fit.fit(op, exp, strict_lattice=True, out=io.StringIO())
    assert getattr(excinfo.value, "exit_code", None) == 6


def test_refit_on_unchanged_data_keeps_the_model_bytes(exp, op):
    import io

    from flywheel_tpu.heuristic_tool import fit, store

    fit.fit(op, exp, out=io.StringIO())
    # Pretend the fit happened earlier: the timestamp alone must not force a
    # rewrite, otherwise `score` would refuse a frozen batch.
    stored = store.read_json(store.model_path(exp))
    stored["created_at_utc"] = "2000-01-01T00:00:00Z"
    store.write_json(store.model_path(exp), stored)
    before = store.sha256_file(store.model_path(exp))
    payload = fit.fit(op, exp, out=io.StringIO())
    after = store.sha256_file(store.model_path(exp))
    assert before == after
    assert payload["created_at_utc"] == "2000-01-01T00:00:00Z"


def test_fit_reports_shape_group_counts(tmp_path, op):
    from flywheel_tpu.heuristic_tool import fit

    class Grouped(conftest.FakeOp):
        def shape_groups(self, shape):
            return {"width": shape["width"]}

    cells = [
        fit.CellData("a", {"n": 1, "width": 8}, {}),
        fit.CellData("b", {"n": 1, "width": 8}, {}),
        fit.CellData("c", {"n": 1, "width": 16}, {}),
    ]
    counts = fit._group_counts(Grouped(tmp_path / "price.py"), cells)
    assert counts == {"width": {"8": 2, "16": 1}}
    assert fit._group_counts(op, cells) == {}


def test_fit_sweep_scores_variants_without_writing_a_model(tmp_path, op):
    import contextlib
    import io

    from flywheel_tpu.heuristic_tool import fit, store

    exp = tmp_path / "exp"
    conftest.write_experiment(exp, op, conftest.FIT_CELLS)

    class VariantOp(conftest.FakeOp):
        def apply_variant(self, overrides):
            holder = self

            @contextlib.contextmanager
            def active():
                try:
                    yield
                finally:
                    holder.name = "fake"

            return active()

    variants = [
        {"name": "baseline", "overrides": {}},
        {"name": "alt", "overrides": {"some_constant": 2}},
    ]
    out = io.StringIO()
    results = fit.sweep(VariantOp(tmp_path / "price.py"), exp, variants, out=out)
    assert [row["name"] for row in results] == ["baseline", "alt"]
    text = out.getvalue()
    assert "best by LOSO" in text
    assert not store.model_path(exp).exists()


def test_fit_sweep_needs_apply_variant(exp, op):
    import io

    import pytest as _pytest

    from flywheel_tpu.heuristic_tool import fit

    with _pytest.raises(Exception) as excinfo:
        fit.sweep(op, exp, [{"name": "x", "overrides": {}}], out=io.StringIO())
    assert getattr(excinfo.value, "exit_code", None) == 4


def test_fwd_apply_variant_sets_and_restores_theta():
    saved = dict(fwd.FOLD_THETA)
    with fwd.OP.apply_variant({"fold_theta": {"64": 0.5, "128": 0.1, "256": 1.0}}):
        assert fwd.FOLD_THETA == {64: 0.5, 128: 0.1, 256: 1.0}
    assert fwd.FOLD_THETA == saved


# ---- round 5: occupancy curve and causal form ------------------------------


def _tm(heads, seq, dim, causal=True, batch=1, kv=None):
    return {
        "token_major": True,
        "num_heads": heads,
        "num_kv_heads": heads if kv is None else kv,
        "seq_len": seq,
        "head_dim": dim,
        "causal": causal,
        "batch": batch,
        "heads_outer_batch": None,
    }


def test_fwd_occupancy_uses_the_design_envelope():
    tm = _tm(32, 2048, 128)
    hm = _hm(32, 2048, 128)
    folded = [2048, 2048, 256, 256, 2, 2, "head_dim_minor", False]
    single = [2048, 2048, 256, 256, 2, 1, "head_dim_minor", False]
    # token-major envelope 2^19 for every head dim: fold2 fills it exactly.
    assert fwd._occupancy(tm, folded) == pytest.approx(1.0)
    # head-major d128 uses 2^20: the same config is half full.
    assert fwd._occupancy(hm, folded) == pytest.approx(0.5)
    assert fwd._occupancy(hm, single) == pytest.approx(0.25)


def test_fwd_continuous_occupancy_replaces_the_fold_cliffs():
    tm128 = _tm(32, 2048, 128)
    folded = [2048, 2048, 256, 256, 2, 2, "head_dim_minor", False]
    hm128 = _hm(32, 2048, 128)
    single = [2048, 2048, 256, 256, 2, 1, "head_dim_minor", False]
    saved = dict(fwd.OCCUPANCY_GAMMA), dict(fwd.OCCUPANCY_TAU)
    with fwd.OP.apply_variant(
        {
            "occupancy_mode": "continuous",
            "occupancy_gamma": {"64": 1.0, "128": 1.0, "256": 1.0},
            "occupancy_tau": {"64": 0.75, "128": 0.75, "256": 0.75},
        }
    ):
        # occupancy 1.0, tau 0.75 -> exp(0.25)
        assert fwd.OP.structural_factor(tm128, folded) == pytest.approx(
            math.exp(0.25)
        )
        include, scale = fwd.OP.fit_transform(tm128, folded)
        assert include is True
        assert scale == pytest.approx(math.exp(0.25))
        # occupancy 0.25 is below tau
        assert fwd.OP.structural_factor(hm128, single) == pytest.approx(1.0)
    assert fwd.OCCUPANCY_MODE == "piecewise"
    assert (fwd.OCCUPANCY_GAMMA, fwd.OCCUPANCY_TAU) == saved


def test_fwd_fit_transform_keeps_continuous_rows_and_drops_block_cliffs():
    # d64 non-causal fold4 at a 2048 block: piecewise cliff 2.4 -> excluded.
    tm64 = _tm(32, 2048, 64, causal=False)
    folded = [2048, 2048, 512, 512, 2, 4, "head_dim_minor", False]
    assert fwd.OP.structural_factor(tm64, folded) == pytest.approx(2.4)
    assert fwd.OP.fit_transform(tm64, folded) == (False, 1.0)
    with fwd.OP.apply_variant({"occupancy_mode": "continuous"}):
        assert fwd.OP.fit_transform(tm64, folded)[0] is True
    # The block-size cliff stays excluded in both modes.
    cliff_shape = _tm(32, 4096, 64, causal=True)
    cliff_cfg = [2048, 2048, 512, 512, 2, 1, "head_dim_minor", False]
    with fwd.OP.apply_variant({"occupancy_mode": "continuous"}):
        assert fwd.OP.block_cliff(cliff_shape, cliff_cfg) == pytest.approx(2.5)
        assert fwd.OP.fit_transform(cliff_shape, cliff_cfg) == (False, 1.0)


def test_fwd_parallel_blocks_match_the_reconciliation_table():
    # P = batch * (num_heads/fold) * ceil(seq_len/q_block)
    hm32 = _hm(32, 1024, 128)
    cfg4 = [1024, 1024, 256, 512, 2, 4, "head_dim_minor", False]
    assert fwd._parallel_blocks(hm32, cfg4) == pytest.approx(8.0)
    tm32b4 = _tm(32, 1024, 128, batch=4)
    assert fwd._parallel_blocks(tm32b4, cfg4) == pytest.approx(32.0)
    hm96 = _hm(96, 2048, 64)
    cfg2 = [2048, 2048, 512, 512, 2, 2, "seq_minor", True]
    assert fwd._parallel_blocks(hm96, cfg2) == pytest.approx(48.0)
    hm128_512 = _hm(128, 512, 64)
    cfg16 = [512, 512, 256, 512, 2, 16, "seq_minor", True]
    assert fwd._parallel_blocks(hm128_512, cfg16) == pytest.approx(8.0)
    with fwd.OP.apply_variant({"parallelism_count_batch": False}):
        assert fwd._parallel_blocks(tm32b4, cfg4) == pytest.approx(8.0)


def test_fwd_parallel_factor_is_soft_and_switchable():
    hm32 = _hm(32, 1024, 128)
    cfg4 = [1024, 1024, 256, 512, 2, 4, "head_dim_minor", False]
    # Defaults from the round-6 LOSO: C=16, lambda=0.05, batch counted.
    assert fwd.OP.parallel_factor(hm32, cfg4) == pytest.approx(2 ** 0.05)
    with fwd.OP.apply_variant({"parallelism_mode": "off"}):
        assert fwd.OP.parallel_factor(hm32, cfg4) == pytest.approx(1.0)
    with fwd.OP.apply_variant(
        {
            "parallelism_mode": "on",
            "parallelism_c": 64.0,
            "parallelism_lambda": 0.05,
        }
    ):
        # P=8 -> (64/8)^0.05
        assert fwd.OP.parallel_factor(hm32, cfg4) == pytest.approx(8 ** 0.05)
        tb = _tm(32, 1024, 128, batch=4)
        assert fwd.OP.parallel_factor(tb, cfg4) == pytest.approx(2 ** 0.05)
        # P >= C is not rewarded, only floored at 1.
        many = _tm(128, 1024, 128, batch=8)
        cfg1 = [1024, 1024, 256, 512, 2, 1, "head_dim_minor", False]
        assert fwd.OP.parallel_factor(many, cfg1) == pytest.approx(1.0)
    assert fwd.PARALLELISM_MODE == "on"
    assert fwd.PARALLELISM_C == 16.0


def test_fwd_predicted_cost_applies_the_parallelism_factor():
    from flywheel_tpu.heuristic_tool import contract

    shape = _hm(32, 1024, 128)
    cfg4 = [1024, 1024, 256, 512, 2, 4, "head_dim_minor", False]
    weights = {"program": 1e-4, "tiles": 5e-4, "q_dma": 2e-9, "mma": 4e-12}
    with fwd.OP.apply_variant({"parallelism_mode": "off"}):
        base = contract.predicted_cost(fwd.OP, weights, shape, cfg4)
    with fwd.OP.apply_variant(
        {
            "parallelism_mode": "on",
            "parallelism_c": 64.0,
            "parallelism_lambda": 0.05,
        }
    ):
        scaled = contract.predicted_cost(fwd.OP, weights, shape, cfg4)
        assert scaled == pytest.approx(base * 8 ** 0.05)
        include, scale = fwd.OP.fit_transform(shape, cfg4)
        assert include is True
        assert scale == pytest.approx(8 ** 0.05)


def test_fwd_token_major_d128_fold_has_its_own_factor():
    tm = _tm(32, 2048, 128)
    f1 = [2048, 2048, 256, 256, 2, 1, "head_dim_minor", False]
    f2 = [2048, 2048, 256, 256, 2, 2, "head_dim_minor", False]
    f4 = [2048, 2048, 256, 256, 2, 4, "head_dim_minor", False]
    assert fwd.OP.fold_piecewise(tm, f2) == pytest.approx(1.05)
    # fold4 keeps the wide-cap 1.2 even before the token-major rule is set.
    assert fwd.OP.fold_piecewise(tm, f4) == pytest.approx(1.2)
    short = [1024, 1024, 256, 256, 2, 2, "head_dim_minor", False]
    with fwd.OP.apply_variant({"d128_tm_fold_factor": 1.25}):
        assert fwd.OP.fold_piecewise(tm, f1) == pytest.approx(1.0)
        assert fwd.OP.fold_piecewise(tm, f2) == pytest.approx(1.25)
        assert fwd.OP.fold_piecewise(tm, f4) == pytest.approx(1.25)
        # below a whole-axis 2048 block the fold still pays (s1024 measured f2
        # 1.12x faster), so the rule does not fire.
        assert fwd.OP.fold_piecewise(tm, short) == pytest.approx(1.0)
    assert fwd.D128_TM_FOLD_FACTOR == 1.05
    recorded = fwd.OP.structural_constants()["fold_overflow"]
    assert recorded["token_major_d128_fold_min"] == 2


def test_fwd_causal_form_is_switchable_and_recorded():
    shape = _hm(8, 1024, 128)
    config = [1024, 1024, 256, 512, 2, 2, "head_dim_minor", False]
    base = fwd.OP.features(shape, config)["mma"]
    with fwd.OP.apply_variant({"causal_form": "q_cblock"}):
        switched = fwd.OP.features(shape, config)["mma"]
    assert switched == pytest.approx(
        base * (0.5 + 256 / 2048) / (0.5 + 1024 / 2048)
    )
    recorded = fwd.OP.structural_constants()["causal_factor"]
    assert recorded["form"] == "q_block"
    assert "disagree" in recorded["note"]
