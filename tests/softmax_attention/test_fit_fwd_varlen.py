"""Host-side checks for the varlen FWD calibration CLI."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "benchmarks/softmax_attention/fit_fwd_varlen.py"


def _timing(directory, *, fold, ms):
    directory.mkdir(exist_ok=True)
    cell = f"h16d64-n4-m512-b512qc256kvc512f{fold}"
    event = {
        "cell": cell,
        "shape": {
            "nseqs": 4,
            "lengths": [256, 384, 512, 896],
            "num_heads": 16,
            "num_kv_heads": 16,
            "head_dim": 64,
            "causal": True,
        },
        "config": {
            "block_q": 512,
            "block_kv": 512,
            "block_q_compute": 256,
            "block_kv_compute": 512,
            "num_stages": 2,
            "head_fold": fold,
        },
        "status": "ok",
        "median_ms": ms,
    }
    (directory / f"{cell}.jsonl").write_text(json.dumps(event) + "\n")


def _fit(out, *args):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO)
    subprocess.run(
        [sys.executable, str(SCRIPT), "fit", *map(str, args), "--out", str(out)],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    return json.loads(out.read_text())


def test_fit_includes_new_roundrobin_configs_and_uses_the_latest_repeats(
    tmp_path,
):
    base, first, latest, expected = (
        tmp_path / name for name in ("base", "first", "latest", "expected")
    )
    _timing(base, fold=1, ms=5.0)
    _timing(first, fold=1, ms=4.0)
    _timing(latest, fold=1, ms=3.0)
    _timing(latest, fold=8, ms=2.0)
    _timing(expected, fold=1, ms=3.0)
    _timing(expected, fold=8, ms=2.0)

    result = _fit(
        tmp_path / "actual.json",
        "--events",
        base,
        "--roundrobin",
        first,
        "--roundrobin",
        latest,
    )
    reference = _fit(tmp_path / "expected.json", "--events", expected)

    assert result["rows"] == 2
    assert result["events_sha256"] == reference["events_sha256"]


def _event(cell, fold, ms, lengths):
    block = 512 if fold == 8 else 1024
    return {
        "cell": cell,
        "shape": {
            "nseqs": len(lengths),
            "lengths": lengths,
            "num_heads": 16,
            "num_kv_heads": 16,
            "head_dim": 64,
            "causal": True,
        },
        "config": {
            "block_q": block,
            "block_kv": block,
            "block_q_compute": 256,
            "block_kv_compute": 512,
            "num_stages": 2,
            "head_fold": fold,
        },
        "status": "ok",
        "median_ms": ms,
    }


def test_score_keeps_unmeasured_choices_out_of_regret():
    from benchmarks.softmax_attention import fit_fwd_varlen as fit

    lengths = [512, 512, 512, 512]
    measured = _event(
        "h16d64-n4-m512-uniform-b512qc256kvc512f8", 8, 10.0, lengths
    )
    slower = _event(
        "h16d64-n4-m512-uniform-b1024qc256kvc512f2", 2, 12.0, lengths
    )
    only = _event(
        "h16d64-n4-m2048-uniform-b512qc256kvc512f8", 8, 5.0, [2048] * 4
    )

    def choose(shape):
        if shape["lengths"] == lengths:
            return slower["config"]
        return {**only["config"], "head_fold": 1}

    summary = fit.score_measured([measured, slower, only], choose)

    assert summary["scored"] == 1
    assert summary["unmeasured"] == 1
    assert summary["mean_regret"] == pytest.approx(0.2)
    assert summary["max_regret"] == pytest.approx(0.2)
    assert summary["exact"] == 0


def test_production_choice_ignores_the_length_vector():
    from benchmarks.softmax_attention import fit_fwd_varlen as fit

    seen = {}

    def choose(**kwargs):
        seen.update(kwargs)
        return None

    fit.production_choice(
        {
            "nseqs": 4,
            "lengths": [100, 200, 300, 400],
            "num_heads": 16,
            "num_kv_heads": 16,
            "head_dim": 64,
            "causal": True,
        },
        choose=choose,
    )

    assert seen["lengths"] is None
    assert seen["num_tokens"] == 1000
    assert seen["max_seqlen"] == 400
    assert seen["padded_total"] == 1024
