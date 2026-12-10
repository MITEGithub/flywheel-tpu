"""The KV-cache decode length prior, cost models and block heuristics.

Covers the packed merged-cache schedule and the contiguous K/V pair schedule.
CPU-runnable: nothing here needs a TPU. The VMEM budget is the planned 100 MiB
limit off-device, the same budget the calibrations used.
"""

import dataclasses
import math

import jax.numpy as jnp
import pytest

from flywheel_tpu.core.tiling import round_up
from flywheel_tpu.softmax_attention import dispatch
from flywheel_tpu.softmax_attention import (
    kvcache_decode_calibration as calibration,
)
from flywheel_tpu.softmax_attention.config import vmem_limit_bytes
from flywheel_tpu.softmax_attention.kernels import decode
from flywheel_tpu.softmax_attention.kernels.decode import (
    DecodeScheduleLayout,
    kvcache_config_vmem_bytes,
    kvcache_smem_bytes,
)
from flywheel_tpu.softmax_attention.variant import Variant


# K1: the page-128 / capacity-131072 / batch-64 risk shape, where the
# analytic default crosses the SMEM cliff.
K1 = {
    "batch": 64,
    "page_size": 128,
    "capacity": 131072,
    "num_query_heads": 32,
    "num_kv_heads": 4,
    "head_dim": 128,
}
# K3: a 512-token page at a wide capacity, where the analytic default does
# not even fit the hard SMEM limit.
K3 = {
    "batch": 64,
    "page_size": 512,
    "capacity": 353280,
    "num_query_heads": 16,
    "num_kv_heads": 1,
    "head_dim": 256,
}
# K4: 32 KV heads, where VMEM forces blocks below the measured 512.
K4 = {
    "batch": 32,
    "page_size": 128,
    "capacity": 8192,
    "num_query_heads": 32,
    "num_kv_heads": 32,
    "head_dim": 256,
}


def fixed(mean):
    return calibration.LengthBase(
        "fixed",
        1.0,
        mean,
        (calibration.LengthComponent(1.0, mean, cv=0.0),),
    )


def constants():
    return calibration.CALIBRATION["TPU v6"]["bfloat16"]


def choose(**overrides):
    arguments = {
        "dtype": jnp.bfloat16,
        "append": True,
        "device_name": "TPU v6",
    }
    arguments.update(overrides)
    return calibration.choose_packed_kvcache_config(**arguments)


def candidates(**arguments):
    return calibration.candidate_configs(
        kv_itemsize=2, constants=constants(), **arguments
    )


def layout(
    block_kv, items_per_step, *, batch, capacity, page_size, append
):
    is_packed = items_per_step > 1
    return DecodeScheduleLayout(
        max_items=round_up(
            batch * -(-capacity // block_kv), items_per_step
        ),
        items_per_step=items_per_step,
        pages_per_item=(
            block_kv // page_size if is_packed else 0
        ),
        write_rows=batch if is_packed and append else 0,
    )


def packed_default(**arguments):
    return dispatch.default_packed_config(
        kv_itemsize=2, device_name="TPU v6", **arguments
    )


def assert_valid(config, arguments):
    dispatch.validate_kvcache_config(
        config,
        num_query_heads=arguments["num_query_heads"],
        num_kv_heads=arguments["num_kv_heads"],
        head_dim=arguments["head_dim"],
        capacity=arguments["capacity"],
        kv_itemsize=2,
        batch=arguments["batch"],
        page_size=arguments["page_size"],
    )


def variant():
    return Variant(softmax_scale=1.0 / math.sqrt(128.0), causal=True)


def resolve(**overrides):
    arguments = {
        "page_size": 128,
        "dtype": jnp.bfloat16,
        "num_query_heads": 32,
        "num_kv_heads": 4,
        "head_dim": 128,
        "capacity": 131072,
        "batch": 64,
        "append": True,
        "variant": variant(),
        "merged_cache": True,
        "query_tokens": 1,
    }
    arguments.update(overrides)
    return dispatch.resolve_kvcache_config(**arguments)


# --------------------------------------------------------------------------
# Length prior
# --------------------------------------------------------------------------


def test_prior_weights_sum_to_one():
    assert math.isclose(
        sum(base.weight for base in calibration.WORKLOAD_PRIOR),
        1.0,
        rel_tol=1e-9,
    )


def test_prior_component_means_match_the_base_mean():
    for base in calibration.WORKLOAD_PRIOR:
        mean = sum(
            component.weight * component.mean
            for component in base.components
        )
        assert math.isclose(mean, base.mean, rel_tol=1e-9), base.name


def test_lognormal_quantiles_match_their_mean():
    # A Pareto component's top quantile midpoint does not reach its tail, so
    # the discretized mean sits several percent under the fitted mean; the
    # calibration and the heuristic use the same discretization.
    quantiles = calibration.component_quantiles(
        calibration.LengthComponent(1.0, 1024.0, cv=1.0),
        capacity=10**9,
        count=512,
    )
    assert math.isclose(
        sum(quantiles) / len(quantiles), 1024.0, rel_tol=0.05
    )


def test_prior_load_rounds_up_to_cache_tiles():
    load, steps = calibration.prior_load_and_steps(
        512, 4, batch=8, capacity=1 << 20, bases=(fixed(9.0),)
    )
    # The row stages 9 + 1 = 10 tokens, one whole 8-token cache tile more.
    assert load == 8 * 16
    assert steps == 2


def test_prior_load_and_steps_ignore_capacity_above_the_lengths():
    small = calibration.prior_load_and_steps(
        1024, 4, batch=64, capacity=4096, bases=(fixed(1000.0),)
    )
    large = calibration.prior_load_and_steps(
        1024, 4, batch=64, capacity=1 << 20, bases=(fixed(1000.0),)
    )
    assert small == large


def test_more_items_a_step_fewer_steps():
    _, two = calibration.prior_load_and_steps(
        512, 2, batch=64, capacity=1 << 20, bases=(fixed(5000.0),)
    )
    _, eight = calibration.prior_load_and_steps(
        512, 8, batch=64, capacity=1 << 20, bases=(fixed(5000.0),)
    )
    assert two > eight


# --------------------------------------------------------------------------
# Cost model
# --------------------------------------------------------------------------


def test_cost_falls_with_more_items_a_step():
    arguments = {
        "batch": 64,
        "capacity": 131072,
        "num_kv_heads": 4,
        "head_dim": 128,
        "constants": constants(),
    }
    assert calibration.config_cost(
        1024, 8, **arguments
    ) < calibration.config_cost(1024, 2, **arguments)


def test_cost_ignores_capacity_above_the_prior_lengths():
    arguments = {
        "block_kv": 2048,
        "items_per_step": 5,
        "batch": 64,
        "num_kv_heads": 4,
        "head_dim": 128,
        "constants": constants(),
        "bases": (fixed(1000.0),),
    }
    small = calibration.config_cost(capacity=4096, **arguments)
    large = calibration.config_cost(capacity=1 << 20, **arguments)
    assert math.isclose(small, large, rel_tol=1e-12)


def test_cost_is_linear_in_kv_width():
    arguments = {
        "block_kv": 1024,
        "items_per_step": 4,
        "batch": 64,
        "capacity": 32768,
        "constants": constants(),
    }
    narrow = calibration.config_cost(num_kv_heads=4, head_dim=128, **arguments)
    wide = calibration.config_cost(num_kv_heads=8, head_dim=128, **arguments)
    load, _ = calibration.prior_load_and_steps(
        1024, 4, batch=64, capacity=32768
    )
    assert math.isclose(
        wide - narrow,
        constants().a * 4 * 128 * load,
        rel_tol=1e-12,
    )


# --------------------------------------------------------------------------
# Candidate lattice and filters
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("page_size", "expected"),
    (
        (128, tuple(range(128, 2049, 128))),
        (256, tuple(range(256, 2049, 256))),
        (512, (512, 1024, 1536, 2048)),
        (1024, (1024, 2048)),
        (2048, (2048,)),
    ),
)
def test_legal_block_kv_is_whole_pages(page_size, expected):
    assert calibration.legal_block_kv(page_size, 2048) == expected
    assert all(block % 128 == 0 for block in expected)


def test_legal_block_kv_stops_at_capacity_and_max_block():
    assert calibration.legal_block_kv(128, 512) == (128, 256, 384, 512)
    assert calibration.legal_block_kv(2048, 1024) == ()


def test_legal_block_kv_rejects_a_nonpositive_page():
    with pytest.raises(ValueError):
        calibration.legal_block_kv(0, 2048)


def test_measured_domain_rules():
    assert calibration.in_measured_domain(
        512, page_size=128, capacity=8192
    )
    assert calibration.in_measured_domain(
        1280, page_size=128, capacity=8192
    )
    assert not calibration.in_measured_domain(
        1408, page_size=128, capacity=32768
    )
    assert calibration.in_measured_domain(
        1408, page_size=128, capacity=65536
    )
    assert calibration.in_measured_domain(
        2048, page_size=1024, capacity=8192
    )
    assert not calibration.in_measured_domain(
        2048, page_size=2048, capacity=131072
    )


def test_k1_candidates_are_measured_and_take_the_largest_items():
    pool = candidates(**K1)
    assert pool
    assert all(block >= 512 for block, _ in pool)
    assert (2048, 5) in pool
    budget = constants().vmem_fraction * vmem_limit_bytes()
    for block_kv, items_per_step in pool:
        required = kvcache_config_vmem_bytes(
            block_kv,
            block_kv,
            calibration.NUM_KV_STAGES,
            items_per_step,
            num_query_heads=K1["num_query_heads"],
            num_kv_heads=K1["num_kv_heads"],
            head_dim=K1["head_dim"],
            kv_itemsize=2,
            batch=K1["batch"],
        )
        assert required <= budget
        if items_per_step < calibration.MAX_ITEMS_PER_STEP:
            larger = kvcache_config_vmem_bytes(
                block_kv,
                block_kv,
                calibration.NUM_KV_STAGES,
                items_per_step + 1,
                num_query_heads=K1["num_query_heads"],
                num_kv_heads=K1["num_kv_heads"],
                head_dim=K1["head_dim"],
                kv_itemsize=2,
                batch=K1["batch"],
            )
            assert larger > budget


def test_k3_candidates_span_the_page_512_lattice():
    pool = candidates(**K3)
    assert tuple(block for block, _ in pool) == (512, 1024, 1536, 2048)
    assert dict(pool)[2048] == 5


def test_k4_candidates_are_vmem_forced_below_512():
    pool = candidates(**K4)
    assert pool == ((128, 7), (256, 3), (384, 2))
    assert all(block < 512 for block, _ in pool)


def test_an_unmeasured_page_has_no_candidates():
    assert candidates(
        batch=64,
        page_size=2048,
        capacity=8192,
        num_query_heads=32,
        num_kv_heads=4,
        head_dim=128,
    ) == ()


# --------------------------------------------------------------------------
# SMEM model
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    (
        "block_kv",
        "items_per_step",
        "batch",
        "capacity",
        "page_size",
        "append",
    ),
    (
        (128, 5, 64, 131072, 128, True),
        (1024, 8, 64, 32768, 128, True),
        (512, 4, 32, 8192, 256, False),
        (2048, 2, 16, 65536, 1024, True),
        (1024, 1, 64, 8192, 128, True),
        (1536, 7, 64, 353280, 512, True),
        (128, 7, 32, 8192, 128, True),
    ),
)
def test_smem_bytes_match_the_schedule_layout(
    block_kv, items_per_step, batch, capacity, page_size, append
):
    schedule = layout(
        block_kv,
        items_per_step,
        batch=batch,
        capacity=capacity,
        page_size=page_size,
        append=append,
    )
    pages_per_seq = -(-capacity // page_size)
    table_words = batch * round_up(pages_per_seq, block_kv // page_size)
    other_words = 2 * batch + 2 + decode.NUM_PENDING_FIELDS
    expected = 4 * (schedule.size + table_words + other_words)
    assert (
        kvcache_smem_bytes(
            block_kv,
            items_per_step,
            batch=batch,
            capacity=capacity,
            page_size=page_size,
            append=append,
        )
        == expected
    )


def test_append_adds_the_two_write_rows():
    arguments = {"batch": 64, "capacity": 32768, "page_size": 128}
    with_append = kvcache_smem_bytes(1024, 4, append=True, **arguments)
    without_append = kvcache_smem_bytes(1024, 4, append=False, **arguments)
    assert with_append - without_append == 4 * 2 * 64


# --------------------------------------------------------------------------
# The heuristic
# --------------------------------------------------------------------------


def test_k1_choice_avoids_the_analytic_default_at_the_cliff():
    config = choose(**K1)
    assert config == (2048, 2048, 2, 5)
    assert packed_default(**K1) == (768, 768, 2, 8)
    assert (
        kvcache_smem_bytes(
            2048, 5, batch=64, capacity=131072, page_size=128, append=True
        )
        <= calibration.SMEM_BUDGET_FRACTION * calibration.SMEM_LIMIT_BYTES
    )
    assert_valid(config, K1)


def test_k3_choice_avoids_the_infeasible_analytic_default():
    config = choose(**K3)
    assert config == (2048, 2048, 2, 5)
    default = packed_default(**K3)
    assert default == (512, 512, 2, 8)
    assert (
        kvcache_smem_bytes(
            512, 8, batch=64, capacity=353280, page_size=512, append=True
        )
        > calibration.SMEM_LIMIT_BYTES
    )
    assert_valid(config, K3)


def test_k4_choice_uses_the_vmem_forced_small_block():
    config = choose(**K4)
    assert config == (128, 128, 2, 7)
    assert packed_default(**K4) == (256, 256, 2, 3)
    assert_valid(config, K4)


def test_missing_constants_keep_the_analytic_default(monkeypatch):
    monkeypatch.setattr(calibration, "CALIBRATION", {})
    assert choose(**K1) is None


def test_injected_constants_override_the_table(monkeypatch):
    # The calibration fits trial constants off the table; injecting them must
    # reproduce the calibrated choice with the table emptied.
    trial = constants()
    monkeypatch.setattr(calibration, "CALIBRATION", {})
    assert choose(**K1, constants=trial) == (2048, 2048, 2, 5)


def test_uncalibrated_device_and_dtype_keep_the_analytic_default():
    assert choose(device_name="TPU v7", **K1) is None
    assert choose(dtype=jnp.float32, **K1) is None


def test_a_single_row_has_no_packed_step():
    arguments = dict(K1)
    arguments["batch"] = 1
    assert choose(**arguments) is None


def test_all_candidates_over_the_hard_limit_return_none():
    arguments = dict(K1)
    arguments["capacity"] = 1 << 20
    assert choose(**arguments) is None
    pool = candidates(**arguments)
    assert pool
    assert all(
        kvcache_smem_bytes(
            block_kv,
            items_per_step,
            batch=64,
            capacity=1 << 20,
            page_size=128,
            append=True,
        )
        > calibration.SMEM_LIMIT_BYTES
        for block_kv, items_per_step in pool
    )


def test_no_budget_candidate_warns_once_and_uses_the_smallest_smem(
    monkeypatch, recwarn
):
    tight = dataclasses.replace(constants(), smem_budget_fraction=0.0)
    monkeypatch.setitem(
        calibration.CALIBRATION["TPU v6"], "bfloat16", tight
    )
    monkeypatch.setattr(calibration, "_WARNED", set())
    arguments = {
        "batch": 64,
        "page_size": 256,
        "capacity": 176640,
        "num_query_heads": 8,
        "num_kv_heads": 8,
        "head_dim": 128,
    }
    config = choose(**arguments)
    assert choose(**arguments) == config
    assert config == (2048, 2048, 2, 3)
    messages = [
        str(warning.message)
        for warning in recwarn
        if "SMEM budget" in str(warning.message)
    ]
    assert len(messages) == 1
    assert "0-byte SMEM budget" in messages[0]


def test_ties_prefer_the_longer_block(monkeypatch):
    monkeypatch.setattr(
        calibration, "config_cost", lambda *args, **kwargs: 1.0
    )
    config = choose(
        batch=64,
        page_size=256,
        capacity=176640,
        num_query_heads=8,
        num_kv_heads=8,
        head_dim=128,
    )
    assert config[:2] == (2048, 2048)


# --------------------------------------------------------------------------
# Dispatch precedence
# --------------------------------------------------------------------------


def test_resolve_prefers_the_calibrated_config(monkeypatch):
    monkeypatch.setattr(dispatch, "get_device_name", lambda: "TPU v6")
    monkeypatch.setattr(
        dispatch,
        "resolve_tuned_kvcache_config",
        lambda **kwargs: (512, 512, 2, 8),
    )
    assert resolve() == (2048, 2048, 2, 5)


def test_resolve_keeps_the_tuned_config_without_constants(monkeypatch):
    monkeypatch.setattr(calibration, "CALIBRATION", {})
    monkeypatch.setattr(dispatch, "get_device_name", lambda: "TPU v6")
    monkeypatch.setattr(
        dispatch,
        "resolve_tuned_kvcache_config",
        lambda **kwargs: (512, 512, 2, 8),
    )
    assert resolve() == (512, 512, 2, 8)


def test_resolve_falls_back_to_the_packed_default(monkeypatch):
    monkeypatch.setattr(calibration, "CALIBRATION", {})
    monkeypatch.setattr(dispatch, "get_device_name", lambda: "TPU v6")
    monkeypatch.setattr(
        dispatch, "resolve_tuned_kvcache_config", lambda **kwargs: None
    )
    assert resolve() == (768, 768, 2, 8)


# --------------------------------------------------------------------------
# Contiguous K/V pair model and heuristic
# --------------------------------------------------------------------------


def contiguous_constants(**overrides):
    values = {
        "c_item": 1e-3,
        "c_full_fragment": 1e-4,
        "c_partial_fragment": 2e-4,
        "c_key": 1e-9,
    }
    values.update(overrides)
    return calibration.ContiguousKvcacheCostConstants(**values)


CONTIGUOUS_CELL = {
    "batch": 8,
    "capacity": 2048,
    "num_query_heads": 8,
    "num_kv_heads": 8,
    "head_dim": 256,
}


def contiguous_choose(**overrides):
    arguments = {
        "batch": 8,
        "page_size": None,
        "capacity": 2048,
        "num_query_heads": 8,
        "num_kv_heads": 8,
        "head_dim": 256,
        "dtype": jnp.bfloat16,
        "append": True,
        "device_name": "TPU v6",
        "sliding_window": None,
        "constants": contiguous_constants(),
    }
    arguments.update(overrides)
    return calibration.choose_contiguous_kvcache_config(**arguments)


def contiguous_candidates(**overrides):
    arguments = dict(CONTIGUOUS_CELL)
    arguments.update(overrides)
    return calibration.contiguous_candidate_configs(
        kv_itemsize=2, constants=contiguous_constants(), **arguments
    )


def test_prior_contiguous_terms_match_the_row_definition():
    items, full, partial, keys = calibration.prior_contiguous_feature_terms(
        1024, 512, batch=8, capacity=4096
    )
    # The prior samples are the module's own; the identities below pin the
    # features to the per-row definition rather than to the implementation.
    samples = calibration._prior_samples(4096, 128, calibration.WORKLOAD_PRIOR)
    row_items = row_full = row_partial = row_keys = 0.0
    for share, length in samples:
        total = length + 1.0
        count = math.ceil(total / 1024)
        fragments = math.ceil(total / 512)
        remainder = total - (count - 1) * 1024
        part = math.ceil(remainder / 512)
        row_items += share * count
        row_full += share * (fragments - part)
        row_partial += share * part
        row_keys += share * 512 * fragments
    assert math.isclose(items, 8 * row_items, rel_tol=1e-12)
    assert math.isclose(full, 8 * row_full, rel_tol=1e-12)
    assert math.isclose(partial, 8 * row_partial, rel_tol=1e-12)
    assert math.isclose(keys, 8 * row_keys, rel_tol=1e-12)
    assert math.isclose(full + partial, 8 * sum(
        share * math.ceil((length + 1.0) / 512)
        for share, length in samples
    ), rel_tol=1e-12)


def test_contiguous_candidates_keep_every_vmem_legal_block():
    pool = contiguous_candidates()
    assert len(pool) == 15
    assert {block for block, _ in pool} == {128, 256, 512, 1024, 2048}
    # The old pruning kept only the largest block per compute block.
    assert (1024, 512) in pool
    assert (512, 512) in pool
    budget = contiguous_constants().vmem_fraction * vmem_limit_bytes()
    for block_kv, compute_block in pool:
        assert block_kv % 128 == 0
        assert block_kv % compute_block == 0
        assert 2048 % block_kv == 0
        required = kvcache_config_vmem_bytes(
            block_kv,
            compute_block,
            calibration.NUM_KV_STAGES,
            1,
            num_query_heads=8,
            num_kv_heads=8,
            head_dim=256,
            kv_itemsize=2,
            batch=8,
        )
        assert required <= budget


def test_contiguous_candidates_drop_blocks_over_vmem():
    pool = contiguous_candidates(num_query_heads=16, num_kv_heads=16)
    assert {block for block, _ in pool} == {128, 256, 512, 1024}
    assert (1024, 1024) in pool
    assert (2048, 1024) not in pool


def test_contiguous_cost_prefers_the_larger_block_when_items_dominate():
    arguments = {
        "batch": 8,
        "capacity": 2048,
        "num_query_heads": 8,
        "head_dim": 256,
        "constants": calibration.ContiguousKvcacheCostConstants(
            c_item=1.0,
            c_full_fragment=0.0,
            c_partial_fragment=0.0,
            c_key=0.0,
        ),
    }
    larger = calibration.contiguous_config_cost(2048, 512, **arguments)
    smaller = calibration.contiguous_config_cost(1024, 512, **arguments)
    assert larger < smaller


def test_contiguous_cost_prices_the_partial_block_loop():
    arguments = {
        "batch": 2,
        "capacity": 2048,
        "num_query_heads": 8,
        "head_dim": 256,
        "constants": calibration.ContiguousKvcacheCostConstants(
            c_item=0.0,
            c_full_fragment=0.0,
            c_partial_fragment=1.0,
            c_key=0.0,
        ),
        "append": False,
    }
    short = (fixed(1536.0),)
    # At T=1536, block 2048 is one partial item of twelve fragments; block
    # 512 has two full items and one partial fragment.
    assert calibration.contiguous_config_cost(
        512, 128, bases=short, **arguments
    ) < calibration.contiguous_config_cost(
        2048, 128, bases=short, **arguments
    )


def test_contiguous_cost_prices_computed_keys():
    arguments = {
        "batch": 2,
        "capacity": 2048,
        "num_query_heads": 8,
        "head_dim": 256,
        "constants": calibration.ContiguousKvcacheCostConstants(
            c_item=0.0,
            c_full_fragment=0.0,
            c_partial_fragment=0.0,
            c_key=1.0,
        ),
        "append": False,
    }
    short = (fixed(64.0),)
    assert calibration.contiguous_config_cost(
        2048, 128, bases=short, **arguments
    ) < calibration.contiguous_config_cost(
        2048, 2048, bases=short, **arguments
    )
    aligned = (fixed(2048.0),)
    assert calibration.contiguous_config_cost(
        2048, 2048, bases=aligned, **arguments
    ) == calibration.contiguous_config_cost(
        2048, 128, bases=aligned, **arguments
    )


def test_legacy_contiguous_cost_is_the_four_term_model_bit_for_bit():
    bases = (fixed(1536.0),)
    constants = contiguous_constants()
    assert not constants.uses_occupancy
    items, full, partial, keys = calibration.prior_contiguous_feature_terms(
        1024, 256, batch=8, capacity=4096, bases=bases, append=False
    )
    expected = (
        constants.c_item * items
        + constants.c_full_fragment * full
        + constants.c_partial_fragment * partial
        + constants.c_key * 8 * 256 * keys
    )
    actual = calibration.contiguous_config_cost(
        1024,
        256,
        batch=8,
        capacity=4096,
        num_query_heads=8,
        head_dim=256,
        constants=constants,
        bases=bases,
        append=False,
    )
    assert actual == expected


def test_occupancy_constants_add_the_vmem_terms():
    bases = (fixed(1536.0),)
    constants = calibration.ContiguousKvcacheCostConstants(
        c_item=1e-3,
        c_full_fragment=1e-4,
        c_partial_fragment=2e-4,
        c_key=1e-9,
        c_occ_item=0.5,
        c_occ_stage=1e-3,
    )
    assert constants.uses_occupancy
    arguments = dict(
        batch=8,
        capacity=4096,
        num_query_heads=8,
        head_dim=256,
        bases=bases,
        append=False,
    )
    with pytest.raises(ValueError):
        calibration.contiguous_config_cost(1024, 256, constants=constants, **arguments)
    legacy = calibration.contiguous_config_cost(
        1024, 256, constants=contiguous_constants(), **arguments
    )
    _, _, occ_item, occ_stage = calibration.prior_contiguous_occupancy_terms(
        1024,
        256,
        num_kv_heads=4,
        kv_itemsize=2,
        **arguments,
    )
    actual = calibration.contiguous_config_cost(
        1024,
        256,
        constants=constants,
        num_kv_heads=4,
        kv_itemsize=2,
        **arguments,
    )
    assert math.isclose(
        actual, legacy + 0.5 * occ_item + 1e-3 * occ_stage, rel_tol=1e-12
    )
    assert actual > legacy


def test_prior_occupancy_terms_extend_the_feature_terms():
    bases = (fixed(1536.0), fixed(700.0))
    legacy = calibration.prior_contiguous_feature_terms(
        1024, 256, batch=8, capacity=4096, bases=bases
    )
    items, full, occ_item, occ_stage = (
        calibration.prior_contiguous_occupancy_terms(
            1024,
            256,
            batch=8,
            capacity=4096,
            num_query_heads=8,
            num_kv_heads=4,
            head_dim=256,
            kv_itemsize=2,
            bases=bases,
        )
    )
    assert items == legacy[0]
    assert full == legacy[1]
    occurrence = (
        kvcache_config_vmem_bytes(
            1024,
            256,
            calibration.NUM_KV_STAGES,
            1,
            num_query_heads=8,
            num_kv_heads=4,
            head_dim=256,
            kv_itemsize=2,
            batch=8,
        )
        / vmem_limit_bytes()
    )
    assert math.isclose(occ_item, items * occurrence / 8, rel_tol=1e-12)
    assert math.isclose(occ_stage, 1024 * items * occurrence * 4, rel_tol=1e-12)


def test_contiguous_domain_rules():
    defaults = dict(
        batch=8,
        capacity=2048,
        num_query_heads=8,
        num_kv_heads=8,
        head_dim=256,
    )
    assert calibration.contiguous_in_measured_domain(**defaults)
    assert calibration.contiguous_in_measured_domain(
        **dict(defaults, num_query_heads=16)
    )
    assert not calibration.contiguous_in_measured_domain(
        **dict(defaults, batch=1)
    )
    assert not calibration.contiguous_in_measured_domain(
        **dict(defaults, capacity=1024)
    )
    assert not calibration.contiguous_in_measured_domain(
        **dict(defaults, capacity=65536)
    )
    assert not calibration.contiguous_in_measured_domain(
        **dict(defaults, head_dim=64)
    )
    assert not calibration.contiguous_in_measured_domain(
        **dict(defaults, num_kv_heads=1)
    )
    assert not calibration.contiguous_in_measured_domain(
        **dict(defaults, num_query_heads=4)
    )
    assert not calibration.contiguous_in_measured_domain(
        **dict(defaults, num_query_heads=12)
    )


@pytest.mark.parametrize(
    "overrides",
    (
        {"page_size": 128},
        {"sliding_window": 0},
        {"batch": 1},
        {"capacity": 1024},
        {"capacity": 65536},
        {"head_dim": 64},
        {"num_kv_heads": 1},
        {"num_query_heads": 64},
    ),
)
def test_choose_contiguous_rejects_off_domain_builds(overrides):
    assert contiguous_choose(**overrides) is None


def test_choose_contiguous_is_dormant_without_constants(monkeypatch):
    monkeypatch.setattr(calibration, "CONTIGUOUS_CALIBRATION", {})
    assert contiguous_choose(constants=None) is None


def test_choose_contiguous_returns_a_valid_config():
    config = contiguous_choose()
    assert config[2] == calibration.NUM_KV_STAGES
    assert_valid(config, dict(CONTIGUOUS_CELL, page_size=None))
    assert (
        kvcache_smem_bytes(
            config[0],
            1,
            batch=8,
            capacity=2048,
            page_size=None,
            append=True,
        )
        <= calibration.CONTIGUOUS_SMEM_BUDGET_FRACTION
        * calibration.SMEM_LIMIT_BYTES
    )


def test_contiguous_ties_prefer_the_longer_block_and_wider_compute(
    monkeypatch,
):
    monkeypatch.setattr(
        calibration, "contiguous_config_cost", lambda *args, **kwargs: 1.0
    )
    assert contiguous_choose() == (2048, 2048, calibration.NUM_KV_STAGES)


def test_contiguous_no_budget_candidate_warns_once(
    monkeypatch, recwarn
):
    tight = contiguous_constants(smem_budget_fraction=0.0)
    monkeypatch.setattr(calibration, "_WARNED", set())
    config = contiguous_choose(constants=tight)
    assert contiguous_choose(constants=tight) == config
    assert config == (2048, 2048, calibration.NUM_KV_STAGES)
    messages = [
        str(warning.message)
        for warning in recwarn
        if "SMEM budget" in str(warning.message)
    ]
    assert len(messages) == 1
    assert "contiguous" in messages[0]
    assert "0-byte SMEM budget" in messages[0]


def test_resolve_prefers_the_contiguous_heuristic(monkeypatch):
    monkeypatch.setattr(dispatch, "get_device_name", lambda: "TPU v6")
    monkeypatch.setattr(
        calibration,
        "CONTIGUOUS_CALIBRATION",
        {"TPU v6": {"bfloat16": contiguous_constants()}},
    )
    monkeypatch.setattr(
        dispatch,
        "resolve_tuned_kvcache_config",
        lambda **kwargs: (512, 256, 2),
    )
    expected = (*contiguous_choose(), 1)
    assert resolve(
        page_size=None,
        merged_cache=False,
        capacity=2048,
        num_query_heads=8,
        num_kv_heads=8,
        head_dim=256,
        batch=8,
    ) == expected


def test_resolve_keeps_the_tuned_contiguous_config_without_constants(
    monkeypatch,
):
    monkeypatch.setattr(calibration, "CONTIGUOUS_CALIBRATION", {})
    monkeypatch.setattr(dispatch, "get_device_name", lambda: "TPU v6")
    monkeypatch.setattr(
        dispatch,
        "resolve_tuned_kvcache_config",
        lambda **kwargs: (512, 256, 2),
    )
    assert resolve(
        page_size=None,
        merged_cache=False,
        capacity=2048,
        num_query_heads=8,
        num_kv_heads=8,
        head_dim=256,
        batch=8,
    ) == (512, 256, 2, 1)


def test_packed_resolve_does_not_use_the_contiguous_heuristic(monkeypatch):
    monkeypatch.setattr(
        dispatch,
        "choose_contiguous_kvcache_config",
        lambda **kwargs: pytest.fail("packed build took the contiguous path"),
    )
    monkeypatch.setattr(dispatch, "get_device_name", lambda: "TPU v6")
    assert resolve() == (2048, 2048, 2, 5)


def test_contiguous_resolve_does_not_use_the_packed_heuristic(monkeypatch):
    monkeypatch.setattr(
        dispatch,
        "choose_packed_kvcache_config",
        lambda **kwargs: pytest.fail("contiguous build took the packed path"),
    )
    monkeypatch.setattr(dispatch, "get_device_name", lambda: "TPU v6")
    monkeypatch.setattr(
        calibration,
        "CONTIGUOUS_CALIBRATION",
        {"TPU v6": {"bfloat16": contiguous_constants()}},
    )
    monkeypatch.setattr(
        dispatch,
        "resolve_tuned_kvcache_config",
        lambda **kwargs: (512, 256, 2),
    )
    assert resolve(
        page_size=None,
        merged_cache=False,
        capacity=2048,
        num_query_heads=8,
        num_kv_heads=8,
        head_dim=256,
        batch=8,
    )[:3] == contiguous_choose()
