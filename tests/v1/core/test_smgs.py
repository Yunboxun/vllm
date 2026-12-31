# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest

from vllm.config.smgs import SMGSConfig
from vllm.v1.core.sched.smgs import SMGSController

COSTS = {
    1: 6.46,
    2: 7.605,
    3: 8.015,
    4: 8.979,
    5: 9.477,
    6: 9.995,
    7: 10.304,
}
HIGH_P = [0.959, 0.883, 0.798, 0.725, 0.631, 0.515, 0.434]
LOW_P = [0.688, 0.445, 0.298, 0.198, 0.137, 0.082, 0.059]


def _controller(**overrides):
    cfg = dict(
        max_k=7,
        arms=[3, 5, 7],
        window_steps=2,
        probe_period=2,
        probe_k=7,
        initial_probe=False,
        decay=0.5,
        prior=0.5,
        hysteresis=0.0,
        min_dwell_windows=0,
        cost_table=COSTS,
        cost_slope=0.1,
        max_latency_ratio=None,
        latency_ref_k=None,
        initial_k=3,
    )
    cfg.update(overrides)
    return SMGSController(**cfg)


def _feed_window(ctrl, p, k, n=100, ranks=2, step_ms=0.0):
    """Feed one full window of fixed-K observations split across ranks."""
    for _ in range(ctrl.window_steps):
        rows = []
        for _r in range(ranks):
            drafted = [0] * ctrl.max_k
            accepted = [0] * ctrl.max_k
            for i in range(k):
                drafted[i] = n
                accepted[i] = round(n * p[i])
            rows.append(
                [float(x) for x in drafted + accepted + [ranks, step_ms, 0, 0]]
            )
        ctrl.observe_dp_rows(rows)


def test_local_rows_aggregate_and_reset():
    ctrl = _controller()
    # Two requests in one local scheduler step: drafted 3/2, accepted 2/0.
    ctrl.record_request_result(3, 2, running=5)
    ctrl.record_request_result(2, 0, running=7)
    row = ctrl.local_row()
    assert ctrl.row_size == len(row) == 2 * 7 + 4
    assert row[:7] == [2, 2, 1, 0, 0, 0, 0]
    assert row[7:14] == [1, 1, 0, 0, 0, 0, 0]
    assert row[-4] == 7.0 and row[-3] == 0.0
    # One of the two requests was below fairness_min_acceptance_rate.
    assert row[-2] == 2.0 and row[-1] == 1.0
    # local_row consumes the accumulated step.
    assert ctrl.local_row() == [0.0] * 18


def test_fixed_length_ewma_and_expected_length():
    ctrl = _controller(window_steps=1, decay=0.5)
    rows = [
        # rank 0: 100 drafts, accepted prefix lengths 95/80/60
        [100, 100, 100] + [0] * 4 + [95, 80, 60] + [0] * 4 + [1, 0.0, 0, 0],
        # rank 1: same distribution; total counts should be 190/160/120 /200
        [100, 100, 100] + [0] * 4 + [95, 80, 60] + [0] * 4 + [1, 0.0, 0, 0],
    ]
    ctrl.observe_dp_rows(rows)
    for i, value in enumerate([0.95, 0.80, 0.60]):
        assert ctrl.tracker.p[i] == pytest.approx(value, abs=1e-3)
        assert ctrl.tracker.weight[i] == pytest.approx(1.0)
    # Positions 3..6 were never drafted and must stay unobserved.
    assert all(w == 0.0 for w in ctrl.tracker.weight[3:])
    assert ctrl.expected_length(HIGH_P, 3) == pytest.approx(1 + sum(HIGH_P[:3]))


def test_explicit_probe_refreshes_deep_positions():
    cfg = SimpleNamespace(
        arms=[3, 5, 7],
        initial_k=3,
        window_steps=1,
        probe_period=2,
        probe_k=7,
        initial_probe=True,
        decay=0.5,
        prior=0.5,
        hysteresis=0.0,
        min_dwell_windows=0,
        cost_table=COSTS,
        cost_slope=0.1,
        max_latency_ratio=None,
        latency_ref_k=None,
    )
    ctrl = SMGSController.from_config(cfg, max_k=7)
    assert ctrl.current_k == 7 and ctrl.last_reason == "initial_probe"
    _feed_window(ctrl, HIGH_P, 7)
    assert ctrl.tracker.observed_prefix() == 7
    assert ctrl.probes_done == 1
    # High-acceptance evidence keeps the deep arm.
    assert ctrl.current_k == 7


def test_low_acceptance_drives_depth_down_after_refresh():
    ctrl = _controller(initial_probe=True, probe_k=7, decay=0.5)
    assert ctrl.current_k == 7
    _feed_window(ctrl, LOW_P, 7)
    assert ctrl.windows_done == 1
    # After observing low acceptance at all positions, exploitation picks K=3.
    assert ctrl.current_k == 3
    assert ctrl.last_reason == "exploit_switch"


def test_untested_arms_are_not_updated_without_probe():
    ctrl = _controller(probe_period=0, initial_probe=False)
    assert ctrl.current_k == 3
    for _ in range(3):
        _feed_window(ctrl, HIGH_P, 3)
    assert ctrl.tracker.observed_prefix() == 3
    # Extrapolation is only a decision aid; it must not fabricate observations.
    assert all(w == 0.0 for w in ctrl.tracker.weight[3:])
    assert ctrl.windows_done == 3


def test_hysteresis_and_min_dwell_suppress_switch():
    ctrl = _controller(
        window_steps=1,
        decay=0.5,
        hysteresis=0.5,
        min_dwell_windows=5,
        initial_probe=False,
    )
    _feed_window(ctrl, HIGH_P, 3)
    # Tabulated evidence now favors a deeper arm, but dwell/hysteresis blocks it.
    assert ctrl.current_k == 3
    assert ctrl.last_reason == "exploit_keep"


def test_tail_budget_filters_arms_and_probe_default():
    ctrl = _controller(
        max_latency_ratio=1.2,
        latency_ref_k=3,
        probe_k=None,
        arms=[3, 5, 7],
    )
    # T5/T3=1.182 <=1.2, T6/T3=1.247 >1.2, T7/T3=1.286 >1.2
    assert ctrl._allowed_arms == [3, 5]
    assert ctrl.probe_k == 5
    with pytest.raises(ValueError):
        _controller(
            max_latency_ratio=1.1,
            latency_ref_k=3,
            probe_k=7,
            arms=[3, 5, 7],
        )


def test_dp_rows_produce_identical_decision_on_all_ranks():
    # Rows from different ranks have different counts; every rank applies the
    # same all-gathered rows, so decisions must be identical.
    a = _controller(initial_probe=True, probe_k=7, decay=0.5, window_steps=1)
    b = _controller(initial_probe=True, probe_k=7, decay=0.5, window_steps=1)
    rows = [
        [100] * 7 + [round(100 * p) for p in HIGH_P] + [4, 10.0, 0, 0],
        [20, 20, 20, 0, 0, 0, 0] + [16, 10, 4, 0, 0, 0, 0] + [2, 12.0, 0, 0],
    ]
    a.observe_dp_rows(rows)
    b.observe_dp_rows(rows)
    assert a.current_k == b.current_k
    assert a.tracker.p == b.tracker.p
    assert a.last_reason == b.last_reason


def test_arm_validation():
    with pytest.raises(ValueError):
        _controller(arms=[0, 1])
    with pytest.raises(ValueError):
        _controller(arms=[3, 9])
    with pytest.raises(ValueError):
        _controller(cost_table={3: 8.0, 5: 9.0})  # missing arm 7
    with pytest.raises(ValueError):
        _controller(latency_ref_k=4)


def test_smgs_config_validation():
    cfg = SMGSConfig(arms=[3, 5, 7], cost_table={3: 8.0, 5: 9.5, 7: 10.3})
    assert cfg.enabled
    with pytest.raises(ValueError):
        SMGSConfig(arms=[3, 3])
    with pytest.raises(ValueError):
        SMGSConfig(arms=[3, 0])
    with pytest.raises(ValueError):
        SMGSConfig(cost_table={3: 0.0})
    with pytest.raises(ValueError):
        SMGSConfig(probe_k=0)


def test_gain_mode_skips_probe_on_low_shallow_acceptance():
    ctrl = _controller(
        probe_mode="gain",
        probe_period=1,
        probe_min_gain=0.02,
        initial_probe=False,
        window_steps=1,
    )
    _feed_window(ctrl, LOW_P, 3)
    assert ctrl.current_k == 3
    assert ctrl.probes_done == 0
    assert not ctrl._probe_in_progress
    # Cooldown resets on a skipped probe so low regimes do not pay probes.
    assert ctrl._non_probe_windows == 0


def test_gain_mode_probes_when_prefix_predicts_deeper_gain():
    ctrl = _controller(
        probe_mode="gain",
        probe_period=1,
        probe_min_gain=0.02,
        initial_probe=False,
        window_steps=1,
    )
    _feed_window(ctrl, HIGH_P, 3)
    assert ctrl.current_k == 7
    assert ctrl.last_reason == "periodic_probe"
    assert ctrl._probe_in_progress
    _feed_window(ctrl, HIGH_P, 7)
    assert ctrl.probes_done == 1
    assert ctrl.current_k == 7


def test_change_detection_forgets_stale_regime_faster():
    slow = _controller(
        arms=[3],
        probe_k=3,
        initial_probe=False,
        window_steps=1,
        decay=0.94,
        change_detect_threshold=0.0,
    )
    fast = _controller(
        arms=[3],
        probe_k=3,
        initial_probe=False,
        window_steps=1,
        decay=0.94,
        change_detect_threshold=0.15,
        change_decay=0.2,
    )
    _feed_window(slow, HIGH_P, 3)
    _feed_window(fast, HIGH_P, 3)
    _feed_window(slow, LOW_P, 3)
    _feed_window(fast, LOW_P, 3)
    assert fast.tracker.p[0] == pytest.approx(0.2 * HIGH_P[0] + 0.8 * LOW_P[0], abs=3e-3)
    assert slow.tracker.p[0] == pytest.approx(0.94 * HIGH_P[0] + 0.06 * LOW_P[0], abs=3e-3)
    assert fast.tracker.p[0] < slow.tracker.p[0]


def test_gain_mode_stale_deep_estimates_do_not_block_recovery():
    ctrl = _controller(
        probe_mode="gain",
        probe_period=4,
        probe_min_gain=0.02,
        initial_probe=True,
        window_steps=1,
    )
    # Observe high regime at K=7, then low regime until it switches to K=3.
    for _ in range(6):
        _feed_window(ctrl, HIGH_P, 7)
    for _ in range(10):
        _feed_window(ctrl, LOW_P, 7)
        if ctrl.current_k == 3:
            break
    assert ctrl.current_k == 3
    # Deep low estimates from the old K=7 regime are stale now. After high
    # returns at K=3, shallow acceptance must trigger a gain probe and recover.
    saw_probe = False
    for _ in range(8):
        _feed_window(ctrl, HIGH_P, 3)
        if ctrl.last_reason == "periodic_probe":
            saw_probe = True
            break
    assert saw_probe
    assert ctrl.current_k == 7


def test_gain_mode_does_not_switch_up_on_extrapolation_alone():
    ctrl = _controller(
        probe_mode="gain",
        probe_period=0,
        initial_probe=False,
        window_steps=1,
    )
    _feed_window(ctrl, HIGH_P, 3)
    assert ctrl.current_k == 3
    assert ctrl.last_reason == "exploit_keep"


MIXED_P = [(h + l) / 2 for h, l in zip(HIGH_P, LOW_P)]
C1_COSTS = {3: 8.015, 5: 9.477, 7: 10.304}
C16_COSTS = {3: 11.219, 5: 13.145, 7: 15.071}


def _feed_window_at_load(ctrl, p, k, load, step_ms=0.0):
    for _ in range(ctrl.window_steps):
        drafted = [0] * ctrl.max_k
        accepted = [0] * ctrl.max_k
        for i in range(k):
            drafted[i] = 100
            accepted[i] = round(100 * p[i])
        ctrl.observe_dp_rows(
            [[float(x) for x in drafted + accepted + [load, step_ms, 0, 0]]]
        )


def test_load_aware_cost_picks_shallower_arm_at_higher_load():
    low = _controller(
        arms=[3, 5, 7],
        initial_probe=True,
        probe_period=0,
        window_steps=1,
        load_buckets=[1, 4],
        load_cost_tables=[C1_COSTS, C16_COSTS],
    )
    high = _controller(
        arms=[3, 5, 7],
        initial_probe=True,
        probe_period=0,
        window_steps=1,
        load_buckets=[1, 4],
        load_cost_tables=[C1_COSTS, C16_COSTS],
    )
    _feed_window_at_load(low, MIXED_P, 7, load=1)
    _feed_window_at_load(high, MIXED_P, 7, load=2)
    assert low.current_load == 1 and low.current_k == 7
    assert high.current_load == 2 and high.current_k == 5


def test_load_cost_tables_validation():
    with pytest.raises(ValueError):
        _controller(load_buckets=[1, 4], load_cost_tables=[C1_COSTS])
    with pytest.raises(ValueError):
        _controller(
            load_buckets=[4, 1],
            load_cost_tables=[C1_COSTS, C16_COSTS],
        )
    with pytest.raises(ValueError):
        _controller(
            load_buckets=[1, 4],
            load_cost_tables=[C1_COSTS, {3: 11.0, 5: 13.0}],
        )


def test_online_cost_calibrates_active_arm_from_step_timing():
    ctrl = _controller(
        arms=[3, 5, 7],
        initial_probe=True,
        probe_period=0,
        window_steps=1,
        online_cost=True,
        online_cost_lr=0.2,
        load_buckets=[1, 4],
        load_cost_tables=[C1_COSTS, C16_COSTS],
    )
    before = ctrl.cost(7, load=2)
    _feed_window_at_load(ctrl, HIGH_P, 7, load=2, step_ms=20.0)
    after = ctrl.cost(7, load=2)
    assert before == 15.071
    assert after == pytest.approx(0.8 * 15.071 + 0.2 * 20.0, abs=1e-3)
    assert ctrl.last_step_ms == pytest.approx(20.0, abs=1e-3)


def test_max_step_latency_guard_filters_and_vetoes_expensive_arm():
    ctrl = _controller(
        arms=[3, 5, 7],
        initial_probe=False,
        probe_period=1,
        probe_mode="gain",
        window_steps=1,
        max_step_latency_ms=9.0,
    )
    _feed_window(ctrl, HIGH_P, 3)
    # Only K=3 has cost <=9ms under the c1 cost table; probing K7 is vetoed.
    assert ctrl.current_k == 3
    assert ctrl.probes_done == 0
    assert ctrl.last_reason == "exploit_keep"


def test_step_timing_uses_max_across_ranks_and_local_reset():
    ctrl = _controller(
        window_steps=1,
        initial_probe=True,
        probe_period=0,
        online_cost=True,
    )
    drafted = [100] * 7
    accepted = [round(100 * p) for p in HIGH_P]
    rows = [
        [float(x) for x in drafted + accepted + [1, 8.0, 0, 0]],
        [float(x) for x in drafted + accepted + [2, 11.5, 0, 0]],
    ]
    before = ctrl.cost(7, load=2)
    ctrl.observe_dp_rows(rows)
    assert ctrl.last_step_ms == pytest.approx(11.5, abs=1e-6)
    assert ctrl.cost(7, load=2) == pytest.approx(0.8 * before + 0.2 * 11.5, abs=1e-3)


def test_gain_direct_promotes_on_high_prefix_without_probe_window():
    ctrl = _controller(
        probe_mode="gain_direct",
        probe_period=0,
        probe_min_gain=0.02,
        initial_probe=False,
        window_steps=1,
    )
    _feed_window(ctrl, HIGH_P, 3)
    assert ctrl.current_k == 7
    assert ctrl.last_reason == "exploit_switch"
    assert ctrl.probes_done == 0


def test_gain_direct_does_not_promote_on_low_prefix():
    ctrl = _controller(
        probe_mode="gain_direct",
        probe_period=0,
        initial_probe=False,
        window_steps=1,
    )
    _feed_window(ctrl, LOW_P, 3)
    assert ctrl.current_k == 3
    assert ctrl.probes_done == 0


def test_gain_direct_window64_regime_recovery():
    ctrl = _controller(
        probe_mode="gain_direct",
        probe_period=4,
        initial_probe=True,
        window_steps=64,
        decay=0.5,
    )
    for _ in range(4):
        _feed_window_at_load(ctrl, HIGH_P, 7, load=1)
    assert ctrl.current_k == 7
    for _ in range(4):
        _feed_window_at_load(ctrl, LOW_P, 7, load=1)
    assert ctrl.current_k == 3
    for _ in range(4):
        _feed_window_at_load(ctrl, HIGH_P, ctrl.current_k, load=1)
    assert ctrl.current_k == 7
    assert ctrl.probes_done == 1  # only the initial probe; no extra probe windows


def _make_row(ctrl, p, k, *, load=1, step_ms=0.0, req_count=0, low_accept=0):
    drafted = [0] * ctrl.max_k
    accepted = [0] * ctrl.max_k
    for i in range(k):
        drafted[i] = 100
        accepted[i] = round(100 * p[i])
    return [
        float(x)
        for x in drafted
        + accepted
        + [load, step_ms, req_count, low_accept]
    ]


def test_tail_guard_caps_depth_and_recovers_with_hysteresis():
    ctrl = _controller(
        arms=[3, 5, 7],
        initial_k=7,
        initial_probe=False,
        window_steps=1,
        probe_period=0,
        max_tail_latency_ms=15.0,
        tail_latency_ewma_decay=0.5,
        tail_guard_hysteresis=0.8,
        tail_guard_cap_k=5,
    )
    _feed_window(ctrl, HIGH_P, 7, step_ms=20.0)
    assert ctrl.tail_p99_ms == pytest.approx(20.0, abs=1e-6)
    assert ctrl.current_k == 5
    assert ctrl.last_reason == "tail_guard"
    assert ctrl._guard_active
    # EWMA 12.5 is below budget but above release threshold 12.0: stay capped.
    _feed_window(ctrl, HIGH_P, 5, step_ms=5.0)
    assert ctrl.tail_p99_ms == pytest.approx(12.5, abs=1e-6)
    assert ctrl.current_k == 5
    assert ctrl.last_reason == "tail_guard"
    # EWMA 8.75 <= 12.0 releases the guard; high acceptance can return to K7.
    _feed_window(ctrl, HIGH_P, 5, step_ms=5.0)
    assert ctrl.tail_p99_ms == pytest.approx(8.75, abs=1e-6)
    assert not ctrl._guard_active
    assert ctrl.guard_reason is None
    assert ctrl.current_k == 7


def test_fairness_guard_caps_depth_when_many_requests_low_acceptance():
    ctrl = _controller(
        arms=[3, 5, 7],
        initial_k=7,
        initial_probe=False,
        window_steps=1,
        probe_period=0,
        fairness_max_low_accept_frac=0.5,
        fairness_min_acceptance_rate=0.1,
        fairness_guard_hysteresis=0.8,
        fairness_cap_k=5,
    )
    ctrl.observe_dp_rows([_make_row(ctrl, HIGH_P, 7, req_count=10, low_accept=8)])
    assert ctrl.low_accept_frac == pytest.approx(0.8)
    assert ctrl.current_k == 5
    assert ctrl.last_reason == "fairness_guard"
    assert ctrl._guard_active
    ctrl.observe_dp_rows([_make_row(ctrl, HIGH_P, 5, req_count=10, low_accept=1)])
    assert ctrl.low_accept_frac == pytest.approx(0.1)
    assert not ctrl._guard_active
    assert ctrl.guard_reason is None


def test_tail_guard_vetoes_probes_while_active():
    ctrl = _controller(
        arms=[3, 5, 7],
        initial_k=3,
        initial_probe=False,
        window_steps=1,
        probe_period=1,
        probe_mode="periodic",
        max_tail_latency_ms=10.0,
        tail_guard_cap_k=3,
    )
    _feed_window(ctrl, HIGH_P, 3, step_ms=25.0)
    assert ctrl.last_reason == "tail_guard"
    assert ctrl.current_k == 3
    assert ctrl.probes_done == 0
    assert ctrl._guard_active
