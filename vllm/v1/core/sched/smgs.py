# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-side policy for Synchronized Marginal-Gain Speculation (SMGS).

The policy is intentionally free of torch/vLLM imports so it can be unit tested
on a CPU-only machine. The scheduler feeds per-step drafted/accepted counts;
DP ranks all-gather their rows through ``ParallelConfig.sync_dp_state``. Every
rank then calls :meth:`SMGSController.observe_dp_rows` with the identical
all-gathered rows and therefore makes the identical decision.

Counter semantics: for fixed full-length drafts ``drafted[i]`` counts requests
whose draft reached position i and ``accepted[i]`` counts requests whose prefix
survived through i; their ratio is the unconditional survival probability p_i.
Under variable-length drafts the ratio is conditional on reaching i; the
runtime currently changes K only at window boundaries so all windows use one
fixed K and the unconditional interpretation holds within each window.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass
class _AcceptanceTracker:
    max_k: int
    decay: float
    p: list[float]
    weight: list[float]
    last_seen_step: list[int]

    @classmethod
    def create(cls, max_k: int, decay: float, prior: float) -> _AcceptanceTracker:
        return cls(
            max_k=max_k,
            decay=decay,
            p=[prior] * max_k,
            weight=[0.0] * max_k,
            last_seen_step=[-1] * max_k,
        )

    def observed_prefix(self) -> int:
        n = 0
        for w in self.weight:
            if w > 1e-12:
                n += 1
            else:
                break
        return n

    def update(
        self,
        drafted: Sequence[int],
        accepted: Sequence[int],
        window: int,
        change_threshold: float = 0.0,
        change_decay: float | None = None,
    ) -> None:
        observations: list[tuple[int, float]] = []
        max_diff = 0.0
        for i in range(self.max_k):
            d = drafted[i]
            if d <= 0:
                continue
            obs = max(0.0, min(1.0, accepted[i] / d))
            observations.append((i, obs))
            if self.weight[i] > 1e-12:
                max_diff = max(max_diff, abs(obs - self.p[i]))
        decay = self.decay
        if (
            change_threshold > 0.0
            and change_decay is not None
            and max_diff >= change_threshold
        ):
            decay = min(decay, change_decay)
        for i, obs in observations:
            if self.weight[i] <= 1e-12:
                self.p[i] = obs
            else:
                self.p[i] = decay * self.p[i] + (1.0 - decay) * obs
            self.weight[i] = decay * self.weight[i] + 1.0
            self.last_seen_step[i] = window
            if i > 0 and self.p[i] > self.p[i - 1]:
                # Prefix acceptance implies non-increasing survival.
                self.p[i] = self.p[i - 1]

    def predict_survival(
        self, extrapolate: bool = True, observed_limit: int | None = None
    ) -> list[float]:
        p = list(self.p)
        if not extrapolate:
            return p
        obs = self.observed_prefix()
        if observed_limit is not None:
            # Positions at or beyond the current arm were not observed in this
            # regime; extrapolate from the recent prefix instead of trusting
            # stale deep estimates from a previous regime.
            obs = min(obs, max(0, observed_limit))
        if obs == 0:
            return p
        if obs >= 2 and p[obs - 2] > 1e-9:
            ratio = max(0.5, min(0.98, p[obs - 1] / p[obs - 2]))
        else:
            ratio = 0.8
        for i in range(obs, self.max_k):
            p[i] = p[i - 1] * ratio
        return p

    @staticmethod
    def expected_length(p: Sequence[float], k: int) -> float:
        # 1 bonus token + expected accepted draft tokens per step.
        return 1.0 + sum(p[:k])


@dataclass
class SMGSController:
    """Deterministic cross-DP controller for speculative depth K."""

    max_k: int
    arms: list[int]
    initial_k: int | None = None
    window_steps: int = 32
    probe_period: int = 4
    probe_k: int | None = None
    probe_mode: str = "periodic"
    probe_min_gain: float = 0.02
    initial_probe: bool = True
    decay: float = 0.94
    change_detect_threshold: float = 0.15
    change_decay: float = 0.25
    prior: float = 0.5
    hysteresis: float = 0.03
    min_dwell_windows: int = 1
    cost_table: dict[int, float] | None = None
    load_buckets: list[int] | None = None
    load_cost_tables: list[dict[int, float]] | None = None
    cost_slope: float = 0.1
    online_cost: bool = False
    online_cost_lr: float = 0.2
    max_step_latency_ms: float | None = None
    max_tail_latency_ms: float | None = None
    tail_latency_ewma_decay: float = 0.5
    tail_guard_hysteresis: float = 0.9
    tail_guard_cap_k: int | None = None
    fairness_max_low_accept_frac: float | None = None
    fairness_min_acceptance_rate: float = 0.05
    fairness_guard_hysteresis: float = 0.9
    fairness_cap_k: int | None = None
    max_latency_ratio: float | None = None
    latency_ref_k: int | None = None
    tracker: _AcceptanceTracker = field(init=False)
    current_k: int = 0
    probes_done: int = 0
    windows_done: int = 0
    last_reason: str = "initial"
    current_load: int = 1
    last_step_ms: float = 0.0
    tail_p99_ms: float = 0.0
    low_accept_frac: float = 0.0
    guard_reason: str | None = None
    decision_log: list[tuple[int, int, str, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.max_k <= 0:
            raise ValueError("max_k must be positive")
        self.arms = sorted(set(self.arms))
        if not self.arms:
            raise ValueError("arms must not be empty")
        if self.arms[0] <= 0 or self.arms[-1] > self.max_k:
            raise ValueError(
                f"arms must lie in [1, max_k={self.max_k}], got {self.arms}"
            )
        if self.probe_k is not None and self.probe_k > self.max_k:
            raise ValueError("probe_k exceeds max_k")
        if (self.load_buckets is None) != (self.load_cost_tables is None):
            raise ValueError(
                "load_buckets and load_cost_tables must be set together"
            )
        if self.load_buckets is not None and self.load_cost_tables is not None:
            if len(self.load_buckets) != len(self.load_cost_tables):
                raise ValueError(
                    "load_buckets and load_cost_tables must have the same length"
                )
            if not self.load_buckets or any(b <= 0 for b in self.load_buckets):
                raise ValueError("load_buckets must be positive")
            if any(
                b2 <= b1 for b1, b2 in zip(self.load_buckets, self.load_buckets[1:])
            ):
                raise ValueError("load_buckets must be strictly increasing")
            for table in self.load_cost_tables:
                missing = [k for k in self.arms if k not in table]
                if missing:
                    raise ValueError(
                        f"load_cost_tables entry is missing arms {missing}"
                    )
        if self.cost_table is not None and self.load_cost_tables is None:
            missing = [k for k in self.arms if k not in self.cost_table]
            if missing:
                raise ValueError(f"cost_table is missing arms {missing}")
        if self.latency_ref_k is not None and self.latency_ref_k not in self.arms:
            raise ValueError(
                f"latency_ref_k={self.latency_ref_k} must be one of arms {self.arms}"
            )
        if self.max_step_latency_ms is not None and self.max_step_latency_ms <= 0:
            raise ValueError("max_step_latency_ms must be positive")
        if self.max_tail_latency_ms is not None and self.max_tail_latency_ms <= 0:
            raise ValueError("max_tail_latency_ms must be positive")
        if not (0.0 < self.tail_latency_ewma_decay <= 1.0):
            raise ValueError("tail_latency_ewma_decay must be in (0, 1]")
        if not (0.0 < self.tail_guard_hysteresis <= 1.0):
            raise ValueError("tail_guard_hysteresis must be in (0, 1]")
        if self.tail_guard_cap_k is not None and self.tail_guard_cap_k not in self.arms:
            raise ValueError("tail_guard_cap_k must be one of arms")
        if self.fairness_max_low_accept_frac is not None and not (
            0.0 <= self.fairness_max_low_accept_frac <= 1.0
        ):
            raise ValueError("fairness_max_low_accept_frac must be in [0, 1]")
        if not (0.0 <= self.fairness_min_acceptance_rate <= 1.0):
            raise ValueError("fairness_min_acceptance_rate must be in [0, 1]")
        if not (0.0 < self.fairness_guard_hysteresis <= 1.0):
            raise ValueError("fairness_guard_hysteresis must be in (0, 1]")
        if self.fairness_cap_k is not None and self.fairness_cap_k not in self.arms:
            raise ValueError("fairness_cap_k must be one of arms")
        self._cost_table_online = (
            dict(self.cost_table) if self.cost_table is not None else None
        )
        self._load_tables_online = (
            [dict(table) for table in self.load_cost_tables]
            if self.load_cost_tables is not None
            else None
        )
        self.tracker = _AcceptanceTracker.create(
            self.max_k, self.decay, self.prior
        )
        self._allowed_arms = self._compute_allowed_arms()
        if not self._allowed_arms:
            raise ValueError("no arm satisfies the latency budget")
        default_probe = self._allowed_arms[-1]
        self.probe_k = (
            self.probe_k if self.probe_k is not None else default_probe
        )
        if self.probe_k not in self._allowed_arms:
            raise ValueError(
                f"probe_k={self.probe_k} is not in allowed arms {self._allowed_arms}"
            )
        self._local_drafted = [0] * self.max_k
        self._local_accepted = [0] * self.max_k
        self._local_max_running = 0
        self._local_step_ms = 0.0
        self._local_req_count = 0
        self._local_low_accept_count = 0
        self._win_drafted = [0] * self.max_k
        self._win_accepted = [0] * self.max_k
        self._win_max_running = 0
        self._win_step_ms_sum = 0.0
        self._win_step_ms_count = 0
        self._win_step_ms_samples: list[float] = []
        self._win_req_count = 0
        self._win_low_accept_count = 0
        self._win_observed_steps = 0
        self._guard_active = False
        self._probe_in_progress = False
        self._non_probe_windows = 0
        if self.current_k == 0:
            initial_k = self.initial_k
            if initial_k is None:
                initial_k = 3 if 3 in self._allowed_arms else self._allowed_arms[
                    len(self._allowed_arms) // 2
                ]
            if initial_k not in self._allowed_arms:
                raise ValueError(
                    f"initial_k={initial_k} is not in allowed arms "
                    f"{self._allowed_arms}"
                )
            if self.initial_probe:
                self.current_k = self.probe_k or self._allowed_arms[-1]
                self._probe_in_progress = True
                self.last_reason = "initial_probe"
            else:
                self.current_k = initial_k
                self.last_reason = "initial"
            self.decision_log.append(
                (self.windows_done, self.current_k, self.last_reason, self.probes_done)
            )

    def cost(self, k: int, load: int | None = None) -> float:
        if self.load_cost_tables is not None and self.load_buckets is not None:
            active_load = self.current_load if load is None else load
            idx = len(self.load_buckets) - 1
            for i, upper in enumerate(self.load_buckets):
                if active_load <= upper:
                    idx = i
                    break
            tables = (
                self._load_tables_online
                if self.online_cost and self._load_tables_online is not None
                else self.load_cost_tables
            )
            assert tables is not None
            return tables[idx][k]
        if self.cost_table is not None:
            if self.online_cost and self._cost_table_online is not None:
                return self._cost_table_online[k]
            return self.cost_table[k]
        return 1.0 + self.cost_slope * k

    def _compute_allowed_arms(self) -> list[int]:
        if self.max_latency_ratio is None:
            return list(self.arms)
        ref_k = self.latency_ref_k if self.latency_ref_k is not None else self.arms[0]
        if ref_k not in self.arms:
            raise ValueError(f"latency_ref_k={ref_k} must be one of arms {self.arms}")
        budgets = [self.max_latency_ratio * self.cost(ref_k)]
        if self.load_cost_tables is not None and self.load_buckets is not None:
            budgets = [
                self.max_latency_ratio * table[ref_k]
                for table in self.load_cost_tables
            ]
        allowed = []
        for k in self.arms:
            ok = True
            if self.load_cost_tables is not None and self.load_buckets is not None:
                ok = all(
                    table[k] <= budget + 1e-9
                    for table, budget in zip(self.load_cost_tables, budgets)
                )
            else:
                ok = self.cost(k) <= budgets[0] + 1e-9
            if ok:
                allowed.append(k)
        return allowed

    def reset(self) -> None:
        """Reset controller state (used by tests and elastic reconfiguration)."""
        self.current_k = 0
        self.decision_log.clear()
        self.__post_init__()

    @property
    def row_size(self) -> int:
        return 2 * self.max_k + 4

    def expected_length(self, p: Sequence[float], k: int) -> float:
        return self.tracker.expected_length(p, k)

    def predicted_speed(self, k: int, extrapolate: bool = True) -> float:
        p = self.tracker.predict_survival(
            extrapolate=extrapolate,
            observed_limit=self.current_k if extrapolate else None,
        )
        return self.tracker.expected_length(p, k) / self.cost(k)

    # ------------------------------------------------------------------
    # Local observation accumulation (scheduler side)
    # ------------------------------------------------------------------
    def record_request_result(
        self, num_drafted: int, num_accepted: int, running: int
    ) -> None:
        """Accumulate one scheduler step's per-request draft outcome."""
        drafted = min(max(0, num_drafted), self.max_k)
        accepted = min(max(0, num_accepted), self.max_k)
        for i in range(drafted):
            self._local_drafted[i] += 1
        for i in range(accepted):
            self._local_accepted[i] += 1
        if running > self._local_max_running:
            self._local_max_running = running
        if drafted > 0:
            self._local_req_count += 1
            if accepted / drafted < self.fairness_min_acceptance_rate:
                self._local_low_accept_count += 1

    def record_step_timing(self, step_ms: float) -> None:
        """Record this rank's observed decode-step wall time (no GPU sync)."""
        if step_ms > self._local_step_ms:
            self._local_step_ms = step_ms

    def local_row(self) -> list[float]:
        """Return and reset this rank's per-step row for DP state all-gather."""
        row = (
            [float(x) for x in self._local_drafted]
            + [float(x) for x in self._local_accepted]
            + [
                float(self._local_max_running),
                float(self._local_step_ms),
                float(self._local_req_count),
                float(self._local_low_accept_count),
            ]
        )
        self._local_drafted = [0] * self.max_k
        self._local_accepted = [0] * self.max_k
        self._local_max_running = 0
        self._local_step_ms = 0.0
        self._local_req_count = 0
        self._local_low_accept_count = 0
        return row

    # ------------------------------------------------------------------
    # Deterministic update over all-gathered DP rows (every rank runs this)
    # ------------------------------------------------------------------
    def observe_dp_rows(self, rows: Sequence[Sequence[float]]) -> None:
        if not rows:
            return
        drafted = [0] * self.max_k
        accepted = [0] * self.max_k
        max_running = 0
        step_ms = 0.0
        req_count = 0
        low_accept_count = 0
        for row in rows:
            if len(row) != self.row_size:
                raise ValueError(
                    f"expected SMGS row of length {self.row_size}, got {len(row)}"
                )
            for i in range(self.max_k):
                drafted[i] += int(round(row[i]))
                accepted[i] += int(round(row[self.max_k + i]))
            max_running = max(max_running, int(round(row[-4])))
            step_ms = max(step_ms, float(row[-3]))
            req_count += int(round(row[-2]))
            low_accept_count += int(round(row[-1]))
        if not any(drafted):
            return
        for i in range(self.max_k):
            self._win_drafted[i] += drafted[i]
            self._win_accepted[i] += accepted[i]
        self._win_max_running = max(self._win_max_running, max_running)
        self._win_req_count += req_count
        self._win_low_accept_count += low_accept_count
        if step_ms > 0.0:
            self._win_step_ms_sum += step_ms
            self._win_step_ms_count += 1
            self._win_step_ms_samples.append(step_ms)
        self._win_observed_steps += 1
        if self._win_observed_steps < self.window_steps:
            return
        self._finish_window()

    def _eligible_arms(self) -> list[int]:
        if self.max_step_latency_ms is None:
            return list(self._allowed_arms)
        eligible = [
            k
            for k in self._allowed_arms
            if self.cost(k) <= self.max_step_latency_ms + 1e-9
        ]
        return eligible or [self._allowed_arms[0]]

    def _observe_window_latency(self) -> None:
        if self._win_req_count > 0:
            self.low_accept_frac = self._win_low_accept_count / self._win_req_count
        if self._win_step_ms_count <= 0:
            return
        avg_ms = self._win_step_ms_sum / self._win_step_ms_count
        self.last_step_ms = avg_ms
        if self._win_step_ms_samples:
            samples = sorted(self._win_step_ms_samples)
            idx = min(len(samples) - 1, int(round(0.99 * (len(samples) - 1))))
            window_p99 = samples[idx]
            if self.tail_p99_ms <= 0.0:
                self.tail_p99_ms = window_p99
            else:
                decay = self.tail_latency_ewma_decay
                self.tail_p99_ms = (
                    decay * self.tail_p99_ms + (1.0 - decay) * window_p99
                )
        if not self.online_cost:
            return
        lr = self.online_cost_lr
        if self._load_tables_online is not None and self.load_buckets is not None:
            idx = len(self.load_buckets) - 1
            for i, upper in enumerate(self.load_buckets):
                if self.current_load <= upper:
                    idx = i
                    break
            table = self._load_tables_online[idx]
            if self.current_k in table:
                table[self.current_k] = lr * avg_ms + (1.0 - lr) * table[
                    self.current_k
                ]
        elif self._cost_table_online is not None and self.current_k in self._cost_table_online:
            table = self._cost_table_online
            table[self.current_k] = lr * avg_ms + (1.0 - lr) * table[self.current_k]

    def _next_shallower(self, arm: int) -> int:
        shallower = [a for a in self._allowed_arms if a < arm]
        return shallower[-1] if shallower else self._allowed_arms[0]

    def _update_guards(self) -> None:
        tail_breach = (
            self.max_tail_latency_ms is not None
            and self.tail_p99_ms > self.max_tail_latency_ms
        )
        fair_breach = (
            self.fairness_max_low_accept_frac is not None
            and self.low_accept_frac > self.fairness_max_low_accept_frac
        )
        if tail_breach or fair_breach:
            self._guard_active = True
            self.guard_reason = (
                "tail_guard"
                if tail_breach
                else "fairness_guard"
            )
            return
        if not self._guard_active:
            self.guard_reason = None
            return
        tail_ok = self.max_tail_latency_ms is None or (
            self.tail_p99_ms <= self.max_tail_latency_ms * self.tail_guard_hysteresis
        )
        fair_ok = self.fairness_max_low_accept_frac is None or (
            self.low_accept_frac
            <= self.fairness_max_low_accept_frac * self.fairness_guard_hysteresis
        )
        if tail_ok and fair_ok:
            self._guard_active = False
            self.guard_reason = None

    def _apply_guard(self) -> None:
        current = self.current_k if self.current_k in self._allowed_arms else self._allowed_arms[0]
        target = current
        if self.max_tail_latency_ms is not None and (
            self.tail_p99_ms > self.max_tail_latency_ms
            or self.guard_reason == "tail_guard"
        ):
            cap = self.tail_guard_cap_k
            target = min(target, cap if cap is not None else self._next_shallower(current))
        if self.fairness_max_low_accept_frac is not None and (
            self.low_accept_frac > self.fairness_max_low_accept_frac
            or self.guard_reason == "fairness_guard"
        ):
            cap = self.fairness_cap_k
            target = min(target, cap if cap is not None else self._next_shallower(current))
        target = min(target, current)
        if target not in self._allowed_arms:
            target = self._allowed_arms[0]
        self.current_k = target
        self._probe_in_progress = False
        self.last_reason = self.guard_reason or "guard"

    def _finish_window(self) -> None:
        if self._win_max_running > 0:
            self.current_load = self._win_max_running
        self._observe_window_latency()
        self.tracker.update(
            self._win_drafted,
            self._win_accepted,
            self.windows_done,
            self.change_detect_threshold,
            self.change_decay,
        )
        self.windows_done += 1
        self._win_drafted = [0] * self.max_k
        self._win_accepted = [0] * self.max_k
        self._win_max_running = 0
        self._win_step_ms_sum = 0.0
        self._win_step_ms_count = 0
        self._win_step_ms_samples = []
        self._win_req_count = 0
        self._win_low_accept_count = 0
        self._win_observed_steps = 0
        if self._probe_in_progress:
            self._probe_in_progress = False
            self._non_probe_windows = 0
            self.probes_done += 1
        else:
            self._non_probe_windows += 1

        self._update_guards()
        if self._guard_active:
            self._apply_guard()
            self.decision_log.append(
                (self.windows_done, self.current_k, self.last_reason, self.probes_done)
            )
            return

        if (
            self.probe_period > 0
            and self._non_probe_windows >= self.probe_period
        ):
            should_probe = self.probe_mode != "gain_direct"
            if self.probe_mode == "gain":
                eligible = self._eligible_arms()
                current = (
                    self.current_k if self.current_k in eligible else eligible[0]
                )
                extrapolated_best = max(eligible, key=lambda k: self.predicted_speed(k))
                probe_k = self.probe_k or self._allowed_arms[-1]
                should_probe = (
                    probe_k in eligible
                    and extrapolated_best > current
                    and self.predicted_speed(extrapolated_best)
                    >= self.predicted_speed(current) * (1.0 + self.probe_min_gain)
                )
            if should_probe:
                self.current_k = self.probe_k or self._allowed_arms[-1]
                self._probe_in_progress = True
                self.last_reason = "periodic_probe"
                self.decision_log.append(
                    (
                        self.windows_done,
                        self.current_k,
                        self.last_reason,
                        self.probes_done,
                    )
                )
                return
            self._non_probe_windows = 0

        eligible = self._eligible_arms()
        best = max(
            eligible,
            key=lambda k: self.predicted_speed(k),
        )
        current = self.current_k if self.current_k in eligible else best
        if self.probe_mode == "gain" and best > current:
            # Deeper arms are unobserved under the current regime; let the
            # gain-gated probe verify them instead of switching on extrapolation.
            best = current
        elif self.probe_mode == "gain_direct" and best > current:
            best_score = self.predicted_speed(best)
            if best_score < self.predicted_speed(current) * (
                1.0 + self.probe_min_gain
            ):
                best = current
        cur_score = self.predicted_speed(current)
        best_score = self.predicted_speed(best)
        if (
            best != current
            and self.windows_done > self.min_dwell_windows
            and best_score > cur_score * (1.0 + self.hysteresis)
        ):
            self.current_k = best
            self.last_reason = "exploit_switch"
        else:
            self.current_k = current
            self.last_reason = "exploit_keep"
        self.decision_log.append(
            (self.windows_done, self.current_k, self.last_reason, self.probes_done)
        )

    def reset_window(self, current_k: int | None = None) -> None:
        """Optionally force the next window's arm (used by tests/elastic reset)."""
        if current_k is not None:
            if current_k not in self._allowed_arms:
                raise ValueError(
                    f"K={current_k} not in allowed arms {self._allowed_arms}"
                )
            self.current_k = current_k
            self.last_reason = "forced"
        self._win_drafted = [0] * self.max_k
        self._win_accepted = [0] * self.max_k
        self._win_max_running = 0
        self._win_step_ms_sum = 0.0
        self._win_step_ms_count = 0
        self._win_step_ms_samples = []
        self._win_req_count = 0
        self._win_low_accept_count = 0
        self._win_observed_steps = 0
        self._probe_in_progress = False

    @classmethod
    def from_config(cls, cfg: Any, max_k: int) -> SMGSController:
        """Build from ``SMGSConfig`` or any object with the same attributes."""
        arms = sorted(set(cfg.arms if cfg.arms is not None else range(1, max_k + 1)))
        if cfg.initial_k is not None:
            initial_k = cfg.initial_k
        elif 3 in arms:
            initial_k = 3
        else:
            initial_k = arms[len(arms) // 2]
        if initial_k not in arms:
            raise ValueError(f"initial_k={initial_k} must be one of arms {arms}")
        ctrl = cls(
            max_k=max_k,
            arms=arms,
            initial_k=initial_k,
            window_steps=cfg.window_steps,
            probe_period=cfg.probe_period,
            probe_k=cfg.probe_k,
            probe_mode=getattr(cfg, "probe_mode", "periodic"),
            probe_min_gain=getattr(cfg, "probe_min_gain", 0.02),
            initial_probe=cfg.initial_probe,
            decay=cfg.decay,
            change_detect_threshold=getattr(cfg, "change_detect_threshold", 0.15),
            change_decay=getattr(cfg, "change_decay", 0.25),
            prior=cfg.prior,
            hysteresis=cfg.hysteresis,
            min_dwell_windows=cfg.min_dwell_windows,
            cost_table={int(k): float(v) for k, v in cfg.cost_table.items()}
            if cfg.cost_table is not None
            else None,
            load_buckets=getattr(cfg, "load_buckets", None),
            load_cost_tables=[
                {int(arm): float(cost) for arm, cost in table.items()}
                for table in getattr(cfg, "load_cost_tables", None)
            ]
            if getattr(cfg, "load_cost_tables", None) is not None
            else None,
            cost_slope=cfg.cost_slope,
            online_cost=getattr(cfg, "online_cost", False),
            online_cost_lr=getattr(cfg, "online_cost_lr", 0.2),
            max_step_latency_ms=getattr(cfg, "max_step_latency_ms", None),
            max_tail_latency_ms=getattr(cfg, "max_tail_latency_ms", None),
            tail_latency_ewma_decay=getattr(
                cfg, "tail_latency_ewma_decay", 0.5
            ),
            tail_guard_hysteresis=getattr(cfg, "tail_guard_hysteresis", 0.9),
            tail_guard_cap_k=getattr(cfg, "tail_guard_cap_k", None),
            fairness_max_low_accept_frac=getattr(
                cfg, "fairness_max_low_accept_frac", None
            ),
            fairness_min_acceptance_rate=getattr(
                cfg, "fairness_min_acceptance_rate", 0.05
            ),
            fairness_guard_hysteresis=getattr(
                cfg, "fairness_guard_hysteresis", 0.9
            ),
            fairness_cap_k=getattr(cfg, "fairness_cap_k", None),
            max_latency_ratio=cfg.max_latency_ratio,
            latency_ref_k=cfg.latency_ref_k,
        )
        return ctrl
