# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for Synchronized Marginal-Gain Speculation (SMGS)."""

from typing import Literal

from pydantic import Field

from vllm.config.utils import config


@config
class SMGSConfig:
    """Cross-DP, acceptance- and cost-aware speculative depth control.

    SMGS turns the speculative depth K from a startup constant into a runtime
    control variable. All DP ranks exchange aggregate acceptance counters
    through the existing DP state sync and run the same deterministic policy,
    so every rank always uses the same K. See
    ``vllm/v1/core/sched/smgs.py`` for the policy implementation.
    """

    enabled: bool = True
    """Set to false to keep the SMGS block in the config but disable it."""

    arms: list[int] | None = None
    """Candidate depths K to consider. ``None`` means ``1..num_speculative_tokens``."""

    initial_k: int | None = None
    """Initial depth. Defaults to 3 when available, otherwise the middle arm."""

    window_steps: int = Field(default=32, ge=1)
    """Decode steps accumulated before the controller re-evaluates K."""

    probe_period: int = Field(default=4, ge=0)
    """After this many non-probe windows, force a synchronized probe window at
    ``probe_k`` to refresh acceptance estimates of deeper positions.
    Zero disables periodic probing."""

    probe_k: int | None = None
    """Depth used for probe windows. Defaults to the largest arm allowed by the
    latency budget."""

    probe_mode: Literal["periodic", "gain", "gain_direct"] = "periodic"
    """Exploration trigger. ``periodic`` probes every ``probe_period`` windows.
    ``gain`` only spends a probe window when extrapolating the observed
    acceptance prefix predicts a deeper arm with at least ``probe_min_gain``
    relative gain, avoiding probes in persistently low-acceptance regimes.
    ``gain_direct`` skips probe windows and promotes a deeper arm directly when
    the extrapolated gain exceeds ``probe_min_gain`` and hysteresis."""

    probe_min_gain: float = Field(default=0.02, ge=0.0)
    """Minimum predicted relative speed gain required for a gain-mode probe."""

    initial_probe: bool = True
    """If true, start with one probe window at ``probe_k``."""

    decay: float = Field(default=0.94, gt=0.0, le=1.0)
    """EWMA retention factor for per-position survival estimates per window."""

    change_detect_threshold: float = Field(default=0.15, ge=0.0, lt=1.0)
    """Maximum per-position difference between a fresh window and the EWMA that
    triggers faster forgetting. Set to 0 to disable change detection."""

    change_decay: float = Field(default=0.25, gt=0.0, le=1.0)
    """Retention factor used on detected change windows (capped at decay)."""

    prior: float = Field(default=0.5, gt=0.0, lt=1.0)
    """Prior survival probability used before a position is observed."""

    hysteresis: float = Field(default=0.03, ge=0.0)
    """Relative score improvement required before changing the exploitation arm."""

    min_dwell_windows: int = Field(default=1, ge=0)
    """Minimum number of completed windows at an arm before switching."""

    cost_table: dict[int, float] | None = None
    """Measured T(K) in milliseconds for each arm. If unset, the controller uses
    the dimensionless relative cost ``1 + cost_slope * K``. Cost tables can be
    calibrated offline per model/hardware, or extended online in the future."""

    load_buckets: list[int] | None = None
    """Upper bounds (inclusive) of per-engine running requests for load-aware
    cost tables. Must have the same length as ``load_cost_tables``."""

    load_cost_tables: list[dict[int, float]] | None = None
    """Optional per-load T(K) tables. The first bucket whose upper bound is >=
    the observed per-engine running load selects the table."""

    cost_slope: float = Field(default=0.1, gt=0.0)
    """Per-depth relative cost slope used when ``cost_table`` is unset."""

    online_cost: bool = False
    """Opt-in experimental calibration of the active (load bucket, arm) cost
    entry from scheduler decode-step wall times (no GPU synchronization).
    Disabled by default because completion-interval timing can be noisy under
    async batching; prefer calibrated load tables unless validated."""

    online_cost_lr: float = Field(default=0.2, gt=0.0, le=1.0)
    """EWMA learning rate for online per-(load, arm) cost updates."""

    max_step_latency_ms: float | None = Field(default=None, gt=0.0)
    """Optional tail guard: exclude arms whose estimated step latency exceeds
    this budget, and veto probes into over-budget arms."""

    max_latency_ratio: float | None = Field(default=None, gt=1.0)
    """Optional tail-budget proxy: only arms with ``T(K) <= ratio * T(K_ref)``
    are eligible. ``None`` disables the constraint."""

    latency_ref_k: int | None = None
    """Reference depth for ``max_latency_ratio``. Defaults to the smallest arm."""

    consensus: Literal["aggregate"] = "aggregate"
    """Consensus mode. SMGS all-gathers per-rank acceptance counts and each rank
    runs the same deterministic policy over the aggregated counts. This yields
    one identical K for the whole DP group without per-rank recommendation
    disagreement; no other consensus mode is currently implemented."""

    def __post_init__(self) -> None:
        if self.arms is not None:
            if not self.arms:
                raise ValueError("smgs.arms must not be empty")
            if any(k <= 0 for k in self.arms):
                raise ValueError(f"smgs.arms must be positive, got {self.arms}")
            if len(set(self.arms)) != len(self.arms):
                raise ValueError(f"smgs.arms contains duplicates: {self.arms}")
        if self.initial_k is not None and self.initial_k <= 0:
            raise ValueError("smgs.initial_k must be positive")
        if self.probe_k is not None and self.probe_k <= 0:
            raise ValueError("smgs.probe_k must be positive")
        if self.cost_table is not None:
            for k, value in self.cost_table.items():
                if k <= 0 or value <= 0:
                    raise ValueError(
                        "smgs.cost_table keys and values must be positive, got "
                        f"{(k, value)}"
                    )
        if self.latency_ref_k is not None and self.latency_ref_k <= 0:
            raise ValueError("smgs.latency_ref_k must be positive")
        if (self.load_buckets is None) != (self.load_cost_tables is None):
            raise ValueError(
                "smgs.load_buckets and smgs.load_cost_tables must be set together"
            )
        if self.load_buckets is not None and self.load_cost_tables is not None:
            if len(self.load_buckets) != len(self.load_cost_tables):
                raise ValueError(
                    "smgs.load_buckets and smgs.load_cost_tables must have the "
                    "same length"
                )
            if not self.load_buckets or any(b <= 0 for b in self.load_buckets):
                raise ValueError("smgs.load_buckets must be positive")
            if any(
                b2 <= b1
                for b1, b2 in zip(self.load_buckets, self.load_buckets[1:])
            ):
                raise ValueError("smgs.load_buckets must be strictly increasing")
            for table in self.load_cost_tables:
                for k, value in table.items():
                    if k <= 0 or value <= 0:
                        raise ValueError(
                            "smgs.load_cost_tables keys and values must be positive"
                        )
