# Synchronized Marginal-Gain Speculation (SMGS)

SMGS is an experimental, cross-DP runtime policy that chooses the speculative
depth `K` from observed per-position acceptance and a calibrated step-latency
table. It is implemented for the GPU Model Runner v2 path and currently requires
a MoE target with `data_parallel_size > 1`; external KV connectors are rejected
until their cache keys/layouts are namespaced by depth (see below).

## Usage

Pass an `smgs` block inside `--speculative-config`. `num_speculative_tokens`
is the maximum depth; `arms` lists the candidate depths.

```bash
vllm serve <checkpoint> \
  --data-parallel-size 8 \
  --speculative-config '{
    "method": "mtp",
    "num_speculative_tokens": 7,
    "index_share_for_mtp_iteration": true,
    "smgs": {
      "arms": [3, 5, 7],
      "window_steps": 32,
      "probe_period": 4,
      "initial_probe": true,
      "probe_mode": "gain",
      "probe_min_gain": 0.02,
      "change_detect_threshold": 0.15,
      "change_decay": 0.25,
      "cost_table": {"3": 8.0, "5": 9.5, "7": 10.3}
    }
  }'
```

`cost_table` is the measured per-step latency in milliseconds for each arm on
the target model/hardware; omit it to use the dimensionless relative cost
`1 + cost_slope * K` (useful only when absolute times are unavailable). For
load-dependent costs, pass `load_buckets` (inclusive upper bounds of per-engine
running requests) together with `load_cost_tables` (one T(K) table per bucket):

```json
"load_buckets": [1, 4, 8],
"load_cost_tables": [
  {"3": 8.015, "5": 9.477, "7": 10.304},
  {"3": 11.219, "5": 13.145, "7": 15.071},
  {"3": 13.302, "5": 16.056, "7": 19.08}
]
```

The controller selects the first bucket whose upper bound covers the observed
per-engine load. The controller also supports a tail-budget proxy with
`max_latency_ratio` and `latency_ref_k`, which removes arms whose table cost
exceeds `ratio * cost(ref_k)` in any load bucket (including the probe arm), and
an optional `max_step_latency_ms` guard that filters over-budget arms and vetoes
over-budget probes. An opt-in `online_cost` path can EWMA-calibrate the active
(load bucket, arm) entry from scheduler decode-step wall times without a GPU
sync; it is disabled by default because async completion-interval timing was
too noisy in early experiments.

## How it works

1. The scheduler reports each rank's per-position drafted/accepted counts for
   the latest step as a compact float row.
2. `ParallelConfig.sync_dp_state` all-gathers all ranks' rows on every step
   while SMGS is enabled. Every rank feeds the identical all-gathered rows to
   its deterministic `SMGSController`, so all ranks switch to the same `K` on
   the same step without per-rank recommendation disagreement.
3. Per-position survival probabilities are updated with an EWMA at each
   `window_steps` decode-step window. The policy maximizes
   `L(K)/T(K) = (1 + sum p_i) / T(K)` over eligible arms, with hysteresis and
   a minimum dwell time.
4. Because a position is only observed when the current arm drafts it, the
   controller schedules synchronized probe windows. `probe_mode="periodic"`
   probes every `probe_period` windows; `probe_mode="gain"` only spends a probe
   when the recently observed shallow prefix extrapolates to a deeper arm with
   at least `probe_min_gain` predicted speed gain. Stale deep positions from an
   older regime are ignored, and in gain mode deeper arms require a probe to
   promote. `probe_mode="gain_direct"` instead promotes directly when the
   extrapolated gain exceeds `probe_min_gain` and hysteresis, avoiding probe
   windows in rapidly alternating workloads. A detected change window can use
   `change_decay` to forget a stale regime faster.
5. Draft CUDA graphs are captured for every arm at startup
   (`SpeculatorCudaGraphManager`); the scheduler hands the selected `arm` to
   the speculator each step through the existing
   `num_spec_tokens_to_schedule` path. Target CUDA graphs are sized for the
   corresponding `1 + K` query widths.

## Limitations (current prototype)

- Requires MoE + DP > 1 and GPU Model Runner v2; incompatible with
  `num_speculative_tokens_per_batch_size`, adaptive verification, and external
  KV connectors (a cache namespace/version scheme for per-K layouts is future
  work; cross-K Mooncake reuse was observed to fail with buffer-size errors).
- `cost_table` is calibrated offline; online `T(K, load)` learning and p95/p99
  tail constraints beyond the `max_latency_ratio` proxy are future work.
- Online tail and fairness guards are opt-in. `max_tail_latency_ms` tracks the
  EWMA of window p99 decode-step completion latency (measured without GPU sync)
  and caps K to `tail_guard_cap_k` (default: next shallower arm) while the
  budget is exceeded, with `tail_guard_hysteresis` for release and probe veto
  while active. `fairness_max_low_accept_frac` tracks the fraction of decode
  requests whose accepted/drafted ratio is below
  `fairness_min_acceptance_rate`; when too many requests are low-acceptance it
  caps K to `fairness_cap_k` (default: next shallower arm) and vetoes probes.
  Both guards reset from their EWMA/window statistics and remain disabled when
  the corresponding field is unset. In live mixed high+sonnet experiments the
  guards activate and cap K to 5 on every rank deterministically, but because
  many mixed requests are low-acceptance the fairness guard stays active most
  windows and costs ~4-6% throughput vs unguarded `gain_direct`; client p99 did
  not improve under the noisy async step_ms proxy. They are therefore opt-in
  safety/ablation controls, not a free performance win.
- DP state sync is forced every engine step while SMGS is enabled. The control
  path has been validated end-to-end on a single 8x H20-3e node with Qwen4 MTP
  (DP=8): all ranks selected the same arm at every logged window and completed
  high-yield -> low-acceptance -> high-yield workloads with zero request errors.
  Idle DP ranks' dummy batches use the same selected K as active ranks for both
  draft proposal count and target query length (propagated through
  `EngineCoreProc.execute_dummy_batch`), which is required for draft DP/EP
  collectives to agree and to avoid active ranks waiting on maxK-shaped dummy
  forwards.
- Measured on Qwen4/H20 DP8 with wd=16/probe=4: adaptive high-yield/sonnet/high
  per-user throughput 579.8/295.3/577.4 tok/s (0 errors), vs frozen-K3
  464.0/315.2/457.7 and single-K historical K7 570.1/286.6/--; every logged
  window had identical K across all 8 DP ranks. With gain-gated probing and
  change detection the same high/sonnet/high sequence reached
  575.6/310.7/574.3 tok/s (0 errors; sonnet within 2.5% of static K3 318.6,
  282 windows all 8 ranks agreed). On short high<->sonnet regimes periodic
  probe_period=16 did not beat probe_period=4 (recovery was slower); window/decay
  tuning plus exact p99/fairness constraints and online cost-table calibration
  remain future work.
- Continuous mixed high+sonnet (3 seeds, c1 n32 / c16 n48): `probe_mode="gain_direct"`
  (no probe windows; direct promotion when extrapolated shallow-prefix gain
  exceeds threshold) gives 421.4/364.8 per-user/aggregate at c1 and
  238.3/2705.2 at c16, beating static K3/K5/K7 at both concurrency levels in
  throughput with 0 errors and 0 rank-consensus mismatches. ITL p99 remains
  slightly worse than static K5 (c1 3.99 vs 3.57ms; c16 7.94 vs 7.87ms), so
  tail/fairness guards remain future work. On sequential high/sonnet/high,
  gain_direct reaches 562.7/303.4/565.5 tok/s vs gain mode 575.6/310.7/574.3;
  both modes are configurable.

## Validation snapshot

- Qwen4-35B-A3B MTP, 8x H20-3e DP=8, c389 overlay runtime.
- Sequential high/sonnet/high (c=1, n=16): gain-gated controller reaches
  575.6/310.7/574.3 per-user tok/s with 0 errors; static K3/K5/K7 baselines are
  456.8/523.5/570.1 on high and 318.6/303.3/286.6 on sonnet.
- Continuous mixed high+sonnet (3 seeds, c1 n32 / c16 n48): load-aware gain
  controller obtains 402.7 / 232.9 per-user tok/s and 350.6 / 2661.4 aggregate
  tok/s at c1/c16, vs static K5 407.8/234.8 and 362.3/2680.0. c16 load buckets
  shift selection from K7 to K5 and improve aggregate throughput ~1.3% over the
  c1-calibrated cost table, but tail (p99) and c1 mixed behavior are not yet
  optimal. Online cost calibration and fairness/tail guards remain future work.
