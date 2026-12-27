# Measuring Feature Freshness vs. Computing Cost in Real-Time News Recommendation: An Offline Chronological Replay Benchmark

> **Document Status**: Technical Article Framework (Pending Real MIND-small Execution).  
> The benchmark code, automated verification suite, and figure-generation pipeline have been verified end-to-end on a deterministic synthetic dataset (`SYNTHETIC`). Because raw MIND-small archives require direct user acceptance of the Microsoft Research License Terms, all empirical tables, numeric conclusions, and figure panels below are marked `[PENDING: REAL MIND-SMALL RUN]` and will be populated directly from `results/mind-small/` after executing the real dataset benchmark.

---

## 1. Engineering Problem: Feature Freshness vs. Computing Cost

Production news recommendation systems operate under tight temporal decay. Unlike catalogs whose popularity shifts over weeks, breaking articles experience sharp engagement spikes within minutes to hours of publication. Online behavioral features—particularly rolling click-through rate (CTR) and recent impression volume—capture emerging engagement well before daily retrained models react.

Fresher features, however, carry measurable infrastructure cost along two independent engineering axes:

1. **Refresh cadence (how frequently feature snapshots advance)**: Updating feature tables every 24 hours or 6 hours minimizes state writes, but leaves ranking models serving stale CTR estimates. Tightening cadence from hourly (`60min`) to near-real-time (`10min`), per-minute (`1min`), or event-driven per-request evaluation cuts snapshot staleness while increasing scheduling dispatch and state-mutation frequency.
2. **State maintenance architecture (how rolling windows are computed)**: Periodic batch jobs often recompute an entire 24-hour aggregate from scratch at every boundary. Even with time-indexed storage, full-window recomputation scans the active window on every trigger, scaling work linearly with refresh frequency. Exact incremental sliding-window maintenance instead adds newly arrived events and expires events leaving the lower bound, keeping event touches roughly proportional to stream volume.

Public evaluations frequently conflate model complexity, silent time leakage, and unisolated timings that mix feature computation with scoring or disk I/O. This work defines a deterministic offline chronological replay benchmark on timestamped news impressions (the Microsoft News Dataset, MIND-small; Wu et al., ACL 2020) to answer two concrete questions:

- **Question 1 (Freshness vs. Quality and Cost)**: Holding the scoring formula and 24-hour window fixed, how do ranking quality (`nDCG@10`, `MRR`) and single-threaded feature-maintenance CPU cost vary across six cadences (`24h`, `6h`, `60min`, `10min`, `1min`, `event_driven`), with `60min` vs. `10min` as the primary comparison?
- **Question 2 (Incremental vs. Full-Window Maintenance)**: When both implementations compute bit-identical integer counts over the exact same window, how much CPU time and row scanning does incremental maintenance save over time-indexed full-window recomputation at `60min` and `10min`?

Because this benchmark isolates feature freshness using a single rolling CTR feature and a custom chronological replay protocol, its ranking metrics are **not directly comparable to the official MIND leaderboard**.

---

## 2. Experimental Protocol and Anti-Leakage Design

Credible offline freshness evaluation requires strict causal hygiene: no impression may observe its own clicks, concurrent same-second clicks, or future events. All parameters live in `configs/main.toml` and are enforced by automated tests.

### 2.1 Dataset, Schema, and Split Integrity

The real benchmark ingests **MIND-small** (`MINDsmall_train.zip` and `MINDsmall_dev.zip`), reading `train/behaviors.tsv` and `dev/behaviors.tsv` (Wu et al., ACL 2020). Each row supplies `impression_id`, `user_id`, `time`, `history`, and `impressions` (`news_id-label` tokens with `label ∈ {0, 1}`).

Timestamps (`MM/DD/YYYY HH:MM:SS AM/PM`, no timezone offset) are parsed into UTC-naive epoch seconds (`calendar.timegm`) so midnight alignment and periodic boundaries never depend on host timezone or daylight-saving settings. The loader validates strict chronological separation (`max(train.ts) < min(dev.ts)`), raising an error on overlap, and logs malformed rows, invalid tokens, empty candidate lists, and duplicate `(impression_id, news_id)` entries in `manifest.json`. The `train` split serves strictly as historical warm-up (plus trailing events whose delayed arrival crosses into `dev`); all metrics and normalized costs are evaluated solely on `dev`.

### 2.2 Arrival Delay and Half-Open Window Visibility

To reflect real ingestion lag (client buffering, transport, stream aggregation, and sink flushes), an impression logged at timestamp `s` makes its candidate `(news_id, label)` feedback visible at arrival timestamp `a = s + D`, with default `D = 300` seconds (5 minutes) and a zero-delay sensitivity check (`D = 0` seconds) at `60min` and `10min`.

For a `dev` request at timestamp `t` reading snapshot boundary `b <= t` with rolling window `W = 86,400` seconds (24 hours), feedback with arrival time `a` is visible **if and only if**:

$$b - W \le a < b$$

The lower bound is inclusive (`b - W` kept; `b - W - 1` expired) and the upper bound is strictly open (`a < b`). Even under `event_driven` (`b = t`) and `D = 0`, an event at second `t` has `a = t` and is excluded, preventing self-leakage and making predictions invariant to the order of same-second impressions.

### 2.3 Refresh Cadences and Snapshot Age

Six cadences span daily batch to event-driven updates:

- **Periodic (`24h`, `6h`, `60min`, `10min`, `1min`)**: For period `P ∈ {86400, 21600, 3600, 600, 60}`, boundary `b(t) = floor(t / P) * P` in UTC-naive seconds.
- **Event-driven (`event_driven`)**: Boundary `b(t) = t`.

Logical snapshot age `t - b(t)` (mean and P95 across `dev`) captures staleness from refresh cadence alone; effective age from raw click generation is `(t - b(t)) + D`.

### 2.4 Scoring, Deterministic Tie-Breaking, and Ranking Metrics

Every candidate article `i` is scored purely by its Bayesian-smoothed 24-hour CTR from snapshot `b`:

$$\text{score}(i, b) = \frac{c_i(b) + p_0 \cdot m}{n_i(b) + m} = \frac{c_i(b) + 1.0}{n_i(b) + 20.0}$$

using exact integer counts `n_i(b)` and `c_i(b)`, global prior `p_0 = 0.05`, and prior weight `m = 20`. Cold-start candidates (`n_i(b) = 0`) receive `0.05` and are tracked via `cold_start_rate`. To prevent input-order or label-order bias among ties, candidates are ordered by the deterministic, label-free sort key `(-score, -n_i, news_id)`.

After ranking is finalized, labels are evaluated using:

- **nDCG@10**: Binary relevance with `1 / log2(rank + 1)` discount over the top `min(10, len(candidates))`, normalized by `IDCG@10`.
- **MRR (official MIND definition)**: Following `msnews/MIND/evaluate.py`, for `K >= 1` clicked candidates at 1-based ranks `r_1, ..., r_K`, `MRR = (1 / K) * sum(1 / r_j)`.

Zero-click `dev` impressions have undefined IDCG and MRR; they are counted in `manifest.json` and excluded from ranking-metric averages while still contributing impression feedback to subsequent windows.

### 2.5 Paired User-Clustered Bootstrap

Because users issue multiple `dev` impressions, naive request-level intervals underestimate variance. Every paired delta (`ΔnDCG@10`, `ΔMRR`) is computed on identical evaluated `dev` requests and summarized with `1,000` user-clustered bootstrap replicates (`seed = 42`), resampling unique `user_id` clusters with replacement for percentile 95% confidence intervals.

### 2.6 Incremental vs. Time-Indexed Full Recomputation

To ensure an algorithmically fair comparison, both implementations read the exact same pre-indexed, arrival-sorted Compact Sparse Row (`FeedbackStream`) integer arrays:

- **`IncrementalState`**: Maintains two monotonic pointers `(lo, hi)` and exact `int64` arrays `impressions` and `clicks`. Advancing from `b_old` to `b_new` expires `[old_lo, min(old_hi, new_lo))` and adds `[max(old_hi, new_lo), new_hi)`, skipping unchanged boundaries and handling jumps exceeding `W` without redundant add-then-subtract work.
- **`FullRecomputeState`**: Locates the active slice `[new_lo, new_hi)` via binary search (`np.searchsorted`) and aggregates counts via vectorized C-speed `np.bincount` rather than Python loops.

Both implementations are checked for `0 <= c <= n` invariants, identical ranking hashes (`ranking_sha256`), and zero nDCG@10 difference (`abs_ndcg10_diff == 0.0`) on `60min` and `10min`.

### 2.7 Subprocess-Isolated Cost Measurement

Each cell `(config_id, timing_path, round)` runs in a fresh, single-threaded Python subprocess (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`) in alternating forward/reverse order across `R = 3` rounds (`8 configs × 2 paths × 3 rounds = 48` runs). Two post-parsing paths are timed separately:

1. **`feature_maintenance`**: Initial feature-table build at `start_ts` plus all boundary updates across `dev`, excluding candidate scoring.
2. **`full_replay`**: Feature maintenance plus candidate scoring and deterministic ranking for every `dev` request.

An untimed warm-up calibrated with high-resolution `time.perf_counter()` chooses a repeat factor so every timed block spans at least `0.30` seconds of real CPU time, avoiding coarse OS `process_time` tick quantization. Outputs record `time.process_time()`, `time.perf_counter()`, normalized CPU seconds per 10,000 `dev` requests, peak RSS (`psutil`), and deterministic workload counters (`candidate_rows_scanned`, `updates_applied`, `active_items`).

---

## 3. Empirical Results on MIND-small

> **Pending Execution Notice**: All tables and figures in Section 3 are intentionally unpopulated until the benchmark is executed against real MIND-small archives placed in `data/raw/`. No synthetic demo measurements are reported here.

### 3.1 Dataset Split & Anomaly Summary

*Source: `results/mind-small/manifest.json`*

| Split / Statistic | Value (`MIND-small`) |
| --- | --- |
| Train impressions parsed (`valid_rows`) | `[PENDING: REAL MIND-SMALL RUN]` |
| Dev impressions parsed (`valid_rows`) | `[PENDING: REAL MIND-SMALL RUN]` |
| Dev evaluated requests (`>= 1` click) | `[PENDING: REAL MIND-SMALL RUN]` |
| Dev zero-click requests excluded | `[PENDING: REAL MIND-SMALL RUN]` |
| Unique evaluated dev users | `[PENDING: REAL MIND-SMALL RUN]` |
| Train timestamp range (UTC-naive) | `[PENDING: REAL MIND-SMALL RUN]` |
| Dev timestamp range (UTC-naive) | `[PENDING: REAL MIND-SMALL RUN]` |
| Malformed / duplicate candidate anomalies | `[PENDING: REAL MIND-SMALL RUN]` |

### 3.2 Ranking Quality vs. Snapshot Staleness Across Six Cadences

*Source: `results/mind-small/quality.csv` and `results/mind-small/comparisons.csv`*  
*Figure anchor: `figures/mind-small/fig1_quality_vs_staleness.png`*

| Config ID | Cadence | Impl. | Delay `D` (s) | Mean Age (s) | P95 Age (s) | Cold-Start Rate | Mean nDCG@10 | Mean MRR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `24h_inc` | `24h` | incremental | 300 | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `6h_inc` | `6h` | incremental | 300 | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `60min_inc` | `60min` | incremental | 300 | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `10min_inc` | `10min` | incremental | 300 | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `1min_inc` | `1min` | incremental | 300 | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `event_driven_inc` | `event_driven` | incremental | 300 | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `60min_inc_d0` | `60min` | incremental | 0 | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `10min_inc_d0` | `10min` | incremental | 0 | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |

**Primary Comparison (`10min_inc` vs. `60min_inc`, `D = 300 s`)**:
- `ΔnDCG@10`: `[PENDING: REAL MIND-SMALL RUN]` (95% user-clustered bootstrap CI: `[PENDING]`)
- `ΔMRR`: `[PENDING: REAL MIND-SMALL RUN]` (95% user-clustered bootstrap CI: `[PENDING]`)

**Zero-Delay Sensitivity Check (`10min_inc_d0` vs. `60min_inc_d0`, `D = 0 s`)**:
- `ΔnDCG@10`: `[PENDING: REAL MIND-SMALL RUN]` (95% CI: `[PENDING]`)
- `ΔMRR`: `[PENDING: REAL MIND-SMALL RUN]` (95% CI: `[PENDING]`)

### 3.3 Computing Cost vs. Quality Trade-Off

*Source: `results/mind-small/summary.csv` and `results/mind-small/runs.csv`*  
*Figure anchor: `figures/mind-small/fig2_cost_vs_quality.png`*

| Config ID | Feature Maint. CPU (s / 10k req, median [min, max]) | Full Replay CPU (s / 10k req, median [min, max]) | Peak RSS (MB, median) | Updates Applied | Candidate Rows Scanned |
| --- | --- | --- | --- | --- | --- |
| `24h_inc` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `6h_inc` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `60min_inc` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `10min_inc` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `1min_inc` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `event_driven_inc` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |

### 3.4 Incremental vs. Full-Window Recomputation Equivalence and Cost

*Source: `results/mind-small/manifest.json`, `results/mind-small/summary.csv`, `results/mind-small/comparisons.csv`*  
*Figure anchor: `figures/mind-small/fig3_incremental_vs_full.png`*

| Cadence | Exact State & Ranking Match (`max \|ΔnDCG@10\|`) | Incremental CPU (s / 10k req) | Full Recompute CPU (s / 10k req) | CPU Ratio (`Full / Inc`) | Candidate Rows Ratio (`Full / Inc`) |
| --- | --- | --- | --- | --- | --- |
| `60min` | `[PENDING: expected 0.000000]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `10min` | `[PENDING: expected 0.000000]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |

---

## 4. Cost Interpretation and Systems Implications

Even before binding MIND-small empirical constants, the two architectures exhibit fundamentally different asymptotic scaling laws across refresh cadence `P`:

1. **Incremental sliding-window complexity**: Over a `dev` horizon of duration `T_dev` containing `E_dev` feedback candidate rows and `B = ceil(T_dev / P)` refresh boundaries, every candidate feedback event enters the window at most once and expires at most once. Consequently, total event touches are bounded by `O(E_init + 2 * E_dev)`, while per-boundary scheduling and aggregation dispatch contribute `O(B)` overhead. As refresh cadence tightens from `60min` to `10min`, total rows touched by `IncrementalState` remain nearly constant; only fixed per-boundary dispatch overhead increases with `B`.
2. **Full-window recomputation complexity**: At every refresh boundary `b_k`, `FullRecomputeState` re-aggregates every event currently inside `[b_k - W, b_k)`. If the mean number of active candidate rows inside a 24-hour window is `E_W`, total candidate rows scanned scale as `O(B * E_W) = O((T_dev / P) * E_W)`. Tightening refresh cadence by `6×` (from `60min` to `10min`) multiplies total window-scanning work by roughly `6×`—and tightening to `1min` multiplies it by roughly `60×`.
3. **End-to-end replay vs. feature maintenance separation**: Separating `feature_maintenance` from `full_replay` prevents candidate scoring costs (which are identical across cadences) from masking differences in state-maintenance efficiency. When a production serving stack decouples asynchronous feature-table updates from online request scoring, `feature_maintenance` directly reflects the streaming compute footprint while `full_replay` captures total single-node replay cost.

Once MIND-small results are populated in Section 3, this section will bind the observed empirical knee of the freshness-vs-cost curve—quantifying whether moving from `60min` to `10min` captures most of the achievable freshness gain before `1min` or `event_driven` incurs diminishing marginal returns, and quantifying the exact measured CPU and row-scan savings of incremental maintenance over full recomputation on real Microsoft News traffic.

---

## 5. Limitations and Threats to Validity

Any engineering conclusions drawn from this benchmark must be interpreted within five explicit boundaries:

1. **Offline impression replay vs. live online interaction**: Logged candidate sets are fixed by the historical production policy that generated MIND-small. Re-ranking logged impressions measures offline relevance recovery under stale vs. fresh CTR estimates, but does not capture exploration dynamics, exposure feedback loops, or position-bias shifts in live traffic.
2. **Single-feature ranking baseline**: Relying exclusively on 24-hour smoothed CTR makes freshness sensitivity transparent and reproducible, but modern industrial rankers combine short-term engagement features with long-term user profiles, semantic news embeddings, and contextual signals. Stronger semantic features may partially absorb staleness for cold items, whereas multi-task real-time features (e.g., category velocity or session-level clicks) may amplify freshness sensitivity.
3. **Deterministic ingestion delay**: Modeling ingestion lag as a constant `D = 300 s` (paired with `D = 0 s` sensitivity checks) captures uniform pipeline latency but omits bursty backpressure, late-arriving mobile events, and watermark stragglers seen in distributed stream processors.
4. **Single-node in-memory measurement**: Subprocess-isolated CPU and RSS metrics characterize pure algorithmic maintenance cost in memory. They do not measure distributed shuffle bandwidth, network serialization, RocksDB compaction, checkpoint I/O, or remote feature-store write amplification.
5. **Temporal horizon and domain scope**: MIND-small spans five training days and one validation day of English news impressions. News freshness dynamics are naturally stronger than in slower-moving catalogs, and single-day validation results should not be extrapolated across multi-week seasonal cycles without multi-day roll-forward validation.

---

## 6. Reproducibility and Verification

All benchmark runs are self-contained and reproducible from the `recommendation-freshness-benchmark/` directory on Windows PowerShell (or POSIX shells with equivalent `python3` paths).

### 6.1 Environment & Automated Verification

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe -m pytest -q
```

The `pytest` suite automatically verifies:
- Exact hand-calculated 5-row acceptance example (`60min` -> `nDCG@10 = 0.630930, MRR = 0.5`; `10min` -> `nDCG@10 = 1.0, MRR = 1.0`).
- Zero future-time leakage, same-second invisibility under `D = 0`, label-mutation invariance, and same-second permutation invariance.
- Exact half-open window expiration (`b - W` included, `b - W - 1` excluded), cross-midnight boundaries, empty intervals, trailing `train` arrivals, cold-start scoring, deterministic tie-breaking, zero-click exclusion, and multi-click MIND MRR (`(1 + 1/3) / 2`).
- Boundary-by-boundary state equivalence between `IncrementalState` and `FullRecomputeState` on randomized streams, `0 <= c <= n` invariants, and deterministic reproducibility across repeated runs.
- Missing-data guard (`FileNotFoundError` when `data/raw/` is empty), zip archive reading, split-overlap rejection, positive non-zero CPU timing, and output path/username sanitization.

### 6.2 Running on MIND-small and Rebuilding Figures

After accepting the Microsoft Research License Terms at <https://msnews.github.io/> and placing `MINDsmall_train.zip` and `MINDsmall_dev.zip` in `data/raw/`:

```powershell
.\.venv\Scripts\python.exe -m freshness run --data-dir data/raw --config configs/main.toml --out results/mind-small
.\.venv\Scripts\python.exe -m freshness report --input results/mind-small --out figures/mind-small
```

Every table in Section 3 maps one-to-one to `results/mind-small/{manifest.json,quality.csv,comparisons.csv,runs.csv,summary.csv}`, and every figure in `figures/mind-small/` can be regenerated solely from those tables via `freshness report`.

---

## 7. References

1. Wu, F., Qiao, Y., Chen, J.-H., Wu, C., Qi, T., Lian, J., Liu, D., Xie, X., Gao, J., Wu, W., & Zhou, M. (2020). *MIND: A Large-scale Dataset for News Recommendation*. Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL 2020), 3597–3606. <https://aclanthology.org/2020.acl-main.331/>
2. Microsoft News Dataset (MIND) Official Website and Data Schema Documentation. <https://msnews.github.io/>
3. Microsoft News Official Evaluation Implementation (`msnews/MIND/evaluate.py`). <https://github.com/msnews/MIND/blob/master/evaluate.py>
