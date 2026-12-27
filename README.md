# Recommendation Freshness vs. Computing Cost Benchmark

An open, reproducible offline chronological-replay benchmark for measuring the trade-off between **online feature freshness** and **feature-maintenance computing cost** in news recommendation.

This benchmark replays timestamped impression logs (`behaviors.tsv`) under a strict no-leakage visibility window, compares six refresh cadences (`24h`, `6h`, `60min`, `10min`, `1min`, `event_driven`) with `60min` vs. `10min` as the primary comparison, and contrasts **exact incremental window maintenance** against **time-indexed full-window recomputation** under identical integer counts.

> **Important protocol notice**: This project uses a custom chronological replay protocol with a single-feature rolling CTR ranker to isolate feature freshness from model complexity. Its nDCG@10 and MRR numbers are **not directly comparable** to the official MIND leaderboard.

---

## 1. Environment Setup (Windows PowerShell)

Python 3.12 is recommended. All commands below are executed from the `recommendation-freshness-benchmark/` directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
```

Or install directly from `pyproject.toml`:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Run the full automated correctness, anti-leakage, equivalence, and CLI test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

---

## 2. Offline Synthetic Demo (No Dataset Required)

Verify the complete pipeline end-to-end—including all 10 quality configurations, 48 isolated subprocess timing rounds (`8 configs × 2 paths × 3 rounds`), and 3 publication-quality figures—using the deterministic synthetic stream:

```powershell
.\.venv\Scripts\python.exe -m freshness demo --config configs/main.toml --out results/demo
.\.venv\Scripts\python.exe -m freshness report --input results/demo --out figures/demo
```

Synthetic outputs are explicitly labeled `SYNTHETIC` in `manifest.json` and figure subtitles. They validate code correctness and chart generation only and must not be cited as empirical MIND-small results.

---

## 3. Running on Real MIND-small Data

### 3.1 Dataset Acquisition & License

Raw MIND-small files are intentionally excluded from this repository. To run the real benchmark:

1. Visit the official Microsoft News Dataset page (<https://msnews.github.io/>), which links to the gated Hugging Face dataset host (<https://huggingface.co/datasets/yjw1029/MIND>).
2. Sign in with a Hugging Face account and accept the **Microsoft Research License Terms** directly on the dataset card.
3. Download `MINDsmall_train.zip` and `MINDsmall_dev.zip` from the `data/` directory.
4. Place the archives (or extracted `train/behaviors.tsv` and `dev/behaviors.tsv`) into `data/raw/`:
   - `data/raw/MINDsmall_train.zip` and `data/raw/MINDsmall_dev.zip`, **or**
   - `data/raw/train/behaviors.tsv` and `data/raw/dev/behaviors.tsv`.

If either file is missing, `freshness run` exits immediately with an explicit `FileNotFoundError` and never silently falls back to synthetic data.

### 3.2 Execute Benchmark and Generate Figures

```powershell
.\.venv\Scripts\python.exe -m freshness run --data-dir data/raw --config configs/main.toml --out results/mind-small
.\.venv\Scripts\python.exe -m freshness report --input results/mind-small --out figures/mind-small
```

`freshness report` reads only the summary CSV/JSON files inside `--input` and never re-reads raw behavior logs.

### 3.3 Headline Results on Real MIND-small (`results/mind-small/`)

Evaluated on all `73,152` `dev` impressions (`50,000` users, `2,740,998` candidate rows, `0` anomalies, `0` train/dev overlap) at `W = 24 h`, `D = 300 s`:

- **Primary freshness comparison (`10min` vs. `60min`, incremental)**: `ΔnDCG@10 = +0.004009` (95% user-clustered bootstrap CI `[+0.003300, +0.004710]`), `ΔMRR = +0.004020` (95% CI `[+0.003319, +0.004760]`), at only **`1.14×`** feature-maintenance CPU (`0.003560` vs. `0.003122 s / 10k req`). Moving from `24h` to `10min` captures **`97.8%`** of the full `24h -> event_driven` nDCG@10 gain (`0.340622 -> 0.399810` vs. `0.401171`), whereas `event_driven` costs **`24.0×`** more feature-maintenance CPU than `10min` (`0.085439 s / 10k req`).
- **Incremental vs. full-window recomputation (verified bit-identical, `max |ΔnDCG@10| = 0.0`)**: Full recomputation requires **`9.92×`** more feature-maintenance CPU at `60min` (`9.80×` rows scanned) and **`51.60×`** more feature-maintenance CPU at `10min` (`59.38×` rows scanned; `2.40×` end-to-end replay CPU).

See [`docs/article.md`](docs/article.md) for the complete empirical tables, figures (`figures/mind-small/`), cost analysis, and methodological limitations.

---

## 4. Experimental Protocol Summary

All protocol parameters are configured in `configs/main.toml`:

| Parameter | Default | Description |
| --- | --- | --- |
| Rolling window `W` | `86,400 s` (24 h) | Half-open visibility window `[b - W, b)` |
| Feedback delay `D` | `300 s` (5 min) | Arrival time `a = s + D`; zero-delay check runs `D = 0 s` on `60min` and `10min` |
| Cadences | `24h`, `6h`, `60min`, `10min`, `1min`, `event_driven` | Boundary `b = floor(t / P) * P` (UTC-naive epoch seconds) for periodic cadences; `b = t` for `event_driven` |
| Primary comparison | `10min` vs. `60min` | Incremental implementation at `D = 300 s` |
| Implementations | `incremental`, `full` | Both maintain exact integer `(impressions, clicks)` counts; `full` uses time-indexed binary search + `np.bincount` on `60min` and `10min` |
| Scoring formula | `(c + 1.0) / (n + 20.0)` | Bayesian smoothed CTR (`p0 = 0.05`, `m = 20`) |
| Tie-breaking | `(-score, -impressions, news_id)` | Label-free, input-order-invariant deterministic ordering |
| Metrics | `nDCG@10`, `MRR` | Binary relevance, `log2(rank + 1)` discount, MIND official multi-positive MRR (`mean(1/r_i)` over clicked items); zero-click impressions excluded |
| Uncertainty | Paired user-clustered bootstrap | `1,000` replicates, `seed = 42`, resampling users with replacement on identical evaluated requests |
| Cost isolation | Separate single-threaded subprocesses | `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`, alternating round order, `time.process_time()`, `time.perf_counter()`, `psutil` peak RSS |

### Strict Anti-Leakage & Equivalence Invariants

- Any candidate feedback event with arrival time `a = s + D` is visible at snapshot boundary `b` **if and only if** `b - W <= a < b`.
- Because the upper bound is strictly open (`< b`), same-second events (`a == t`) are invisible even under `event_driven` with `D = 0 s`.
- Candidate click labels from the current impression are never read during scoring or tie-breaking.
- Train and dev timestamp ranges are verified to be strictly non-overlapping (`max(train.ts) < min(dev.ts)`).
- Incremental and full-window implementations are verified to produce identical ranking hashes and zero nDCG@10 difference (`abs_ndcg10_diff == 0.0`) on both `60min` and `10min`.

---

## 5. Repository Structure and Output Artifacts

```text
recommendation-freshness-benchmark/
├── README.md
├── pyproject.toml
├── requirements.lock
├── .gitignore
├── configs/
│   └── main.toml
├── docs/
│   └── article.md          # Complete English technical article with real MIND-small results
├── src/freshness/
│   ├── cli.py              # CLI entrypoints: demo, run, report
│   ├── config.py           # TOML configuration loader
│   ├── data.py             # Zip/TSV parser, timestamp validation, anomaly accounting
│   ├── protocol.py         # Snapshot boundary math & visibility checks
│   ├── state.py            # IncrementalState & time-indexed FullRecomputeState
│   ├── scorer.py           # Smoothed CTR & label-free tie-breaking
│   ├── metrics.py          # nDCG@10, MIND MRR, paired user-clustered bootstrap
│   ├── replay.py           # Quality evaluation & equivalence verification
│   ├── benchmark.py        # Subprocess-isolated CPU / wall / RSS / workload harness
│   ├── report.py           # Reproducible matplotlib figure generator
│   ├── synthetic.py        # Deterministic synthetic data generator for offline demo
│   └── envinfo.py          # Sanitized hardware/software environment metadata
├── tests/                  # Acceptance, anti-leakage, equivalence, parsing, and CLI tests
├── data/raw/               # Local MIND-small input (excluded from version control)
├── results/                # Machine-readable CSV/JSON outputs
└── figures/                # Reproducible PNG figures generated solely from results/
```

Each `demo` or `run` execution writes five artifacts to `--out`:

- `manifest.json`: dataset mode (`SYNTHETIC` or `MIND-SMALL`), input SHA-256 hashes, split counts, timestamp ranges, anomaly totals, parameters, hardware/software versions, equivalence verification results, and portable CLI command.
- `quality.csv`: 10 rows (6 incremental + 2 full + 2 zero-delay) with nDCG@10, MRR, mean/P95 snapshot age, and cold-start candidate fraction.
- `comparisons.csv`: paired user-clustered bootstrap deltas and 95% confidence intervals plus CPU cost differences and ratios.
- `runs.csv`: per-round raw isolated performance rows (`8 configs × 2 paths × R rounds`, `48` rows at `R = 3`).
- `summary.csv`: aggregated median and min–max CPU seconds, wall seconds, normalized CPU seconds per 10,000 dev requests, peak RSS (MiB), and workload counters (`refresh_count`, `init_rows_processed`, `added_rows_processed`, `expired_rows_processed`, `rescanned_rows_processed`, `total_rows_processed`, `scored_candidate_rows`).

`freshness report` reads those files to produce three 300-DPI English figures:

- `fig1_quality_vs_staleness.png`: nDCG@10 and MRR vs. mean snapshot age across all 6 cadences, highlighting `60min` vs. `10min` and zero-delay sensitivity points.
- `fig2_cost_vs_quality.png`: incremental feature-maintenance CPU vs. nDCG@10 Pareto curve (log x-axis) alongside feature-maintenance vs. full-replay CPU comparison.
- `fig3_incremental_vs_full.png`: incremental vs. time-indexed full-window recomputation CPU time and candidate rows processed at `60min` and `10min`.

---

## 6. Assumptions and Limitations

1. **Offline impression replay**: Candidate lists come from historical logged impressions rather than live online exploration; results reflect re-ranking accuracy under fixed candidate pools and do not measure feedback-loop or position-bias shifts.
2. **Single-feature baseline**: Using one rolling 24 h Bayesian CTR feature intentionally isolates refresh staleness from model architecture variance. Multi-feature neural or GBDT rankers may exhibit smaller or larger relative freshness sensitivity.
3. **Constant arrival delay**: A uniform feedback delay `D = 300 s` (with a `D = 0 s` sensitivity check) approximates ingestion pipeline lag but does not model heavy-tailed late events or session-end batching.
4. **Single-process in-memory timing**: Isolated CPU measurements capture algorithmic state-maintenance cost without distributed serialization, Kafka/network I/O, or remote feature-store latency.
5. **Dataset scope**: MIND-small spans six days (five training days + one validation day). Multi-week seasonality and cross-domain generalization require additional datasets.

---

## 7. References

- Fangzhao Wu, Ying Qiao, Jiun-Hung Chen, Chuhan Wu, Tao Qi, Jianxun Lian, Danyang Liu, Xing Xie, Jianfeng Gao, Winnie Wu, and Ming Zhou. *MIND: A Large-scale Dataset for News Recommendation*. Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL 2020), pp. 3597–3606. <https://aclanthology.org/2020.acl-main.331/>
- Microsoft News Dataset (MIND) Official Portal & Schema Specification: <https://msnews.github.io/>
- Official MIND Evaluation Reference (`evaluate.py`): <https://github.com/msnews/MIND/blob/master/evaluate.py>
