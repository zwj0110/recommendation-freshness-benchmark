"""Configuration loading and experiment specification builder."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import tomllib
from typing import Any

CADENCE_TO_SECONDS: dict[str, int | None] = {
    "24h": 86400,
    "6h": 21600,
    "60min": 3600,
    "10min": 600,
    "1min": 60,
    "event_driven": None,
}


@dataclass(frozen=True)
class BenchmarkConfig:
    feedback_delay_sec: int = 300
    zero_delay_sec: int = 0
    window_sec: int = 86400
    prior_mean: float = 0.05
    prior_weight: float = 20.0
    allow_train_dev_overlap: bool = False
    incremental_cadences: tuple[str, ...] = ("24h", "6h", "60min", "10min", "1min", "event_driven")
    full_recompute_cadences: tuple[str, ...] = ("60min", "10min")
    zero_delay_cadences: tuple[str, ...] = ("60min", "10min")
    primary_baseline: str = "60min"
    primary_candidate: str = "10min"
    seed: int = 42
    bootstrap_replicates: int = 1000
    ndcg_k: int = 10
    rounds: int = 3
    warmup_runs: int = 1
    min_measure_cpu_sec: float = 0.15
    max_repeat_count: int = 500
    num_threads: int = 1

    @property
    def prior_alpha(self) -> float:
        return self.prior_mean * self.prior_weight

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExperimentSpec:
    config_id: str
    cadence: str
    period_sec: int | None
    implementation: str  # "incremental" | "full"
    delay_sec: int
    measure_cost: bool
    group: str  # "main_incremental" | "full_recompute" | "zero_delay_check"


def load_config(path: Path | None) -> BenchmarkConfig:
    if path is None:
        return BenchmarkConfig()
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    proto = raw.get("protocol", {})
    sched = raw.get("schedule", {})
    ev = raw.get("evaluation", {})
    bench = raw.get("benchmark", {})

    cfg = BenchmarkConfig(
        feedback_delay_sec=int(proto.get("feedback_delay_sec", 300)),
        zero_delay_sec=int(proto.get("zero_delay_sec", 0)),
        window_sec=int(proto.get("window_sec", 86400)),
        prior_mean=float(proto.get("prior_mean", 0.05)),
        prior_weight=float(proto.get("prior_weight", 20.0)),
        allow_train_dev_overlap=bool(proto.get("allow_train_dev_overlap", False)),
        incremental_cadences=tuple(
            sched.get("incremental_cadences", ("24h", "6h", "60min", "10min", "1min", "event_driven"))
        ),
        full_recompute_cadences=tuple(sched.get("full_recompute_cadences", ("60min", "10min"))),
        zero_delay_cadences=tuple(sched.get("zero_delay_cadences", ("60min", "10min"))),
        primary_baseline=str(sched.get("primary_baseline", "60min")),
        primary_candidate=str(sched.get("primary_candidate", "10min")),
        seed=int(ev.get("seed", 42)),
        bootstrap_replicates=int(ev.get("bootstrap_replicates", 1000)),
        ndcg_k=int(ev.get("ndcg_k", 10)),
        rounds=int(bench.get("rounds", 3)),
        warmup_runs=int(bench.get("warmup_runs", 1)),
        min_measure_cpu_sec=float(bench.get("min_measure_cpu_sec", 0.15)),
        max_repeat_count=int(bench.get("max_repeat_count", 500)),
        num_threads=int(bench.get("num_threads", 1)),
    )
    validate_config(cfg)
    return cfg


def validate_config(cfg: BenchmarkConfig) -> None:
    if cfg.feedback_delay_sec < 0 or cfg.zero_delay_sec < 0:
        raise ValueError("Delay values must be non-negative.")
    if cfg.window_sec <= 0:
        raise ValueError("window_sec must be positive.")
    if cfg.prior_weight <= 0 or not (0.0 <= cfg.prior_mean <= 1.0):
        raise ValueError("Invalid prior_mean / prior_weight.")
    if cfg.rounds < 1:
        raise ValueError("benchmark.rounds must be >= 1.")
    for name in (
        *cfg.incremental_cadences,
        *cfg.full_recompute_cadences,
        *cfg.zero_delay_cadences,
        cfg.primary_baseline,
        cfg.primary_candidate,
    ):
        if name not in CADENCE_TO_SECONDS:
            raise ValueError(f"Unknown cadence '{name}'. Supported: {sorted(CADENCE_TO_SECONDS)}")


def build_experiment_specs(cfg: BenchmarkConfig) -> list[ExperimentSpec]:
    specs: list[ExperimentSpec] = []
    for cadence in cfg.incremental_cadences:
        specs.append(
            ExperimentSpec(
                config_id=f"{cadence}_inc",
                cadence=cadence,
                period_sec=CADENCE_TO_SECONDS[cadence],
                implementation="incremental",
                delay_sec=cfg.feedback_delay_sec,
                measure_cost=True,
                group="main_incremental",
            )
        )
    for cadence in cfg.full_recompute_cadences:
        specs.append(
            ExperimentSpec(
                config_id=f"{cadence}_full",
                cadence=cadence,
                period_sec=CADENCE_TO_SECONDS[cadence],
                implementation="full",
                delay_sec=cfg.feedback_delay_sec,
                measure_cost=True,
                group="full_recompute",
            )
        )
    for cadence in cfg.zero_delay_cadences:
        specs.append(
            ExperimentSpec(
                config_id=f"{cadence}_inc_d0",
                cadence=cadence,
                period_sec=CADENCE_TO_SECONDS[cadence],
                implementation="incremental",
                delay_sec=cfg.zero_delay_sec,
                measure_cost=False,
                group="zero_delay_check",
            )
        )
    return specs
