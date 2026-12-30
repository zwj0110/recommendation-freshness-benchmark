"""Generate publication-quality English benchmark figures solely from summary CSV/JSON outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CADENCE_ORDER = ["event_driven", "1min", "10min", "60min", "6h", "24h"]
CADENCE_LABELS = {
    "event_driven": "Event-driven",
    "1min": "1 min",
    "10min": "10 min",
    "60min": "60 min",
    "6h": "6 h",
    "24h": "24 h",
}

COLOR_PRIMARY = "#1f4e79"
COLOR_10MIN = "#d95f02"
COLOR_60MIN = "#2b8cbe"
COLOR_FULL = "#b2182b"
COLOR_INC = "#1b7837"
COLOR_D0 = "#7570b3"
COLOR_MUTED = "#555555"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _load_results(input_dir: Path) -> dict[str, Any]:
    manifest_path = input_dir / "manifest.json"
    quality_path = input_dir / "quality.csv"
    comparisons_path = input_dir / "comparisons.csv"
    summary_path = input_dir / "summary.csv"
    for p in (manifest_path, quality_path, comparisons_path, summary_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required result file missing: {p.as_posix()}")

    return {
        "manifest": json.loads(manifest_path.read_text(encoding="utf-8")),
        "quality": _read_csv(quality_path),
        "comparisons": _read_csv(comparisons_path),
        "summary": _read_csv(summary_path),
    }


def _delay_labels(manifest: dict[str, Any]) -> tuple[str, str]:
    """Return (scope_delay_text, short_delay_tag) for constant delay or observed arrival_time."""
    sources = manifest.get("input_sources", {})
    if sources.get("arrival_time_mode") == "observed":
        stats = sources.get("observed_arrival_delay_stats") or {}
        mean_sec = stats.get("mean_sec")
        if isinstance(mean_sec, (int, float)):
            return (f"Delay: observed arrival_time (mean {mean_sec:.0f}s)", "observed arrival_time")
        return ("Delay: observed arrival_time", "observed arrival_time")
    delay = manifest.get("config", {}).get("feedback_delay_sec", 300)
    return (f"Delay D = {delay}s", f"D = {delay}s")


def _scope_line(manifest: dict[str, Any]) -> str:
    mode = manifest.get("dataset_mode", "UNKNOWN")
    dev_stats = manifest.get("split_stats", {}).get("dev", {})
    n_req = dev_stats.get("request_count", 0)
    n_users = dev_stats.get("unique_users", 0)
    cfg = manifest.get("config", {})
    win_h = int(cfg.get("window_sec", 86400)) // 3600
    rounds = cfg.get("rounds", 3)
    prefix = "[SYNTHETIC DEMO — NOT MIND-SMALL] " if mode == "SYNTHETIC" else ""
    delay_text, _ = _delay_labels(manifest)
    return (
        f"{prefix}Dataset: {mode} dev split ({n_req:,} requests, {n_users:,} users) | "
        f"Window W = {win_h}h | {delay_text} | {rounds} isolated rounds"
    )


def _find_comparison(comparisons: list[dict[str, str]], comp_id: str) -> dict[str, str] | None:
    for row in comparisons:
        if row["comparison_id"] == comp_id:
            return row
    return None


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.7)


def _plot_fig1_quality_vs_staleness(data: dict[str, Any], out_path: Path) -> None:
    manifest = data["manifest"]
    quality = data["quality"]
    comparisons = data["comparisons"]

    inc_rows = {
        r["cadence"]: r
        for r in quality
        if r["group"] == "main_incremental"
    }
    d0_rows = {
        r["cadence"]: r
        for r in quality
        if r["group"] == "zero_delay_check"
    }

    ordered = [inc_rows[c] for c in CADENCE_ORDER if c in inc_rows]
    ages = np.array([float(r["mean_snapshot_age_sec"]) for r in ordered])
    ndcgs = np.array([float(r["mean_ndcg10"]) for r in ordered])
    mrrs = np.array([float(r["mean_mrr"]) for r in ordered])
    cadences = [r["cadence"] for r in ordered]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.8), dpi=300)
    fig.subplots_adjust(top=0.80, bottom=0.20, left=0.07, right=0.97, wspace=0.25)

    label_offsets = {
        "event_driven": (6, 8, "left"),
        "1min": (0, -16, "center"),
        "10min": (-10, -18, "right"),
        "60min": (-12, -16, "right"),
        "6h": (-10, -12, "right"),
        "24h": (-10, -4, "right"),
    }

    _, short_delay = _delay_labels(manifest)
    for ax, vals, ylabel, title in (
        (ax1, ndcgs, "Mean nDCG@10 (higher is better)", "A. Ranking Quality (nDCG@10) vs. Snapshot Age"),
        (ax2, mrrs, "Mean MRR — MIND definition (higher is better)", "B. Ranking Quality (MRR) vs. Snapshot Age"),
    ):
        _style_axes(ax)
        ax.set_xscale("symlog", linthresh=30.0)
        ax.plot(ages, vals, color=COLOR_PRIMARY, linewidth=2.0, zorder=2, label=f"Incremental ({short_delay})")

        all_y = list(vals)
        for age, val, cad in zip(ages, vals, cadences):
            if cad == "10min":
                color, size, z = COLOR_10MIN, 110, 5
            elif cad == "60min":
                color, size, z = COLOR_60MIN, 110, 5
            else:
                color, size, z = COLOR_PRIMARY, 55, 4
            ax.scatter([age], [val], color=color, s=size, edgecolor="white", linewidth=1.1, zorder=z)
            dx, dy, ha = label_offsets.get(cad, (0, 10, "center"))
            ax.annotate(
                CADENCE_LABELS.get(cad, cad),
                xy=(age, val),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                fontsize=8.5,
                fontweight="bold" if cad in ("10min", "60min") else "normal",
                color=color if cad in ("10min", "60min") else "#222222",
            )

        # Overlay zero-delay sensitivity points (60min & 10min)
        if d0_rows:
            d0_x = [float(d0_rows[c]["mean_snapshot_age_sec"]) for c in ("10min", "60min") if c in d0_rows]
            d0_y = [
                float(d0_rows[c]["mean_ndcg10" if ax is ax1 else "mean_mrr"])
                for c in ("10min", "60min")
                if c in d0_rows
            ]
            all_y.extend(d0_y)
            ax.scatter(
                d0_x,
                d0_y,
                marker="D",
                s=65,
                color=COLOR_D0,
                edgecolor="white",
                linewidth=0.9,
                zorder=6,
                label="Zero-delay check (D = 0s, 10m & 60m)",
            )

        y_min, y_max = min(all_y), max(all_y)
        y_pad = max((y_max - y_min) * 0.16, 0.01)
        ax.set_ylim(y_min - y_pad * 1.4, y_max + y_pad)
        ax.set_xlabel("Mean snapshot age (t − b, seconds; symlog scale)", fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.2, loc="center left")

    # Callout box for primary 10min vs 60min comparison on Panel A & B
    primary = _find_comparison(comparisons, "10min_inc_vs_60min_inc")
    if primary:
        d_ndcg = float(primary["delta_ndcg10"])
        lo = float(primary["ndcg10_ci_low"])
        hi = float(primary["ndcg10_ci_high"])
        d_mrr = float(primary["delta_mrr"])
        m_lo = float(primary["mrr_ci_low"])
        m_hi = float(primary["mrr_ci_high"])
        ax1.text(
            0.03,
            0.05,
            (
                f"Primary comparison (10 min − 60 min, {short_delay}):\n"
                f"ΔnDCG@10 = {d_ndcg:+.5f}  (95% CI [{lo:+.5f}, {hi:+.5f}])"
            ),
            transform=ax1.transAxes,
            fontsize=8.2,
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "#fff7ec", "edgecolor": COLOR_10MIN, "alpha": 0.95},
        )
        ax2.text(
            0.03,
            0.05,
            (
                f"Primary comparison (10 min − 60 min, {short_delay}):\n"
                f"ΔMRR = {d_mrr:+.5f}  (95% CI [{m_lo:+.5f}, {m_hi:+.5f}])"
            ),
            transform=ax2.transAxes,
            fontsize=8.2,
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "#fff7ec", "edgecolor": COLOR_10MIN, "alpha": 0.95},
        )

    fig.suptitle(
        "Ranking Quality vs. Snapshot Age Across Six Refresh Cadences",
        fontsize=13,
        fontweight="bold",
        y=0.96,
    )
    fig.text(0.5, 0.895, _scope_line(manifest), ha="center", fontsize=9.0, color=COLOR_MUTED)
    fig.text(
        0.5,
        0.028,
        (
            f"Notes: Snapshot age (t − b) is logical replay time, excluding feedback delay ({short_delay}; effective age = t − b + delay).\n"
            "95% CIs are from 1,000 paired user-clustered bootstrap replicates (seed 42). Zero-click requests are excluded from nDCG@10 and MRR."
        ),
        ha="center",
        fontsize=7.9,
        color=COLOR_MUTED,
        linespacing=1.35,
    )

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_fig2_cost_vs_quality(data: dict[str, Any], out_path: Path) -> None:
    manifest = data["manifest"]
    quality = {r["config_id"]: r for r in data["quality"]}
    summary = data["summary"]
    comparisons = data["comparisons"]

    fm_rows = {
        r["cadence"]: r
        for r in summary
        if r["group"] == "main_incremental" and r["path"] == "feature_maintenance"
    }
    fr_rows = {
        r["cadence"]: r
        for r in summary
        if r["group"] == "main_incremental" and r["path"] == "full_replay"
    }

    cadences = [c for c in reversed(CADENCE_ORDER) if c in fm_rows]  # 24h -> event_driven
    cpu_med = np.array([float(fm_rows[c]["cpu_sec_per_10k_median"]) for c in cadences])
    cpu_min = np.array([float(fm_rows[c]["cpu_sec_per_10k_min"]) for c in cadences])
    cpu_max = np.array([float(fm_rows[c]["cpu_sec_per_10k_max"]) for c in cadences])
    ndcgs = np.array([float(quality[f"{c}_inc"]["mean_ndcg10"]) for c in cadences])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.8), dpi=300)
    fig.subplots_adjust(top=0.80, bottom=0.20, left=0.07, right=0.97, wspace=0.26)

    # Panel A: Feature Maintenance CPU vs nDCG@10 (log x-axis avoids crowding low-frequency cadences)
    _style_axes(ax1)
    ax1.set_xscale("log")
    ax1.plot(cpu_med, ndcgs, color="#888888", linestyle="-", linewidth=1.6, zorder=2)

    p2_offsets = {
        "24h": (0, 11, "center"),
        "6h": (10, -6, "left"),
        "60min": (10, -12, "left"),
        "10min": (-8, 10, "right"),
        "1min": (0, 11, "center"),
        "event_driven": (-8, -16, "right"),
    }

    for x, xmin, xmax, y, cad in zip(cpu_med, cpu_min, cpu_max, ndcgs, cadences):
        color = COLOR_10MIN if cad == "10min" else (COLOR_60MIN if cad == "60min" else COLOR_PRIMARY)
        size = 115 if cad in ("10min", "60min") else 60
        ax1.errorbar(
            x,
            y,
            xerr=[[max(0.0, x - xmin)], [max(0.0, xmax - x)]],
            fmt="none",
            ecolor=color,
            elinewidth=1.8,
            capsize=4,
            zorder=3,
        )
        ax1.scatter([x], [y], color=color, s=size, edgecolor="white", linewidth=1.1, zorder=5)
        dx, dy, ha = p2_offsets.get(cad, (8, 6, "left"))
        ax1.annotate(
            CADENCE_LABELS.get(cad, cad),
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=8.5,
            fontweight="bold" if cad in ("10min", "60min") else "normal",
            color=color if cad in ("10min", "60min") else "#222222",
        )

    pos_x = cpu_min[cpu_min > 0]
    if pos_x.size > 0:
        ax1.set_xlim(float(np.min(pos_x)) * 0.65, float(np.max(cpu_max)) * 1.45)
    y_lo, y_hi = float(np.min(ndcgs)), float(np.max(ndcgs))
    y_pad = max((y_hi - y_lo) * 0.16, 0.01)
    ax1.set_ylim(y_lo - y_pad * 1.3, y_hi + y_pad * 1.1)

    primary = _find_comparison(comparisons, "10min_inc_vs_60min_inc")
    if primary:
        d_ndcg = float(primary["delta_ndcg10"])
        d_cpu = float(primary["delta_fm_cpu_per_10k"])
        ratio_str = primary["fm_cpu_ratio"]
        ratio_txt = f"{float(ratio_str):.2f}×" if ratio_str else "N/A"
        ax1.text(
            0.97,
            0.05,
            (
                f"60 min → 10 min (Incremental):\n"
                f"ΔnDCG@10 = {d_ndcg:+.5f}\n"
                f"ΔFeature CPU = {d_cpu:+.4f} s / 10k req ({ratio_txt})"
            ),
            transform=ax1.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.2,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#fff7ec", "edgecolor": COLOR_10MIN, "alpha": 0.95},
        )

    ax1.set_xlabel("Feature maintenance CPU time (CPU s / 10,000 dev req; log scale)", fontsize=9.5)
    ax1.set_ylabel("Mean nDCG@10 (higher is better)", fontsize=9.5)
    ax1.set_title("A. Quality–Cost Trade-Off (Incremental Sweep)", fontsize=10.5, fontweight="bold", pad=10)

    # Panel B: Feature Maintenance vs Full Replay CPU across all 6 cadences
    _style_axes(ax2)
    x_pos = np.arange(len(cadences))
    width = 0.36

    fr_med = np.array([float(fr_rows[c]["cpu_sec_per_10k_median"]) for c in cadences])
    fr_min = np.array([float(fr_rows[c]["cpu_sec_per_10k_min"]) for c in cadences])
    fr_max = np.array([float(fr_rows[c]["cpu_sec_per_10k_max"]) for c in cadences])

    ax2.bar(
        x_pos - width / 2,
        cpu_med,
        width=width,
        color=[COLOR_10MIN if c == "10min" else (COLOR_60MIN if c == "60min" else COLOR_INC) for c in cadences],
        alpha=0.90,
        label="Feature maintenance only",
        zorder=3,
    )
    ax2.errorbar(
        x_pos - width / 2,
        cpu_med,
        yerr=[np.maximum(0.0, cpu_med - cpu_min), np.maximum(0.0, cpu_max - cpu_med)],
        fmt="none",
        ecolor="#222222",
        elinewidth=1.1,
        capsize=3,
        zorder=4,
    )

    ax2.bar(
        x_pos + width / 2,
        fr_med,
        width=width,
        color="#9ecae1",
        edgecolor="#3182bd",
        linewidth=0.8,
        label="Full replay (maintenance + scoring)",
        zorder=3,
    )
    ax2.errorbar(
        x_pos + width / 2,
        fr_med,
        yerr=[np.maximum(0.0, fr_med - fr_min), np.maximum(0.0, fr_max - fr_med)],
        fmt="none",
        ecolor="#222222",
        elinewidth=1.1,
        capsize=3,
        zorder=4,
    )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([CADENCE_LABELS.get(c, c) for c in cadences], fontsize=8.8)
    ax2.set_xlabel("Refresh cadence (incremental implementation)", fontsize=9.5)
    ax2.set_ylabel("Process CPU time (CPU s / 10,000 dev requests)", fontsize=9.5)
    ax2.set_title("B. Feature Maintenance vs. End-to-End Replay CPU", fontsize=10.5, fontweight="bold", pad=10)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.3, loc="upper left")

    fig.suptitle(
        "Computing Cost vs. Ranking Quality Across Six Refresh Cadences",
        fontsize=13,
        fontweight="bold",
        y=0.96,
    )
    fig.text(0.5, 0.895, _scope_line(manifest), ha="center", fontsize=9.0, color=COLOR_MUTED)
    fig.text(
        0.5,
        0.028,
        (
            "Notes: Points/bars show the median across isolated single-threaded subprocess rounds; "
            "error bars show the observed min–max range.\n"
            "Total CPU includes initial feature-table build once; Panel A uses a log x-axis to separate low-frequency cadences."
        ),
        ha="center",
        fontsize=7.9,
        color=COLOR_MUTED,
        linespacing=1.35,
    )

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_fig3_incremental_vs_full(data: dict[str, Any], out_path: Path) -> None:
    manifest = data["manifest"]
    summary = data["summary"]
    quality = {r["config_id"]: r for r in data["quality"]}

    fm_map = {
        (r["cadence"], r["implementation"]): r
        for r in summary
        if r["path"] == "feature_maintenance"
    }
    cadences = [c for c in ("60min", "10min") if (c, "incremental") in fm_map and (c, "full") in fm_map]

    inc_cpu = np.array([float(fm_map[(c, "incremental")]["cpu_sec_per_10k_median"]) for c in cadences])
    inc_min = np.array([float(fm_map[(c, "incremental")]["cpu_sec_per_10k_min"]) for c in cadences])
    inc_max = np.array([float(fm_map[(c, "incremental")]["cpu_sec_per_10k_max"]) for c in cadences])

    full_cpu = np.array([float(fm_map[(c, "full")]["cpu_sec_per_10k_median"]) for c in cadences])
    full_min = np.array([float(fm_map[(c, "full")]["cpu_sec_per_10k_min"]) for c in cadences])
    full_max = np.array([float(fm_map[(c, "full")]["cpu_sec_per_10k_max"]) for c in cadences])

    inc_rows = np.array([float(fm_map[(c, "incremental")]["total_rows_processed"]) for c in cadences])
    full_rows = np.array([float(fm_map[(c, "full")]["total_rows_processed"]) for c in cadences])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.8), dpi=300)
    fig.subplots_adjust(top=0.80, bottom=0.20, left=0.07, right=0.97, wspace=0.28)

    x_pos = np.arange(len(cadences))
    width = 0.34

    # Panel A: Feature maintenance CPU comparison
    _style_axes(ax1)
    ax1.bar(x_pos - width / 2, inc_cpu, width=width, color=COLOR_INC, label="Incremental maintenance", zorder=3)
    ax1.errorbar(
        x_pos - width / 2,
        inc_cpu,
        yerr=[np.maximum(0.0, inc_cpu - inc_min), np.maximum(0.0, inc_max - inc_cpu)],
        fmt="none",
        ecolor="#111111",
        elinewidth=1.3,
        capsize=4,
        zorder=4,
    )

    ax1.bar(x_pos + width / 2, full_cpu, width=width, color=COLOR_FULL, label="Full-window recomputation", zorder=3)
    ax1.errorbar(
        x_pos + width / 2,
        full_cpu,
        yerr=[np.maximum(0.0, full_cpu - full_min), np.maximum(0.0, full_max - full_cpu)],
        fmt="none",
        ecolor="#111111",
        elinewidth=1.3,
        capsize=4,
        zorder=4,
    )

    y_top = float(np.max(full_max)) * 1.32 if full_max.size > 0 else 1.0
    ax1.set_ylim(0.0, y_top)
    for i, c in enumerate(cadences):
        ratio = full_cpu[i] / inc_cpu[i] if inc_cpu[i] > 0 else float("nan")
        ax1.text(
            x_pos[i] - width / 2,
            inc_max[i] + y_top * 0.02,
            f"{inc_cpu[i]:.4f}s",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=COLOR_INC,
        )
        ax1.text(
            x_pos[i] + width / 2,
            full_max[i] + y_top * 0.02,
            f"{full_cpu[i]:.4f}s\n({ratio:.1f}× vs inc)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=COLOR_FULL,
        )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([CADENCE_LABELS.get(c, c) for c in cadences], fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Feature maintenance CPU (CPU s / 10,000 dev requests)", fontsize=9.5)
    ax1.set_title("A. Feature Maintenance CPU Cost", fontsize=10.5, fontweight="bold", pad=10)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5, loc="upper left")

    # Panel B: Candidate rows processed (explaining why full recompute scales linearly with refresh count)
    _style_axes(ax2)
    scale = 1e6 if float(np.max(full_rows)) >= 1e6 else 1e3
    unit_label = "millions" if scale == 1e6 else "thousands"

    ax2.bar(
        x_pos - width / 2,
        inc_rows / scale,
        width=width,
        color=COLOR_INC,
        label="Incremental (init + added + expired)",
        zorder=3,
    )
    ax2.bar(
        x_pos + width / 2,
        full_rows / scale,
        width=width,
        color=COLOR_FULL,
        label="Full recompute (init + rescanned)",
        zorder=3,
    )

    r_top = float(np.max(full_rows / scale)) * 1.25 if full_rows.size > 0 else 1.0
    ax2.set_ylim(0.0, r_top)
    for i, c in enumerate(cadences):
        work_ratio = full_rows[i] / inc_rows[i] if inc_rows[i] > 0 else float("nan")
        ax2.text(
            x_pos[i] - width / 2,
            inc_rows[i] / scale + r_top * 0.02,
            f"{inc_rows[i] / scale:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=COLOR_INC,
        )
        ax2.text(
            x_pos[i] + width / 2,
            full_rows[i] / scale + r_top * 0.02,
            f"{full_rows[i] / scale:.2f}\n({work_ratio:.1f}× rows)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=COLOR_FULL,
        )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([CADENCE_LABELS.get(c, c) for c in cadences], fontsize=9.5, fontweight="bold")
    ax2.set_ylabel(f"Candidate rows processed ({unit_label})", fontsize=9.5)
    ax2.set_title("B. Measured Row Workload Explaining CPU Gap", fontsize=10.5, fontweight="bold", pad=10)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5, loc="upper left")

    # Confirm exact quality parity string for footer
    max_diff = max(
        abs(float(quality[f"{c}_inc"]["mean_ndcg10"]) - float(quality[f"{c}_full"]["mean_ndcg10"]))
        for c in cadences
    )

    fig.suptitle(
        "Incremental Maintenance vs. Full-Window Recomputation at 60-Min and 10-Min Cadences",
        fontsize=12.8,
        fontweight="bold",
        y=0.96,
    )
    fig.text(0.5, 0.895, _scope_line(manifest), ha="center", fontsize=9.0, color=COLOR_MUTED)
    fig.text(
        0.5,
        0.028,
        (
            "Notes: Bars show median across isolated rounds; whiskers show min–max range.\n"
            f"Both implementations use identical integer counts and time-indexed window selection; "
            f"verified identical state and ranking output (max |ΔnDCG@10| = {max_diff:.6f})."
        ),
        ha="center",
        fontsize=7.9,
        color=COLOR_MUTED,
        linespacing=1.35,
    )

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def generate_figures(input_dir: Path, output_dir: Path) -> list[Path]:
    """Generate all benchmark figures from existing CSV/JSON result files."""
    data = _load_results(input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig1 = output_dir / "fig1_quality_vs_staleness.png"
    fig2 = output_dir / "fig2_cost_vs_quality.png"
    fig3 = output_dir / "fig3_incremental_vs_full.png"

    _plot_fig1_quality_vs_staleness(data, fig1)
    _plot_fig2_cost_vs_quality(data, fig2)
    _plot_fig3_incremental_vs_full(data, fig3)
    return [fig1, fig2, fig3]
