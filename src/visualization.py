"""Publication figures and LaTeX tables for SDV federated-learning experiments.

Reads multi-seed round logs (``metrics_<exp>_<aXX>[_s<seed>].csv``) and
per-vehicle decision logs (``clients_<exp>_<aXX>[_s<seed>].csv``), computes
cross-seed means and 95% t-confidence intervals, and exports PDF figures plus
LaTeX tables into ``plots/``.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

METRICS_RE = re.compile(r"^metrics_(?P<exp>.+?)_(?P<alpha>a\d+)(?:_s(?P<seed>\d+))?\.csv$")
CLIENTS_RE = re.compile(r"^clients_(?P<exp>.+?)_(?P<alpha>a\d+)(?:_s(?P<seed>\d+))?\.csv$")

ALPHAS_ORDER = ["a01", "a03", "a05"]

MAIN_EXPS = [
    "fixed_1",
    "fixed_5",
    "fixed_10",
    "fedprox_5",
    "randpart_5_72",
    "threshold_5",
    "dynamic",
    "dynamic_fedprox",
]

ABLATION_EXPS = [
    "dynamic",
    "dynamic-rev",
    "dynamic_fedprox",
    "dynamic_fedprox-rev",
    "dynamic_nostop",
    "dynamic_nocontinue",
]

TABLE2_EXPS = [
    "fixed_1",
    "fixed_5",
    "fixed_10",
    "fedprox_5",
    "fixedcap_5",
    "slackfill",
    "threshold_5",
    "randpart_5_72",
    "dynamic",
    "dynamic_fedprox",
]

TABLE3_EXPS = ABLATION_EXPS

META_CONFIG: dict[str, dict] = {
    "dynamic": {
        "label": "Dynamic FedAvg (Ours)",
        "tex_label": r"\textbf{Dynamic FedAvg (Ours)}",
        "color": "#D62828",
        "linestyle": "-",
        "linewidth": 2.2,
        "zorder": 5,
    },
    "dynamic_fedprox": {
        "label": "Dynamic FedProx (Ours)",
        "tex_label": r"\textbf{Dynamic FedProx (Ours)}",
        "color": "#0077B6",
        "linestyle": "-",
        "linewidth": 2.2,
        "zorder": 5,
    },
    "dynamic-rev": {
        "label": "Dynamic FedAvg (-rev)",
        "tex_label": r"Dynamic FedAvg (\texttt{-rev})",
        "color": "#F77F00",
        "linestyle": "--",
        "linewidth": 1.9,
        "zorder": 4,
    },
    "dynamic_fedprox-rev": {
        "label": "Dynamic FedProx (-rev)",
        "tex_label": r"Dynamic FedProx (\texttt{-rev})",
        "color": "#00B4D8",
        "linestyle": "--",
        "linewidth": 1.9,
        "zorder": 4,
    },
    "dynamic_nostop": {
        "label": "Dynamic (No Stop)",
        "tex_label": r"Dynamic (No Stop)",
        "color": "#6A4C93",
        "linestyle": "-.",
        "linewidth": 1.8,
        "zorder": 3,
    },
    "dynamic_nocontinue": {
        "label": "Dynamic (No Continue)",
        "tex_label": r"Dynamic (No Continue)",
        "color": "#6C757D",
        "linestyle": ":",
        "linewidth": 1.9,
        "zorder": 3,
    },
    "fixed_1": {
        "label": "Fixed FedAvg (E=1)",
        "tex_label": r"Fixed FedAvg ($E=1$)",
        "color": "#1D3557",
        "linestyle": ":",
        "linewidth": 1.6,
        "zorder": 2,
    },
    "fixed_5": {
        "label": "Fixed FedAvg (E=5)",
        "tex_label": r"Fixed FedAvg ($E=5$)",
        "color": "#2A9D8F",
        "linestyle": "--",
        "linewidth": 1.6,
        "zorder": 2,
    },
    "fixed_10": {
        "label": "Fixed FedAvg (E=10)",
        "tex_label": r"Fixed FedAvg ($E=10$)",
        "color": "#E9C46A",
        "linestyle": "--",
        "linewidth": 1.7,
        "zorder": 2,
    },
    "fedprox_5": {
        "label": "Fixed FedProx (E=5)",
        "tex_label": r"Fixed FedProx ($E=5, \mu=0.01$)",
        "color": "#7209B7",
        "linestyle": "-.",
        "linewidth": 1.6,
        "zorder": 2,
    },
    "fixedcap_5": {
        "label": "FixedCap (E=5)",
        "tex_label": r"FixedCap ($E=5$)",
        "color": "#52B788",
        "linestyle": ":",
        "linewidth": 1.5,
        "zorder": 2,
    },
    "slackfill": {
        "label": "SlackFill",
        "tex_label": r"SlackFill",
        "color": "#B56576",
        "linestyle": ":",
        "linewidth": 1.5,
        "zorder": 2,
    },
    "threshold_5": {
        "label": "Threshold (E=5)",
        "tex_label": r"Threshold ($E=5$)",
        "color": "#E76F51",
        "linestyle": "-.",
        "linewidth": 1.7,
        "zorder": 3,
    },
    "randpart_5_72": {
        "label": "RandPart (E=5, 72%)",
        "tex_label": r"RandPart ($E=5, 72\%$)",
        "color": "#457B9D",
        "linestyle": "-.",
        "linewidth": 1.7,
        "zorder": 3,
    },
}

ALPHA_METADATA = {
    "a01": {"value": 0.1, "title": r"$\alpha_{\mathrm{Dir}} = 0.1$ (Extreme Non-IID)"},
    "a03": {"value": 0.3, "title": r"$\alpha_{\mathrm{Dir}} = 0.3$ (Moderate Non-IID)"},
    "a05": {"value": 0.5, "title": r"$\alpha_{\mathrm{Dir}} = 0.5$ (Mild Non-IID)"},
}


def setup_plot_style() -> None:
    """Apply common publication-oriented Matplotlib defaults."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "font.family": "serif",
            "axes.labelsize": 11,
            "axes.titlesize": 11.5,
            "legend.fontsize": 9,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "lines.linewidth": 1.8,
        }
    )


def _style_for(exp_name: str) -> dict:
    if exp_name in META_CONFIG:
        return dict(META_CONFIG[exp_name])
    return {
        "label": exp_name.replace("_", " "),
        "tex_label": exp_name.replace("_", r"\_"),
        "linestyle": "-",
        "linewidth": 1.5,
        "zorder": 2,
    }


def _plot_kwargs(style: dict) -> dict:
    return {k: v for k, v in style.items() if k not in {"label", "tex_label"}}


def ci_halfwidth(values: np.ndarray) -> float:
    """Return 95% t-confidence interval half-width, or NaN if n < 2."""
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n < 2:
        return float("nan")
    return float(stats.t.ppf(0.975, n - 1) * vals.std(ddof=1) / np.sqrt(n))


def summarize_array(values: list[float] | np.ndarray) -> tuple[float, float, int]:
    """Return (mean, ci95_halfwidth, n_valid)."""
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n == 0:
        return float("nan"), float("nan"), 0
    return float(np.mean(vals)), ci_halfwidth(vals), n


def repair_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Synthesize derived columns if missing and compute sim_time_h."""
    df = df.copy()
    if "total_c_comp" not in df.columns and "c_comp" in df.columns:
        df["total_c_comp"] = pd.to_numeric(df["c_comp"], errors="coerce").fillna(0.0).cumsum()
    if "mean_model_drift" not in df.columns and "c_drift" in df.columns:
        syncs = pd.to_numeric(df.get("syncs", 1), errors="coerce").fillna(1).replace(0, 1)
        df["mean_model_drift"] = pd.to_numeric(df["c_drift"], errors="coerce") / syncs
    if "total_transmitted_mb" not in df.columns and "transmitted_mb" in df.columns:
        df["total_transmitted_mb"] = (
            pd.to_numeric(df["transmitted_mb"], errors="coerce").fillna(0.0).cumsum()
        )
    if "total_uplink_mb" not in df.columns and "uplink_mb" in df.columns:
        df["total_uplink_mb"] = (
            pd.to_numeric(df["uplink_mb"], errors="coerce").fillna(0.0).cumsum()
        )
    if "sim_time_s" in df.columns:
        df["sim_time_h"] = pd.to_numeric(df["sim_time_s"], errors="coerce") / 3600.0
    if "wall_time_s" in df.columns:
        df["wall_time_h"] = pd.to_numeric(df["wall_time_s"], errors="coerce") / 3600.0
    return df


def discover_files(search_dirs: list[Path], pattern: re.Pattern) -> dict[tuple[str, str, int], Path]:
    """Find newest file per (alpha_tag, exp, seed) across search_dirs."""
    found: dict[tuple[str, str, int], Path] = {}
    for directory in search_dirs:
        if not directory.exists():
            continue
        for path in sorted(directory.glob("*.csv")):
            m = pattern.match(path.name)
            if not m:
                continue
            seed = int(m["seed"]) if m["seed"] is not None else 0
            key = (m["alpha"], m["exp"], seed)
            if key not in found or path.stat().st_mtime > found[key].stat().st_mtime:
                found[key] = path
    return found


def load_all_runs(
    search_dirs: list[Path],
) -> tuple[dict[str, dict[str, list[pd.DataFrame]]], dict[str, dict[str, list[pd.DataFrame]]]]:
    """Load metrics and client DataFrames grouped by [alpha_tag][exp] -> list of seed frames."""
    metric_files = discover_files(search_dirs, METRICS_RE)
    client_files = discover_files(search_dirs, CLIENTS_RE)

    metrics_by_alpha: dict[str, dict[str, list[pd.DataFrame]]] = {}
    for (alpha, exp, _seed), path in sorted(metric_files.items()):
        df = repair_dataframe_columns(pd.read_csv(path))
        metrics_by_alpha.setdefault(alpha, {}).setdefault(exp, []).append(df)

    clients_by_alpha: dict[str, dict[str, list[pd.DataFrame]]] = {}
    for (alpha, exp, _seed), path in sorted(client_files.items()):
        df = pd.read_csv(path)
        clients_by_alpha.setdefault(alpha, {}).setdefault(exp, []).append(df)

    return metrics_by_alpha, clients_by_alpha


def _y_col_for(df: pd.DataFrame, target: str) -> str:
    if target == "global_accuracy" and "centralized_accuracy" in df.columns:
        if pd.to_numeric(df["centralized_accuracy"], errors="coerce").notna().any():
            return "centralized_accuracy"
    return target


def aggregate_xy_curves(
    frames: list[pd.DataFrame],
    x_col: str,
    y_col_req: str,
    scale: float = 1.0,
    smooth_window: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int] | None:
    """Aggregate multiple seed DataFrames into (x_grid, y_mean, y_ci95, n_seeds)."""
    curves = []
    for frame in frames:
        y_col = _y_col_for(frame, y_col_req)
        if x_col not in frame.columns or y_col not in frame.columns:
            continue
        series = frame[[x_col, y_col]].copy()
        series[x_col] = pd.to_numeric(series[x_col], errors="coerce")
        series[y_col] = pd.to_numeric(series[y_col], errors="coerce") * scale
        series = series.dropna().sort_values(x_col)
        if series.empty:
            continue
        if smooth_window > 1:
            series[y_col] = series[y_col].rolling(smooth_window, min_periods=1).mean()
        curves.append((series[x_col].to_numpy(float), series[y_col].to_numpy(float)))

    if not curves:
        return None

    if x_col == "round":
        common_x = sorted(set.intersection(*(set(x.astype(int)) for x, _ in curves)))
        if not common_x:
            return None
        grid = np.array(common_x, dtype=float)
        ys = np.array([y[np.isin(x.astype(int), common_x)] for x, y in curves])
    else:
        x_min = max(x[0] for x, _ in curves)
        x_max = min(x[-1] for x, _ in curves)
        if x_max <= x_min:
            return None
        grid = np.linspace(x_min, x_max, 200)
        ys = np.array([np.interp(grid, x, y) for x, y in curves])

    mean = np.nanmean(ys, axis=0)
    ci = np.array([ci_halfwidth(col) for col in ys.T]) if len(curves) >= 3 else np.full_like(mean, np.nan)
    return grid, mean, ci, len(curves)


def _draw_curve_panel(
    ax: plt.Axes,
    exp_frames: dict[str, list[pd.DataFrame]],
    exps: list[str],
    x_col: str,
    y_col: str,
    scale: float,
    smooth_window: int,
    legend_handles: dict[str, object],
    ylim: tuple[float, float] | None = None,
) -> None:
    plotted = []
    for exp in exps:
        if exp not in exp_frames:
            continue
        agg = aggregate_xy_curves(exp_frames[exp], x_col, y_col, scale=scale, smooth_window=smooth_window)
        if agg is None:
            continue
        grid, mean, ci, _n = agg
        style = _style_for(exp)
        (line,) = ax.plot(grid, mean, label=style["label"], **_plot_kwargs(style))
        if np.isfinite(ci).any():
            lo = np.clip(mean - ci, 0.0, 100.0) if scale == 100.0 else mean - ci
            hi = np.clip(mean + ci, 0.0, 100.0) if scale == 100.0 else mean + ci
            ax.fill_between(grid, lo, hi, color=line.get_color(), alpha=0.18, lw=0)
        if style["label"] not in legend_handles:
            legend_handles[style["label"]] = line
        plotted.append(mean)

    if ylim is not None:
        ax.set_ylim(*ylim)
    elif scale == 100.0 and plotted:
        tail = np.concatenate([m[max(1, len(m) // 20) :] for m in plotted])
        tail = tail[np.isfinite(tail)]
        if len(tail):
            ax.set_ylim(max(0.0, float(np.percentile(tail, 2)) - 4.0), min(100.0, float(tail.max()) + 2.5))
    ax.grid(True, linestyle="--", alpha=0.45)


def plot_multi_panel_lines(
    metrics_by_alpha: dict[str, dict[str, list[pd.DataFrame]]],
    alphas: list[str],
    exps: list[str],
    x_col: str,
    y_col: str,
    xlabel: str,
    ylabel: str,
    out_path: Path,
    scale: float = 1.0,
    smooth_window: int = 1,
    sharey: bool = False,
    ncol: int = 4,
) -> Path:
    """Plot a 1xK Dirichlet comparison figure across alphas with optional CI shading."""
    n_cols = len(alphas)
    fig, axes = plt.subplots(1, n_cols, figsize=(5.2 * n_cols, 4.3), sharey=sharey)
    if n_cols == 1:
        axes = [axes]
    legend_handles: dict[str, object] = {}

    for idx, alpha in enumerate(alphas):
        ax = axes[idx]
        _draw_curve_panel(
            ax,
            metrics_by_alpha.get(alpha, {}),
            exps,
            x_col,
            y_col,
            scale,
            smooth_window,
            legend_handles,
        )
        ax.set_title(ALPHA_METADATA.get(alpha, {}).get("title", alpha), fontweight="bold")
        ax.set_xlabel(xlabel)
        if idx == 0 or not sharey:
            ax.set_ylabel(ylabel)

    fig.tight_layout(rect=[0, 0, 1, 0.87])
    if legend_handles:
        fig.legend(
            legend_handles.values(),
            legend_handles.keys(),
            loc="lower center",
            bbox_to_anchor=(0.5, 0.89),
            ncol=min(len(legend_handles), ncol),
            frameon=True,
            framealpha=0.95,
        )
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")
    return out_path


def plot_single_panel(
    exp_frames: dict[str, list[pd.DataFrame]],
    alpha_tag: str,
    exps: list[str],
    x_col: str,
    y_col: str,
    title: str,
    xlabel: str,
    ylabel: str,
    out_path: Path,
    scale: float = 1.0,
    smooth_window: int = 1,
) -> Path:
    """Plot a single-column figure for one alpha regime."""
    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    legend_handles: dict[str, object] = {}
    _draw_curve_panel(
        ax, exp_frames, exps, x_col, y_col, scale, smooth_window, legend_handles
    )
    alpha_title = ALPHA_METADATA.get(alpha_tag, {}).get("title", alpha_tag)
    ax.set_title(f"{title} ({alpha_title})", fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if legend_handles:
        ax.legend(loc="best", framealpha=0.92, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")
    return out_path


def client_state_counts(
    exp_frames_metrics: dict[str, list[pd.DataFrame]],
    exp_frames_clients: dict[str, list[pd.DataFrame]],
    exps: list[str],
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Compute cross-seed mean vehicle-round counts in 5 state buckets."""
    categories = ["sync_link", "sync_gain", "continues", "waits", "dropped"]
    means: dict[str, list[float]] = {c: [] for c in categories}
    present: list[str] = []

    for exp in exps:
        c_list = exp_frames_clients.get(exp, [])
        m_list = exp_frames_metrics.get(exp, [])
        if not c_list and not m_list:
            continue
        present.append(exp)
        per_seed = {c: [] for c in categories}
        if c_list:
            for cdf in c_list:
                status = cdf["status"].astype(str)
                reason = cdf["sync_reason"].fillna("").astype(str)
                accepted = pd.to_numeric(cdf["accepted"], errors="coerce").fillna(0)
                is_sync = status == "SYNC"
                is_dropped = is_sync & (accepted == 0)
                is_acc_sync = is_sync & (accepted == 1)
                is_link = is_acc_sync & reason.isin(["link", "always", ""])
                is_gain = is_acc_sync & ~is_link
                per_seed["sync_link"].append(float(is_link.sum()))
                per_seed["sync_gain"].append(float(is_gain.sum()))
                per_seed["continues"].append(float((status == "CONTINUE").sum()))
                per_seed["waits"].append(float((status == "WAIT").sum()))
                per_seed["dropped"].append(float(is_dropped.sum()))
        else:
            for mdf in m_list:
                syncs = float(pd.to_numeric(mdf.get("syncs", 0), errors="coerce").fillna(0).sum())
                per_seed["sync_link"].append(syncs)
                per_seed["sync_gain"].append(0.0)
                per_seed["continues"].append(float(pd.to_numeric(mdf.get("continues", 0), errors="coerce").fillna(0).sum()))
                per_seed["waits"].append(float(pd.to_numeric(mdf.get("waits", 0), errors="coerce").fillna(0).sum()))
                per_seed["dropped"].append(float(pd.to_numeric(mdf.get("dropped", 0), errors="coerce").fillna(0).sum()))

        for c in categories:
            means[c].append(float(np.mean(per_seed[c])))

    return present, {c: np.array(means[c], dtype=float) for c in categories}


def plot_client_states(
    metrics_by_alpha: dict[str, dict[str, list[pd.DataFrame]]],
    clients_by_alpha: dict[str, dict[str, list[pd.DataFrame]]],
    alphas: list[str],
    exps: list[str],
    out_dir: Path,
    single_alpha: str = "a03",
) -> None:
    """Generate single-alpha and 1x3 multi-panel client state distribution charts."""
    palette = [
        ("sync_link", "SYNC (Link / Always)", "#2A9D8F"),
        ("sync_gain", "SYNC (Gain / Safety Valve)", "#1982C4"),
        ("continues", "CONTINUE (Local Persist)", "#E9C46A"),
        ("waits", "WAIT (Yield / Skip)", "#F4A261"),
        ("dropped", "DROPPED (Capacity)", "#D62828"),
    ]

    def _draw_bars(ax: plt.Axes, alpha: str) -> list:
        present, counts = client_state_counts(
            metrics_by_alpha.get(alpha, {}), clients_by_alpha.get(alpha, {}), exps
        )
        labels = [_style_for(e)["label"] for e in present]
        x = np.arange(len(labels))
        bottom = np.zeros(len(labels))
        handles = []
        for key, title, color in palette:
            vals = counts[key]
            bar = ax.bar(x, vals, width=0.58, bottom=bottom, label=title, color=color)
            handles.append(bar)
            bottom = bottom + vals
        max_h = float(bottom.max()) if len(bottom) else 2000.0
        ax.set_ylim(0, max_h * 1.07)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.45, axis="y")
        return handles

    # Single-panel figure
    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    handles = _draw_bars(ax, single_alpha)
    ax.set_ylabel("Vehicle-Round Occurrences")
    alpha_title = ALPHA_METADATA.get(single_alpha, {}).get("title", single_alpha)
    ax.set_title(f"Client Operational State Distribution ({alpha_title})", fontweight="bold", pad=34)
    ax.legend(
        handles,
        [lbl for _, lbl, _ in palette],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=True,
        fontsize=8.5,
    )
    fig.tight_layout()
    for fname in ("fig5_client_state_distribution.pdf", f"fig5_client_state_distribution_{single_alpha}.pdf"):
        dest = out_dir / fname
        fig.savefig(dest, dpi=300, bbox_inches="tight")
        print(f"Saved: {dest}")
    plt.close(fig)

    # Multi-panel 1x3 figure
    n_cols = len(alphas)
    fig_m, axes_m = plt.subplots(1, n_cols, figsize=(5.5 * n_cols, 4.6), sharey=True)
    if n_cols == 1:
        axes_m = [axes_m]
    m_handles = []
    for idx, alpha in enumerate(alphas):
        ax = axes_m[idx]
        h = _draw_bars(ax, alpha)
        if not m_handles:
            m_handles = h
        ax.set_title(ALPHA_METADATA.get(alpha, {}).get("title", alpha), fontweight="bold")
        if idx == 0:
            ax.set_ylabel("Vehicle-Round Occurrences")
    fig_m.tight_layout(rect=[0, 0, 1, 0.87])
    fig_m.legend(
        m_handles,
        [lbl for _, lbl, _ in palette],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.89),
        ncol=3,
        frameon=True,
        fontsize=9,
    )
    dest_m = out_dir / "fig5_client_state_distribution_comparison.pdf"
    fig_m.savefig(dest_m, dpi=300, bbox_inches="tight")
    plt.close(fig_m)
    print(f"Saved: {dest_m}")


def plot_ablation_summary(
    metrics_by_alpha: dict[str, dict[str, list[pd.DataFrame]]],
    alphas: list[str],
    out_dir: Path,
) -> Path:
    """2x3 figure comparing ablations & stopping rules: accuracy-vs-uplink + compute/drops."""
    n_cols = len(alphas)
    fig, axes = plt.subplots(2, n_cols, figsize=(5.2 * n_cols, 7.2))
    if n_cols == 1:
        axes = axes[:, np.newaxis]
    legend_handles: dict[str, object] = {}

    for idx, alpha in enumerate(alphas):
        ax_top = axes[0, idx]
        exp_frames = metrics_by_alpha.get(alpha, {})
        _draw_curve_panel(
            ax_top,
            exp_frames,
            ABLATION_EXPS,
            "total_uplink_mb",
            "global_accuracy",
            100.0,
            5,
            legend_handles,
        )
        ax_top.set_title(ALPHA_METADATA.get(alpha, {}).get("title", alpha), fontweight="bold")
        ax_top.set_xlabel("Cumulative Uplink (MiB)")
        if idx == 0:
            ax_top.set_ylabel("Test Accuracy, 5-round mean (%)")

        ax_bot = axes[1, idx]
        present = [e for e in ABLATION_EXPS if e in exp_frames]
        x = np.arange(len(present))
        comp_means = [np.mean([df["total_c_comp"].iloc[-1] for df in exp_frames[e]]) for e in present]
        drop_means = [np.mean([df["dropped"].sum() for df in exp_frames[e]]) for e in present]
        colors = [_style_for(e).get("color", "#457B9D") for e in present]
        bars = ax_bot.bar(x - 0.18, comp_means, width=0.35, color=colors, alpha=0.88, label=r"$\sum C_{\mathrm{comp}}$")
        ax_bot.bar(x + 0.18, drop_means, width=0.35, color=colors, alpha=0.40, edgecolor="black", linewidth=0.7, hatch="//", label="Drops")
        for b, val in zip(bars, comp_means):
            ax_bot.text(b.get_x() + b.get_width() / 2, val + 5, f"{val:.0f}", ha="center", va="bottom", fontsize=7.5)
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels([_style_for(e)["label"].replace("Dynamic ", "") for e in present], rotation=26, ha="right", fontsize=8)
        ax_bot.set_ylim(0, max(comp_means + drop_means + [100]) * 1.16)
        ax_bot.grid(True, linestyle="--", alpha=0.45, axis="y")
        if idx == 0:
            ax_bot.set_ylabel(r"Contention ($\sum C_{\mathrm{comp}}$) / Drops")
            ax_bot.legend(loc="upper right", fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    if legend_handles:
        fig.legend(
            legend_handles.values(),
            legend_handles.keys(),
            loc="lower center",
            bbox_to_anchor=(0.5, 0.93),
            ncol=3,
            frameon=True,
        )
    dest = out_dir / "fig7_ablation_comparison.pdf"
    fig.savefig(dest, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {dest}")
    return dest


def plot_epoch_distribution(
    clients_by_alpha: dict[str, dict[str, list[pd.DataFrame]]],
    alphas: list[str],
    out_dir: Path,
) -> Path:
    """Stacked epoch-depth distribution from clients_*.csv with mean active epochs."""
    exps = [
        "fixed_1",
        "fixed_5",
        "fixed_10",
        "fixedcap_5",
        "slackfill",
        "threshold_5",
        "randpart_5_72",
        "dynamic_nostop",
        "dynamic_nocontinue",
        "dynamic",
        "dynamic_fedprox",
        "dynamic-rev",
    ]
    buckets = [
        ("0 (WAIT)", lambda e: e == 0, "#D3D3D3"),
        ("1–2", lambda e: (e >= 1) & (e <= 2), "#2A9D8F"),
        ("3–4", lambda e: (e >= 3) & (e <= 4), "#E9C46A"),
        ("5", lambda e: e == 5, "#F4A261"),
        ("6–7", lambda e: (e >= 6) & (e <= 7), "#E76F51"),
        ("10", lambda e: e >= 8, "#264653"),
    ]

    n_cols = len(alphas)
    fig, axes = plt.subplots(1, n_cols, figsize=(5.6 * n_cols, 4.7), sharey=True)
    if n_cols == 1:
        axes = [axes]
    handles = []

    for idx, alpha in enumerate(alphas):
        ax = axes[idx]
        c_frames = clients_by_alpha.get(alpha, {})
        present = [e for e in exps if e in c_frames]
        x = np.arange(len(present))
        bottom = np.zeros(len(present))
        active_means = []

        for e in present:
            all_ep = pd.concat([df["epochs"] for df in c_frames[e]], ignore_index=True)
            pos = all_ep[all_ep > 0]
            active_means.append(float(pos.mean()) if len(pos) else 0.0)

        for b_idx, (b_label, pred, color) in enumerate(buckets):
            pcts = []
            for e in present:
                per_seed_pct = []
                for df in c_frames[e]:
                    ep = pd.to_numeric(df["epochs"], errors="coerce").fillna(0)
                    per_seed_pct.append(100.0 * float(pred(ep).mean()))
                pcts.append(float(np.mean(per_seed_pct)))
            arr = np.array(pcts)
            bar = ax.bar(x, arr, width=0.62, bottom=bottom, label=f"{b_label} ep.", color=color)
            if idx == 0:
                handles.append(bar)
            bottom = bottom + arr

        for xi, m_ep in enumerate(active_means):
            ax.text(xi, 101.5, f"{m_ep:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

        ax.set_ylim(0, 110)
        ax.set_xticks(x)
        ax.set_xticklabels([_style_for(e)["label"] for e in present], rotation=35, ha="right", fontsize=8)
        ax.set_title(ALPHA_METADATA.get(alpha, {}).get("title", alpha), fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4, axis="y")
        if idx == 0:
            ax.set_ylabel("Share of Vehicle-Rounds (%)")

    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.legend(
        handles,
        [f"{lbl} epochs" for lbl, _, _ in buckets],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.89),
        ncol=6,
        frameon=True,
        fontsize=8.5,
    )
    dest = out_dir / "fig8_epoch_distribution.pdf"
    fig.savefig(dest, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {dest}")
    return dest


def plot_upload_latency_and_sim_time(
    metrics_by_alpha: dict[str, dict[str, list[pd.DataFrame]]],
    clients_by_alpha: dict[str, dict[str, list[pd.DataFrame]]],
    alphas: list[str],
    out_dir: Path,
) -> Path:
    """Two-panel plot: (left) mean per-upload airtime & straggler sum; (right) total sim time."""
    exps = [
        "fixed_1",
        "fixed_5",
        "fixed_10",
        "fedprox_5",
        "randpart_5_72",
        "threshold_5",
        "dynamic_nostop",
        "dynamic_nocontinue",
        "dynamic",
        "dynamic_fedprox",
    ]
    present = [e for e in exps if any(e in metrics_by_alpha.get(a, {}) for a in alphas)]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    x = np.arange(len(present))

    # Left: mean per-upload airtime t_up_s across all available alphas/seeds
    tup_means, tup_cis = [], []
    strag_means = []
    for e in present:
        tup_vals = []
        strag_vals = []
        for a in alphas:
            for cdf in clients_by_alpha.get(a, {}).get(e, []):
                up = cdf.loc[pd.to_numeric(cdf["t_up_s"], errors="coerce") > 0, "t_up_s"]
                if not up.empty:
                    tup_vals.append(float(up.mean()))
            for mdf in metrics_by_alpha.get(a, {}).get(e, []):
                if "uplink_straggler_s" in mdf.columns:
                    strag_vals.append(float(mdf["uplink_straggler_s"].sum()) / 60.0)
        m, ci, _ = summarize_array(tup_vals)
        tup_means.append(m)
        tup_cis.append(0.0 if not np.isfinite(ci) else ci)
        strag_means.append(float(np.mean(strag_vals)) if strag_vals else 0.0)

    colors = [_style_for(e).get("color", "#457B9D") for e in present]
    bars = ax1.bar(x, tup_means, yerr=tup_cis, capsize=3, width=0.58, color=colors, alpha=0.88)
    for b, val, ci_val in zip(bars, tup_means, tup_cis):
        ax1.text(b.get_x() + b.get_width() / 2, val + ci_val + 0.15, f"{val:.2f}s", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([_style_for(e)["label"] for e in present], rotation=32, ha="right", fontsize=8.5)
    ax1.set_ylabel("Mean Upload Airtime per Tx (s)")
    ax1.set_title("Per-Upload Airtime (Link Selection Effect)", fontweight="bold")
    ax1.set_ylim(0, max(m + c for m, c in zip(tup_means, tup_cis)) * 1.18)
    ax1.grid(True, linestyle="--", alpha=0.45, axis="y")

    # Right: Simulated V2X time (hours) per alpha
    width = 0.25
    alpha_colors = {"a01": "#1D3557", "a03": "#2A9D8F", "a05": "#E76F51"}
    for idx, a in enumerate(alphas):
        vals = []
        for e in present:
            m_list = metrics_by_alpha.get(a, {}).get(e, [])
            vals.append(float(np.mean([df["sim_time_s"].iloc[-1] / 3600.0 for df in m_list])) if m_list else 0.0)
        offset = (idx - (len(alphas) - 1) / 2.0) * width
        ax2.bar(
            x + offset,
            vals,
            width=width,
            label=rf"$\alpha_{{\mathrm{{Dir}}}}={ALPHA_METADATA.get(a, {}).get('value', a)}$",
            color=alpha_colors.get(a, "#457B9D"),
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels([_style_for(e)["label"] for e in present], rotation=32, ha="right", fontsize=8.5)
    ax2.set_ylabel("Total Simulated V2X Time (hours)")
    ax2.set_title("End-to-End Simulated V2X Clock", fontweight="bold")
    ax2.legend(loc="upper right", frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.45, axis="y")

    fig.tight_layout()
    dest = out_dir / "fig9_upload_latency_sim_time.pdf"
    fig.savefig(dest, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {dest}")
    return dest


def _sustain_uplink(df: pd.DataFrame, target: float, window: int = 5) -> float:
    y_col = _y_col_for(df, "global_accuracy")
    acc = 100.0 * pd.to_numeric(df[y_col], errors="coerce")
    smooth = acc.rolling(window).mean()
    hit = np.flatnonzero(smooth.to_numpy() >= target)
    return float(df["total_uplink_mb"].iloc[hit[0]]) if len(hit) else float("nan")


def _fmt_val(mean: float, ci: float, pattern: str) -> str:
    if not np.isfinite(mean):
        return "--"
    txt = pattern.format(mean).replace(",", r"\,")
    if np.isfinite(ci):
        txt += r"$\pm$" + pattern.format(ci).replace(",", r"\,")
    return txt


def export_tables(
    metrics_by_alpha: dict[str, dict[str, list[pd.DataFrame]]],
    clients_by_alpha: dict[str, dict[str, list[pd.DataFrame]]],
    alphas: list[str],
    out_dir: Path,
    last_k: int = 10,
) -> None:
    """Export Table II (main benchmark) and Table III (ablations & client telemetry)."""
    # Table II
    t2_lines = [
        r"\begin{table*}[t]",
        r"\caption{Benchmark Results Across Non-IID Dirichlet Partitions (200 Communication Rounds)}",
        r"\label{tab:evaluation_results}",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{@{}llcccccccc@{}}",
        r"\toprule",
        r"$\alpha_{\text{Dir}}$ & \textbf{Policy / Scheme} & \textbf{Acc. last-10 (\%)} & \textbf{Uplink (MiB)} & \textbf{Drops} & $\sum C_{\text{comp}}$ & \textbf{Drift/upd.} & \textbf{Sim. (h)} & \textbf{Uplink 70\% / 75\%} \\",
        r"\midrule",
    ]
    for a_idx, alpha in enumerate(alphas):
        a_val = ALPHA_METADATA.get(alpha, {}).get("value", alpha)
        exp_m = metrics_by_alpha.get(alpha, {})
        for exp in TABLE2_EXPS:
            frames = exp_m.get(exp, [])
            label = _style_for(exp)["tex_label"]
            if not frames:
                t2_lines.append(
                    f"{a_val} & {label} & -- & -- & -- & -- & -- & -- & -- \\\\"
                )
                continue
            acc = summarize_array([100.0 * df[_y_col_for(df, "global_accuracy")].tail(last_k).mean() for df in frames])
            up = summarize_array([df["total_uplink_mb"].iloc[-1] for df in frames])
            drops = summarize_array([df["dropped"].sum() for df in frames])
            comp = summarize_array([df["total_c_comp"].iloc[-1] for df in frames])
            drift_upd = summarize_array([
                df["total_c_drift"].iloc[-1] / max(1.0, float(df["continues"].sum() + df["syncs"].sum() + df["dropped"].sum()))
                for df in frames
            ])
            sim_h = summarize_array([df["sim_time_s"].iloc[-1] / 3600.0 for df in frames if "sim_time_s" in df.columns])
            u70 = summarize_array([_sustain_uplink(df, 70.0) for df in frames])
            u75 = summarize_array([_sustain_uplink(df, 75.0) for df in frames])
            u_target = f"{_fmt_val(u70[0], u70[1], '{:,.0f}')} / {_fmt_val(u75[0], u75[1], '{:,.0f}')}"
            row = " & ".join(
                [
                    str(a_val),
                    label,
                    _fmt_val(acc[0], acc[1], "{:.2f}"),
                    _fmt_val(up[0], up[1], "{:,.0f}"),
                    _fmt_val(drops[0], drops[1], "{:.0f}"),
                    _fmt_val(comp[0], comp[1], "{:.1f}"),
                    _fmt_val(drift_upd[0], drift_upd[1], "{:.2f}"),
                    _fmt_val(sim_h[0], sim_h[1], "{:.2f}"),
                    u_target,
                ]
            )
            t2_lines.append(row + r" \\")
        t2_lines.append(r"\bottomrule" if a_idx == len(alphas) - 1 else r"\midrule")
    t2_lines.append(r"\end{tabular}")
    t2_lines.append(r"\end{table*}")
    t2_path = out_dir / "table2_results.tex"
    t2_path.write_text("\n".join(t2_lines) + "\n")
    print(f"Exported: {t2_path}")

    # Table III (Ablations + Client Telemetry)
    t3_lines = [
        r"\begin{table*}[t]",
        r"\caption{Ablation Study and Stopping-Rule Comparison with Per-Vehicle Execution Telemetry (200 Rounds)}",
        r"\label{tab:ablations}",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{@{}llcccccccc@{}}",
        r"\toprule",
        r"$\alpha_{\text{Dir}}$ & \textbf{Variant} & \textbf{Acc. last-10 (\%)} & \textbf{Uplink (MiB)} & \textbf{Drops} & $\sum C_{\text{comp}}$ & \textbf{Sim. (h)} & \textbf{Active Ep.} & \textbf{CONT / WAIT} & \textbf{SYNC (Gain)} \\",
        r"\midrule",
    ]
    for a_idx, alpha in enumerate(alphas):
        a_val = ALPHA_METADATA.get(alpha, {}).get("value", alpha)
        exp_m = metrics_by_alpha.get(alpha, {})
        exp_c = clients_by_alpha.get(alpha, {})
        for exp in TABLE3_EXPS:
            frames = exp_m.get(exp, [])
            cframes = exp_c.get(exp, [])
            label = _style_for(exp)["tex_label"]
            if not frames:
                t3_lines.append(f"{a_val} & {label} & -- & -- & -- & -- & -- & -- & -- & -- \\\\")
                continue
            acc = summarize_array([100.0 * df[_y_col_for(df, "global_accuracy")].tail(last_k).mean() for df in frames])
            up = summarize_array([df["total_uplink_mb"].iloc[-1] for df in frames])
            drops = summarize_array([df["dropped"].sum() for df in frames])
            comp = summarize_array([df["total_c_comp"].iloc[-1] for df in frames])
            sim_h = summarize_array([df["sim_time_s"].iloc[-1] / 3600.0 for df in frames if "sim_time_s" in df.columns])
            if cframes:
                ep_act = summarize_array([df.loc[df["epochs"] > 0, "epochs"].mean() for df in cframes])
                cont_m = summarize_array([(df["status"] == "CONTINUE").sum() for df in cframes])
                wait_m = summarize_array([(df["status"] == "WAIT").sum() for df in cframes])
                sgain_m = summarize_array([
                    ((df["status"] == "SYNC") & (df["accepted"] == 1) & (df["sync_reason"] == "gain_exhausted")).sum()
                    for df in cframes
                ])
                ep_str = _fmt_val(ep_act[0], ep_act[1], "{:.2f}")
                cw_str = f"{_fmt_val(cont_m[0], cont_m[1], '{:.0f}')} / {_fmt_val(wait_m[0], wait_m[1], '{:.0f}')}"
                sg_str = _fmt_val(sgain_m[0], sgain_m[1], "{:.0f}")
            else:
                ep_str = cw_str = sg_str = "--"
            row = " & ".join(
                [
                    str(a_val),
                    label,
                    _fmt_val(acc[0], acc[1], "{:.2f}"),
                    _fmt_val(up[0], up[1], "{:,.0f}"),
                    _fmt_val(drops[0], drops[1], "{:.0f}"),
                    _fmt_val(comp[0], comp[1], "{:.1f}"),
                    _fmt_val(sim_h[0], sim_h[1], "{:.2f}"),
                    ep_str,
                    cw_str,
                    sg_str,
                ]
            )
            t3_lines.append(row + r" \\")
        t3_lines.append(r"\bottomrule" if a_idx == len(alphas) - 1 else r"\midrule")
    t3_lines.append(r"\end{tabular}")
    t3_lines.append(r"\end{table*}")
    t3_path = out_dir / "table3_ablations.tex"
    t3_path.write_text("\n".join(t3_lines) + "\n")
    print(f"Exported: {t3_path}")


def main(
    dirs: list[Path] | None = None,
    out_dir: Path = Path("plots"),
    single_alpha: str = "a03",
    window: int = 5,
    export_table: bool = True,
) -> None:
    setup_plot_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    search_dirs = dirs or [Path("runs"), Path(".")]
    metrics_by_alpha, clients_by_alpha = load_all_runs(search_dirs)
    if not metrics_by_alpha:
        print(f"No metrics_*.csv files found in {[str(d) for d in search_dirs]}.")
        return

    alphas = [a for a in ALPHAS_ORDER if a in metrics_by_alpha]
    alphas += sorted(a for a in metrics_by_alpha if a not in alphas)
    rep_alpha = single_alpha if single_alpha in metrics_by_alpha else alphas[0]

    # Single-alpha reference figures (also keep legacy fig1..fig5 filenames fresh)
    single_specs = [
        ("total_transmitted_mb", "global_accuracy", "fig1_accuracy_vs_transmitted_data.pdf",
         "Global Accuracy vs. Transmitted Data", "Cumulative Transmitted Payload (MiB)",
         "Test Accuracy, 5-round mean (%)", 100.0, window),
        ("total_uplink_mb", "global_accuracy", "fig1b_accuracy_vs_uplink_data.pdf",
         "Global Accuracy vs. Uplink Data", "Cumulative Uplink Payload (MiB)",
         "Test Accuracy, 5-round mean (%)", 100.0, window),
        ("sim_time_h", "global_accuracy", "fig2_accuracy_vs_wall_time.pdf",
         "Global Accuracy vs. Simulated V2X Time", "Simulated V2X Time (hours)",
         "Test Accuracy, 5-round mean (%)", 100.0, window),
        ("round", "total_c_comp", "fig3_cumulative_compute_interference.pdf",
         "Cumulative Compute Interference", "Communication Round",
         r"Cumulative Compute Interference ($\sum C_{\mathrm{comp}}$)", 1.0, 1),
        ("round", "mean_model_drift", "fig4_model_drift.pdf",
         "Mean Local-to-Global Model Drift", "Communication Round",
         r"Mean Drift ($L_2$, 5-round mean)", 1.0, window),
        ("round", "total_utility", "fig6_cumulative_utility.pdf",
         "Cumulative System Utility", "Communication Round",
         "Cumulative System Utility", 1.0, 1),
    ]
    for a in alphas:
        for x_col, y_col, fname, title, xl, yl, sc, sw in single_specs:
            p = Path(fname)
            plot_single_panel(
                metrics_by_alpha[a], a, MAIN_EXPS, x_col, y_col, title, xl, yl,
                out_dir / f"{p.stem}_{a}{p.suffix}", scale=sc, smooth_window=sw,
            )
            if a == rep_alpha:
                plot_single_panel(
                    metrics_by_alpha[a], a, MAIN_EXPS, x_col, y_col, title, xl, yl,
                    out_dir / fname, scale=sc, smooth_window=sw,
                )

    # Multi-panel 1x3 comparison figures
    plot_multi_panel_lines(
        metrics_by_alpha, alphas, MAIN_EXPS, "total_transmitted_mb", "global_accuracy",
        "Cumulative Payload (MiB)", "Test Accuracy, 5-round mean (%)",
        out_dir / "fig1_dirichlet_comparison.pdf", scale=100.0, smooth_window=window, sharey=False,
    )
    plot_multi_panel_lines(
        metrics_by_alpha, alphas, MAIN_EXPS, "total_uplink_mb", "global_accuracy",
        "Cumulative Uplink Payload (MiB)", "Test Accuracy, 5-round mean (%)",
        out_dir / "fig1b_uplink_dirichlet_comparison.pdf", scale=100.0, smooth_window=window, sharey=False,
    )
    plot_multi_panel_lines(
        metrics_by_alpha, alphas, MAIN_EXPS, "sim_time_h", "global_accuracy",
        "Simulated V2X Time (hours)", "Test Accuracy, 5-round mean (%)",
        out_dir / "fig2_dirichlet_sim_time_comparison.pdf", scale=100.0, smooth_window=window, sharey=False,
    )
    plot_multi_panel_lines(
        metrics_by_alpha, alphas, MAIN_EXPS, "round", "total_c_comp",
        "Communication Round", r"Cumulative Compute Interference ($\sum C_{\mathrm{comp}}$)",
        out_dir / "fig3_compute_dirichlet_comparison.pdf", scale=1.0, smooth_window=1, sharey=True,
    )
    plot_multi_panel_lines(
        metrics_by_alpha, alphas, MAIN_EXPS, "round", "mean_model_drift",
        "Communication Round", r"Mean Parameter Drift ($L_2$, 5-round mean)",
        out_dir / "fig4_dirichlet_drift_comparison.pdf", scale=1.0, smooth_window=window, sharey=True,
    )
    plot_multi_panel_lines(
        metrics_by_alpha, alphas, MAIN_EXPS, "round", "total_utility",
        "Communication Round", "Cumulative System Utility",
        out_dir / "fig6_utility_dirichlet_comparison.pdf", scale=1.0, smooth_window=1, sharey=False,
    )

    plot_client_states(metrics_by_alpha, clients_by_alpha, alphas, MAIN_EXPS, out_dir, single_alpha=rep_alpha)
    plot_ablation_summary(metrics_by_alpha, alphas, out_dir)
    if any(clients_by_alpha.get(a) for a in alphas):
        plot_epoch_distribution(clients_by_alpha, alphas, out_dir)
        plot_upload_latency_and_sim_time(metrics_by_alpha, clients_by_alpha, alphas, out_dir)

    if export_table:
        export_tables(metrics_by_alpha, clients_by_alpha, alphas, out_dir)
    print(f"\nEvaluation figures and tables saved in {out_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate paper figures and LaTeX tables.")
    parser.add_argument("--dirs", nargs="+", type=Path, default=None,
                        help="Directories containing metrics_*.csv / clients_*.csv (default: runs/ .)")
    parser.add_argument("--out", type=Path, default=Path("plots"), help="Output directory")
    parser.add_argument("--single-alpha", "--job-id", dest="single_alpha", default="a03",
                        help="Alpha regime for single-panel figures (default: a03)")
    parser.add_argument("--window", type=int, default=5, help="Smoothing window for curves")
    parser.add_argument("--no-table", action="store_true", help="Skip LaTeX table export")
    args = parser.parse_args()
    main(
        dirs=args.dirs,
        out_dir=args.out,
        single_alpha=args.single_alpha,
        window=args.window,
        export_table=not args.no_table,
    )
