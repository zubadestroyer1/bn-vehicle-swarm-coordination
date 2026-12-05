"""Render the local delay experiments using checked-in simulation results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np

from nextgen.viz.diagnostics_2d import _apply_pub_style
from nextgen.viz.early_yield_trace import render_early_yield_trace


def render_overview(record: dict, output: Path) -> None:
    _apply_pub_style()
    original_color, current_color = "#D55E00", "#0072B2"
    ink, muted = "#1F2937", "#475569"
    groups = [
        ("historical_grid", "Historical grid seeds"),
        ("fresh_grid", "Held-out grid seeds"),
        ("diagnosed_grid", "Development seed 5024"),
        ("feeder", "Feeder traffic"),
        ("berlin", "Berlin traffic windows"),
    ]
    rows = [(name, len(record["episodes"][key]), record["panels"][key]) for key, name in groups]
    episodes = sum(count for _, count, _ in rows)
    combined = record["combined"]
    rows.append(("All simulations", episodes, combined))

    fig, axes = plt.subplots(1, 3, figsize=(13.25, 6.75), sharey=True)
    fig.subplots_adjust(left=0.202, right=0.983, bottom=0.145, top=0.73, wspace=0.15)
    fig.text(0.028, 0.95, f"Mean delay fell in {combined['improved_episodes']} of {episodes} matched simulations",
             fontsize=21, fontweight="bold", color=ink, va="top")
    fig.text(0.029, 0.865, "The same vehicles followed the same routes and release schedules under both planners.",
             fontsize=12.5, color=muted)
    markers = [
        Line2D([], [], marker="D", linestyle="none", color=original_color, markerfacecolor="white",
               markeredgewidth=1.8, markersize=6.6, label="Original MEU planner"),
        Line2D([], [], marker="o", linestyle="none", color=current_color, markersize=7, label="Current early-yield planner"),
    ]
    fig.legend(handles=markers, loc="upper left", bbox_to_anchor=(0.025, 0.835), ncol=2,
               borderaxespad=0, frameon=False, fontsize=11.3, handletextpad=0.2, columnspacing=2)
    panels = [
        ("mean_delay_s", "Mean delay (s)", 18, (0, 5, 10, 15)),
        ("p95_delay_s", "95th percentile delay (s)", 51, (0, 10, 20, 30, 40, 50)),
        ("colliding_pairs", "Distinct colliding pairs", 65, (0, 20, 40, 60)),
    ]
    positions = [5.3, 4.3, 3.3, 2.3, 1.3, 0]
    for ax, (metric, title, limit, ticks) in zip(axes, panels):
        ax.set_title(title, loc="left", fontsize=13, pad=9, color=ink)
        ax.set_xlim(-limit * 0.035, limit)
        ax.set_ylim(-0.52, 5.83)
        ax.set_xticks(ticks)
        ax.set_yticks([])
        ax.tick_params(axis="x", colors=muted, labelsize=10, length=0, pad=5)
        ax.spines[:].set_visible(False)
        ax.set_facecolor("white")
        ax.grid(axis="x", linewidth=0.65)
        ax.set_axisbelow(True)
        ax.axhspan(-0.51, 0.54, facecolor="#EEF4F8", zorder=0)
        for y, (_, _, row) in zip(positions, rows):
            old, new = row["stock"][metric], row["current"][metric]
            ax.plot([old, new], [y, y], color="#94A3B8", linewidth=2, zorder=2)
            ax.plot(old, y, marker="D", color=original_color, markerfacecolor="white",
                    markeredgewidth=1.7, markersize=6.8, zorder=3)
            ax.plot(new, y, marker="o", color=current_color, markersize=5.8, zorder=4)
            if old == new:
                ax.annotate(f"{old:g} both", (old, y), xytext=(9, 0), textcoords="offset points",
                            va="center", color=muted, fontsize=10)
                continue
            fmt = ".0f" if metric == "colliding_pairs" else ".2f"
            for value, offset, align, color in ((old, 5, "bottom", original_color), (new, -5, "top", current_color)):
                ax.annotate(format(value, fmt), (value, y), xytext=(0, offset), textcoords="offset points",
                            ha="center", va=align, color=color, fontsize=10.1)
    label_axis = axes[0]
    for y, (name, count, row) in zip(positions, rows):
        label_axis.text(-0.73, y+0.09, name, transform=label_axis.get_yaxis_transform(),
                        ha="left", va="center", fontsize=11.7, color=ink, fontweight="bold")
        unit = "run" if count == 1 else "runs"
        label_axis.text(-0.73, y-0.19, f"{count} {unit}  ·  {row['stock']['trips']:,} trips",
                        transform=label_axis.get_yaxis_transform(), va="center", fontsize=9.5, color=muted)
    fig.text(0.028, 0.038, f"Each trip has equal weight. Both planners finished {combined['stock']['finished']:,} "
             f"of {combined['stock']['trips']:,} trips. "
             "Delay for the two unfinished Berlin trips is measured through 420 s.",
             color=muted, fontsize=9.7)
    fig.savefig(output, dpi=300, facecolor="white")
    plt.close(fig)


def render_berlin(record: dict, output: Path) -> None:
    """Plot paired Berlin window results from the stock-vs-early-yield record."""
    berlin = record["panels"]["berlin"]
    episodes = record["episodes"]["berlin"]
    windows = sorted(episodes, key=lambda name: int(name[1:]))
    stock, current = berlin["stock"], berlin["current"]
    stock_style = {"facecolor": "white", "edgecolor": "#D55E00", "hatch": "///", "linewidth": 1.2}
    current_style = {"facecolor": "#0072B2", "edgecolor": "#0072B2", "linewidth": 1.2}
    ink = "#172331"
    x = np.arange(len(windows))
    bar_width = 0.34

    with plt.rc_context():
        _apply_pub_style()
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.5))
        fig.subplots_adjust(left=0.066, right=0.98, top=0.70, bottom=0.226, wspace=0.22)
        fig.text(0.066, 0.92, "Mean delay fell in all five Berlin windows",
                 fontsize=18, weight="bold", color=ink)
        fig.text(0.066, 0.84,
                 f"Pooled mean delay fell from {stock['mean_delay_s']:.2f} to "
                 f"{current['mean_delay_s']:.2f} s. Distinct colliding pairs rose from "
                 f"{stock['colliding_pairs']} to {current['colliding_pairs']}.",
                 fontsize=11, color="#374151")
        fig.legend([Patch(**stock_style), Patch(**current_style)], ["Stock MEU", "Early yield"],
                   loc="upper right", bbox_to_anchor=(0.985, 0.971), ncol=2, frameon=False,
                   fontsize=10, handlelength=1.5, columnspacing=1.4)

        for ax, metric, title, ylabel, fmt in (
            (axes[0], "mean_delay_s", "A. Mean trip delay", "Seconds per trip", "%.2f"),
            (axes[1], "colliding_pairs", "B. Distinct colliding pairs", "Vehicle pairs per window", "%d"),
        ):
            for arm, offset, style in (("stock", -bar_width / 2, stock_style),
                                       ("current", bar_width / 2, current_style)):
                values = [episodes[w][arm][metric] for w in windows]
                bars = ax.bar(x + offset, values, width=bar_width, zorder=3, **style)
                ax.bar_label(bars, fmt=fmt, padding=4, fontsize=9.4, color=ink)
            ax.set_ylim(0, max(episodes[w][arm][metric] for w in windows
                              for arm in ("stock", "current")) * 1.20)
            ax.set_title(title, loc="left", fontsize=12.5, pad=9, color=ink)
            ax.set_ylabel(ylabel, color=ink)
            ax.set_xticks(x, windows)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            ax.tick_params(axis="both", length=0, pad=5, colors=ink)
            ax.grid(axis="y")
            ax.spines[["top", "right"]].set_visible(False)

        merges = berlin["added_pair_classifications"]["in_junction_merging"]
        fig.text(0.066, 0.112,
                 f"{merges} of the {berlin['added_pairs']} newly colliding pairs were merging. "
                 f"The early-yield controller also avoided {berlin['removed_pairs']} stock collision pairs.",
                 fontsize=10.5, weight="bold", color=ink)
        fig.text(0.066, 0.053,
                 f"Both controllers finished {stock['finished']} of {stock['trips']} simulated trips. "
                 "Delay includes accrued time lost on the two trips still active at 420 s.",
                 fontsize=9.3, color="#4B5563")
        fig.savefig(output, dpi=300, facecolor="white")
        plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=root / "assets")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    experiments = root / "docs/experiments"
    record = json.loads((experiments / "stock-vs-early-yield.json").read_bytes())
    render_overview(record, args.output_dir / "fig5_matched_trip_delay.png")
    render_berlin(record, args.output_dir / "fig6_berlin_delay_collisions.png")
    render_early_yield_trace(experiments, args.output_dir / "fig7_5024_early_yield.png")


if __name__ == "__main__":
    main()
