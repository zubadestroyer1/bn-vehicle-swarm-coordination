"""Render the matched car 66/73 replay on short-block seed 5024."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np

from nextgen.viz.diagnostics_2d import _apply_pub_style, _COL_DBN, _COL_HUMAN


def render_early_yield_trace(experiments_dir: Path, output: Path) -> None:
    trace = json.loads((experiments_dir / "early-yield-trace.json").read_bytes())
    result = json.loads((experiments_dir / "early-yield.json").read_bytes())
    diagnostic = result["diagnostics_5024"]
    if trace["cohort_sha256"] != diagnostic["previous_vs_selected"]["cohort_sha256"]:
        raise ValueError("The time series and summary refer to different cohorts.")

    with plt.rc_context():
        _apply_pub_style()
        fig, (margin, clearance) = plt.subplots(1, 2, figsize=(10.6, 5.25))
        fig.subplots_adjust(left=0.083, right=0.973, bottom=0.23, top=0.71, wspace=0.27)
        fig.suptitle("Car 66 keeps enough room to stop for car 73", x=0.025, y=0.965,
                     ha="left", fontsize=17, weight="bold", color="#17202A")
        fig.text(0.025, 0.853, f"Short-block grid, seed {trace['seed']}  ·  Junction {trace['junction']}"
                 "  ·  Identical traffic and model weights", color="#475569", fontsize=10)

        for ax, title, field in (
            (margin, "A   Car 66’s stopping margin", "stopping_margin_m"),
            (clearance, "B   Clearance between cars 66 and 73", "signed_clearance_m"),
        ):
            time, previous, early = np.asarray(trace[field]).T
            ax.set_title(title, loc="left", pad=9)
            ax.grid(axis="y")
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.axhline(0, color="#475569", linewidth=0.85)
            ax.plot(time, previous, ls="--", color=_COL_HUMAN, marker="o", ms=4.4,
                    markerfacecolor="white", lw=1.9, label="Previous crossing rule", zorder=3)
            ax.plot(time, early, color=_COL_DBN, marker="o", ms=2.7, lw=1.9,
                    label="Early-yield rule", zorder=4)
            ax.set_xlabel("Simulation time (s)")
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))

        handles, labels = margin.get_legend_handles_labels()
        fig.legend(handles, labels, loc="center right", bbox_to_anchor=(0.977, 0.857),
                   ncol=2, frameon=False, handlelength=2.5, columnspacing=1.6)
        margin.set_ylabel("Distance to entry minus stopping distance (m)")
        margin.set(xlim=(95.77, 96.53), ylim=(-3.3, 3.35), xticks=[95.8, 96.0, 96.2, 96.4])
        first = diagnostic["first_command_change"]["time_s"]
        following_tick = round(first + result["protocol"]["control_step_s"], 1)
        old_margins = {time: previous for time, previous, _ in trace["stopping_margin_m"]}
        margin.axvspan(first, following_tick, color="#94A3B8", alpha=0.16, zorder=0)
        margin.annotate(f"66 first eases off\nat {first:.1f} s", xy=(first, old_margins[first]),
                        xytext=(96.17, 1.95), fontsize=9, color="#334155",
                        arrowprops=dict(arrowstyle="-", color="#64748B"))
        margin.annotate(f"{-old_margins[following_tick]:.2f} m short\none tick later",
                        xy=(following_tick, old_margins[following_tick]),
                        xytext=(95.81, -2.1), fontsize=9, color="#9B4600",
                        arrowprops=dict(arrowstyle="-", color=_COL_HUMAN))

        clearance.set_ylabel("Signed distance between footprints (m)")
        clearance.set(xlim=(96.86, 98.54), ylim=(-0.61, 2.15),
                      xticks=[97.0, 97.4, 97.8, 98.2, 98.5])
        clearance.axhspan(-0.61, 0., color="#FBEDE6", zorder=0)
        for key, color, description, label_position in (
            ("previous", _COL_HUMAN, "overlap", (97.04, -0.47)),
            ("early_yield", _COL_DBN, "clearance", (97.88, 0.88)),
        ):
            minimum = trace["minimum_clearance_50hz"][key]
            xy = (minimum["time_s"], minimum["signed_m"])
            clearance.scatter(*xy, color=color, s=42, edgecolor="white", linewidth=0.8, zorder=5)
            clearance.annotate(f"{100 * abs(xy[1]):.1f} cm {description}", xy=xy, xytext=label_position,
                               color=color, fontsize=9, weight="bold",
                               arrowprops=dict(arrowstyle="-", color=color, shrinkB=4))

        old, new = [diagnostic["variants"][k] for k in ("original", "B")]
        fig.text(0.025, 0.095, "Points show 0.1 s control ticks. Labeled minimum clearances use 0.02 s physics samples.",
                 fontsize=9, color="#475569")
        fig.text(0.025, 0.042, f"All {new['n_total']} trips finished. Mean delay rose from "
                 f"{old['mean_delay_all_s']:.2f} to {new['mean_delay_all_s']:.2f} s. "
                 f"Colliding pairs fell from {old['collision_pairs']} to {new['collision_pairs']}.",
                 fontsize=10, color="#17202A")
        fig.savefig(output, dpi=300, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    render_early_yield_trace(root / "docs/experiments", root / "assets/fig7_5024_early_yield.png")
