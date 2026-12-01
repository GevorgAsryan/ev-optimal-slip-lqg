#!/usr/bin/env python3
"""Generate a publication-grade dark-mode benchmark figure comparing
Classic Hydraulic Bang-Bang ABS vs. EV EKF-LQG Optimal Slip Control.

Reads time-series CSVs from `data/` and writes `assets/comparison.png`.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np


DATA_DIR = Path("data")
ASSETS_DIR = Path("assets")
OUTPUT_PATH = ASSETS_DIR / "comparison.png"

# Dark-mode palette tuned for high contrast and print/screen clarity
BG_FIG = "#0B0F17"
BG_AX = "#111827"
GRID_COLOR = "#1F2937"
SPINE_COLOR = "#334155"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"

C_LQG_VEH = "#38BDF8"      # Electric sky blue (EKF-LQG vehicle / primary)
C_LQG_WHL = "#2DD4BF"      # Teal (EKF-LQG wheel / slip / motor)
C_LQG_HYD = "#F59E0B"      # Amber (EKF-LQG hydraulic blend)
C_ABS_VEH = "#F87171"      # Coral red (Classic ABS vehicle)
C_ABS_WHL = "#FB7185"      # Rose (Classic ABS wheel / slip / hydraulic)
C_OPT_SLIP = "#FDE047"     # Bright gold (Optimal peak slip lambda*)
C_JUMP = "#FBBF24"         # Gold marker for t = 0.8 s jump


def load_csv(path: Path) -> Dict[str, np.ndarray]:
    cols: Dict[str, List[float]] = {}
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames is not None
        for name in reader.fieldnames:
            cols[name] = []
        for row in reader:
            for name in reader.fieldnames:
                val = row[name]
                cols[name].append(float(val) if val != "NaN" else math.nan)
    return {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}


def stopping_distance(d: Dict[str, np.ndarray]) -> float:
    return float(np.trapezoid(d["v"], d["t"]))


def rms_slip_error(d: Dict[str, np.ndarray], v_min: float = 1.5) -> float:
    mask = d["v"] >= v_min
    err = d["slip"][mask] - d["lambda_star"][mask]
    return float(np.sqrt(np.mean(err * err)))


def style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_AX)
    ax.grid(True, which="major", color=GRID_COLOR, linewidth=0.8, alpha=0.9)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9.5, length=3.5)
    for spine in ax.spines.values():
        spine.set_color(SPINE_COLOR)
        spine.set_linewidth(0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    scenarios = [
        {
            "slug": "black_ice",
            "title": "Scenario 1: Black Ice  (μ = 0.15)",
            "jump_t": None,
        },
        {
            "slug": "dry_to_ice",
            "title": "Scenario 2: Dry-to-Ice Jump  (μ = 0.90 → 0.15 at t = 0.8 s)",
            "jump_t": 0.8,
        },
    ]

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Inter", "Helvetica", "Arial"],
            "axes.edgecolor": SPINE_COLOR,
            "axes.labelcolor": TEXT_PRIMARY,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "text.color": TEXT_PRIMARY,
            "figure.facecolor": BG_FIG,
            "savefig.facecolor": BG_FIG,
        }
    )

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(16.5, 11.2),
        dpi=200,
        sharex="col",
        gridspec_kw={"height_ratios": [1.0, 1.0, 1.15], "hspace": 0.24, "wspace": 0.16},
    )

    fig.suptitle(
        "EV EKF-LQG Optimal Slip Control vs. Classic Hydraulic Bang-Bang ABS",
        fontsize=16.5,
        fontweight="bold",
        color=TEXT_PRIMARY,
        y=0.975,
    )
    fig.text(
        0.5,
        0.942,
        "100 km/h (27.8 m/s) → 0 Emergency Stop  •  Nonlinear Burckhardt Tire  •  2 ms Bidirectional EV Motor + 40 ms Hydraulic Blend",
        ha="center",
        va="center",
        fontsize=10.5,
        color=TEXT_MUTED,
    )

    for col_idx, sc in enumerate(scenarios):
        abs_d = load_csv(DATA_DIR / f"{sc['slug']}_abs.csv")
        lqg_d = load_csv(DATA_DIR / f"{sc['slug']}_ekf_lqg.csv")
        jump_t = sc["jump_t"]

        ax_spd = axes[0, col_idx]
        ax_slp = axes[1, col_idx]
        ax_trq = axes[2, col_idx]

        for ax in (ax_spd, ax_slp, ax_trq):
            style_axes(ax)

        t_max = max(float(abs_d["t"][-1]), float(lqg_d["t"][-1])) * 1.03

        # ------------------------------------------------------------------
        # Row 1: Vehicle vs. Wheel Speed
        # ------------------------------------------------------------------
        ax_spd.plot(
            abs_d["t"], abs_d["v"], color=C_ABS_VEH, lw=1.8, ls="--", alpha=0.9, label="Classic ABS: Vehicle v"
        )
        ax_spd.plot(
            abs_d["t"], abs_d["v_wheel"], color=C_ABS_WHL, lw=1.1, alpha=0.55, label="Classic ABS: Wheel Rω"
        )
        ax_spd.plot(
            lqg_d["t"], lqg_d["v"], color=C_LQG_VEH, lw=2.3, label="EV EKF-LQG: Vehicle v"
        )
        ax_spd.plot(
            lqg_d["t"], lqg_d["v_wheel"], color=C_LQG_WHL, lw=1.5, ls="-.", alpha=0.95, label="EV EKF-LQG: Wheel Rω"
        )

        ax_spd.set_title(sc["title"], fontsize=12.5, fontweight="bold", color=TEXT_PRIMARY, pad=10)
        if col_idx == 0:
            ax_spd.set_ylabel("Speed [m/s]", fontsize=10.5, fontweight="bold")
        ax_spd.set_ylim(-0.8, 30.5)
        ax_spd.set_xlim(0.0, t_max)

        # Summary callout badge in clear lower-left space (offset past t=0.8s line on Scenario 2)
        d_abs = stopping_distance(abs_d)
        d_lqg = stopping_distance(lqg_d)
        saved = d_abs - d_lqg
        pct = 100.0 * saved / d_abs
        badge = (
            f"Stopping Distance\n"
            f"EKF-LQG : {d_lqg:5.1f} m\n"
            f"ABS     : {d_abs:5.1f} m\n"
            f"Saved   : {saved:5.1f} m (−{pct:.1f}%)"
        )
        badge_x = 0.025 if col_idx == 0 else 0.075
        ax_spd.text(
            badge_x,
            0.07,
            badge,
            transform=ax_spd.transAxes,
            fontsize=8.6,
            family="monospace",
            color=TEXT_PRIMARY,
            va="bottom",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#0F172A", edgecolor="#38BDF8", alpha=0.94, lw=1.0),
        )
        ax_spd.legend(
            loc="upper right",
            frameon=True,
            facecolor="#0F172A",
            edgecolor=SPINE_COLOR,
            fontsize=8.5,
            labelcolor=TEXT_PRIMARY,
            ncol=1,
        )

        # ------------------------------------------------------------------
        # Row 2: Slip Ratio vs. Optimal Peak
        # ------------------------------------------------------------------
        # Restrict plotted slip to active braking regime (v >= 0.8 m/s) so v->0 stop singularity
        # does not obscure active slip-tracking performance
        abs_m = abs_d["v"] >= 0.8
        lqg_m = lqg_d["v"] >= 0.8

        ax_slp.plot(
            abs_d["t"][abs_m],
            abs_d["slip"][abs_m],
            color=C_ABS_WHL,
            lw=1.15,
            alpha=0.72,
            label="Classic ABS Slip λ",
        )
        ax_slp.plot(
            lqg_d["t"][lqg_m],
            lqg_d["slip"][lqg_m],
            color=C_LQG_WHL,
            lw=2.0,
            alpha=0.98,
            label="EV EKF-LQG Slip λ",
        )
        ax_slp.plot(
            lqg_d["t"][lqg_m],
            lqg_d["lambda_star"][lqg_m],
            color=C_OPT_SLIP,
            lw=1.7,
            ls="--",
            label="Optimal Peak λ*(μ)",
        )

        if col_idx == 0:
            ax_slp.set_ylabel("Slip Ratio λ [–]", fontsize=10.5, fontweight="bold")
        ax_slp.set_ylim(-0.02, 1.08)

        rms_abs = rms_slip_error(abs_d)
        rms_lqg = rms_slip_error(lqg_d)
        rms_cut = 100.0 * (rms_abs - rms_lqg) / rms_abs
        slp_x = 0.025 if col_idx == 0 else 0.075
        ax_slp.text(
            slp_x,
            0.94,
            f"RMS Slip Error (v ≥ 1.5 m/s):  EKF-LQG {rms_lqg:.4f}  vs.  ABS {rms_abs:.4f}  (−{rms_cut:.1f}%)",
            transform=ax_slp.transAxes,
            fontsize=8.5,
            color=TEXT_PRIMARY,
            va="top",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#0F172A", edgecolor=SPINE_COLOR, alpha=0.92),
        )
        ax_slp.legend(
            loc="upper left",
            bbox_to_anchor=(slp_x - 0.005, 0.80),
            frameon=True,
            facecolor="#0F172A",
            edgecolor=SPINE_COLOR,
            fontsize=8.5,
            labelcolor=TEXT_PRIMARY,
        )

        # ------------------------------------------------------------------
        # Row 3: Braking Torque (Motor vs. Hydraulic)
        # ------------------------------------------------------------------
        ax_trq.axhline(0.0, color="#475569", lw=0.9, ls="-", zorder=1)
        ax_trq.plot(
            abs_d["t"],
            abs_d["torque_hyd"],
            color=C_ABS_WHL,
            lw=1.05,
            alpha=0.52,
            label="Classic ABS: Hydraulic",
            zorder=2,
        )
        ax_trq.plot(
            lqg_d["t"],
            lqg_d["torque_hyd"],
            color=C_LQG_HYD,
            lw=2.0,
            alpha=0.95,
            label="EV EKF-LQG: Hydraulic Blend",
            zorder=3,
        )
        ax_trq.plot(
            lqg_d["t"],
            lqg_d["torque_mot"],
            color=C_LQG_VEH,
            lw=2.0,
            alpha=0.98,
            label="EV EKF-LQG: EV Motor (±)",
            zorder=4,
        )

        if col_idx == 0:
            ax_trq.set_ylabel("Braking Torque [N·m]", fontsize=10.5, fontweight="bold")
            ax_trq.set_ylim(-120, 1250)
        else:
            ax_trq.set_ylim(-680, 2150)
            ax_trq.axhline(900.0, color=C_LQG_VEH, lw=0.9, ls=":", alpha=0.55)
            ax_trq.text(
                1.35,
                955.0,
                "EV Motor Limit (+900 N·m)",
                ha="left",
                va="bottom",
                fontsize=8.2,
                color=C_LQG_VEH,
                alpha=0.9,
            )

            # High-resolution inset in empty upper-right space showing bidirectional EV motor
            # canceling 40 ms hydraulic decay at t = 0.8 s
            ax_ins = inset_axes(
                ax_trq,
                width="46%",
                height="43%",
                loc="upper right",
                bbox_to_anchor=(0.0, 0.12, 0.985, 0.86),
                bbox_transform=ax_trq.transAxes,
                borderpad=0.5,
            )
            style_axes(ax_ins)
            ax_ins.set_facecolor("#090D16")
            for sp in ax_ins.spines.values():
                sp.set_visible(True)
                sp.set_color("#475569")
                sp.set_linewidth(0.9)

            win = (lqg_d["t"] >= 0.65) & (lqg_d["t"] <= 1.05)
            ax_ins.axhline(0.0, color="#475569", lw=0.8)
            ax_ins.axvline(0.8, color=C_JUMP, lw=1.1, ls="--", alpha=0.9)
            ax_ins.plot(lqg_d["t"][win], lqg_d["torque_hyd"][win], color=C_LQG_HYD, lw=1.8, label="Hyd Blend")
            ax_ins.plot(lqg_d["t"][win], lqg_d["torque_mot"][win], color=C_LQG_VEH, lw=2.0, label="EV Motor")
            ax_ins.fill_between(
                lqg_d["t"][win],
                0.0,
                np.minimum(lqg_d["torque_mot"][win], 0.0),
                color=C_LQG_VEH,
                alpha=0.22,
            )
            ax_ins.set_xlim(0.65, 1.05)
            ax_ins.set_ylim(-680, 1020)
            ax_ins.set_title("Zoom: Active Hydraulic-Lag Cancellation (0.65–1.05 s)", fontsize=7.8, color=TEXT_PRIMARY, pad=3)
            ax_ins.tick_params(labelsize=7.4, colors=TEXT_MUTED)
            ax_ins.annotate(
                "−547 N·m\npropulsive pulse",
                xy=(0.81, -545),
                xytext=(0.865, -420),
                fontsize=7.6,
                color=C_LQG_VEH,
                fontweight="bold",
                va="center",
                arrowprops=dict(arrowstyle="->", color=C_LQG_VEH, lw=1.0),
            )

        ax_trq.set_xlabel("Time [s]", fontsize=10.5, fontweight="bold")
        ax_trq.legend(
            loc="upper right" if col_idx == 0 else "lower right",
            frameon=True,
            facecolor="#0F172A",
            edgecolor=SPINE_COLOR,
            fontsize=8.5,
            labelcolor=TEXT_PRIMARY,
        )

        # Vertical jump marker across all 3 subplots in Scenario 2
        if jump_t is not None:
            for row_i, ax in enumerate((ax_spd, ax_slp, ax_trq)):
                ax.axvline(jump_t, color=C_JUMP, lw=1.2, ls=":", alpha=0.85, zorder=5)
                if row_i == 0:
                    ax.text(
                        jump_t + 0.28,
                        28.7,
                        "Ice Jump (t = 0.8 s)",
                        color=C_JUMP,
                        fontsize=8.4,
                        fontweight="bold",
                        va="top",
                        ha="left",
                    )

    fig.subplots_adjust(left=0.06, right=0.985, top=0.895, bottom=0.065)
    fig.savefig(OUTPUT_PATH, dpi=200, facecolor=BG_FIG)
    plt.close(fig)
    print(f"Saved publication figure to {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
