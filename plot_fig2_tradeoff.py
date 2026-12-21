"""
plot_fig2_tradeoff.py

Standalone reproducible script to generate the IEEE IoT-J single-column
Fig. 2 (3.5 in): a broken-y-axis trade-off scatter plot of Retain Accuracy
vs. Backdoor ASR across the 10 main methods (Table IX macro averages).

Data source: verified three-dataset macro averages from Table IX (tab:macro)
in main.tex / results/ma_specdyn_master_summary.md.

Outputs:
  ./figures/fig2_tradeoff.pdf  (vector, TrueType fonttype 42)
  ./figures/fig2_tradeoff.svg  (vector, editable text)
  ./figures/fig2_tradeoff.png  (600 DPI raster preview)
"""

from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Match Fig. 3 and Fig. 4 typography and restrained IEEE IoT-J style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "font.size": 7.2,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "axes.linewidth": 0.52,
    "axes.edgecolor": "#333333",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})

# Palette harmonized with Fig. 3 & Fig. 4 (unchanged)
C_GRAY_HOLLOW = "#737F8C"
C_DARK_GRAY = "#47525E"
C_BLUE = "#72A0C9"
C_BLUE_EDGE = "#2E4F6E"
C_CORAL = "#E37268"
C_CORAL_DEEP = "#A32F28"
C_TXT = "#2E3338"

# Exact Table IX (tab:macro) coordinates; offsets in points for uniform visual spacing:
# (label, backdoor_asr_pct, retain_acc_pct, kind, (ox_pt, oy_pt), ha, va)
POINTS = [
    ("FedPer (Before)", 81.76, 97.54, "before",   (  2.0,  5.0), "right",  "bottom"),
    ("Retrain",          1.06, 97.18, "retrain",  ( -1.0, -5.6), "left",   "top"),
    ("GA",              40.63, 97.64, "baseline", (  0.0, -5.2), "center", "top"),
    ("FedEraser",       16.97, 97.71, "baseline", (  4.8, -2.5), "left",   "top"),
    ("Static-Sub. (ctrl)", 50.74, 59.79, "baseline", (  5.2,  0.0), "left",   "center"),
    ("NoT-Full",        76.69, 97.10, "baseline", ( -3.8, -4.6), "right",  "top"),
    ("MoDe",            22.58, 95.86, "baseline", (  0.0, -5.2), "center", "top"),
    ("FedHydra",        16.00, 98.27, "baseline", (  4.2,  3.8), "left",   "bottom"),
    ("Ours (r=0)",       9.72, 92.77, "ours0",    (  6.2,  0.0), "left",   "center"),
    ("Ours (r=2)",       5.00, 98.53, "ours2",    (  0.0,  6.2), "center", "bottom"),
]


def _draw_point(ax: plt.Axes, x: float, y: float, kind: str) -> None:
    if kind == "before":
        # Diameter ~12% smaller than 30 -> area 23; thinner outline
        ax.scatter(x, y, s=23, marker="o", facecolors="none", edgecolors=C_GRAY_HOLLOW, linewidths=0.82, zorder=4)
    elif kind == "retrain":
        ax.scatter(x, y, s=25, marker="D", facecolors=C_DARK_GRAY, edgecolors="#262626", linewidths=0.45, zorder=4)
    elif kind == "baseline":
        ax.scatter(x, y, s=25, marker="o", facecolors=C_BLUE, edgecolors=C_BLUE_EDGE, linewidths=0.45, zorder=4)
    elif kind == "ours0":
        # Star diameter ~8% smaller than 78/88 -> area 66/74; thinner outline
        ax.scatter(x, y, s=66, marker="*", facecolors="none", edgecolors=C_CORAL_DEEP, linewidths=0.78, zorder=5)
    elif kind == "ours2":
        ax.scatter(x, y, s=74, marker="*", facecolors=C_CORAL, edgecolors=C_CORAL_DEEP, linewidths=0.52, zorder=6)


def _draw_break_marks(ax_top: plt.Axes, ax_bot: plt.Axes, top_span: float, bot_span: float) -> None:
    # Exact identical physical slope and length on both panels
    d = 0.013
    dy_top = 0.014
    dy_bot = dy_top * (top_span / bot_span)
    kw_top = dict(transform=ax_top.transAxes, color="#333333", clip_on=False, linewidth=0.52)
    ax_top.plot((-d, +d), (-dy_top, +dy_top), **kw_top)
    ax_top.plot((1 - d, 1 + d), (-dy_top, +dy_top), **kw_top)

    kw_bot = dict(transform=ax_bot.transAxes, color="#333333", clip_on=False, linewidth=0.52)
    ax_bot.plot((-d, +d), (1 - dy_bot, 1 + dy_bot), **kw_bot)
    ax_bot.plot((1 - d, 1 + d), (1 - dy_bot, 1 + dy_bot), **kw_bot)


def plot_fig2_tradeoff() -> None:
    # Identical physical height per y-unit across upper and lower panels
    y_top_lim = (91.5, 99.6)   # span = 8.1 units
    y_bot_lim = (59.0, 60.6)   # span = 1.6 units (tight around FedRecovery=59.79)
    top_span = y_top_lim[1] - y_top_lim[0]
    bot_span = y_bot_lim[1] - y_bot_lim[0]

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1,
        sharex=True,
        figsize=(3.5, 2.52),
        gridspec_kw={
            "height_ratios": [top_span, bot_span],
            "hspace": 0.085,
            "left": 0.160,
            "right": 0.968,
            "top": 0.968,
            "bottom": 0.168,
        },
    )

    for lbl, x, y, kind, (ox, oy), ha, va in POINTS:
        is_ours = kind in ("ours0", "ours2")
        ax = ax_top if y >= 80.0 else ax_bot
        _draw_point(ax, x, y, kind)
        ax.annotate(
            lbl,
            xy=(x, y),
            xytext=(ox, oy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=6.10 if is_ours else 5.75,
            fontweight="bold" if is_ours else "normal",
            color=C_CORAL_DEEP if is_ours else C_TXT,
            zorder=7,
        )

    # Axis limits and clean ticks
    ax_top.set_xlim(-4.8, 89.2)
    ax_top.set_ylim(*y_top_lim)
    ax_top.set_yticks([92, 94, 96, 98])

    ax_bot.set_ylim(*y_bot_lim)
    ax_bot.set_yticks([60])
    ax_bot.set_xticks([0, 20, 40, 60, 80])

    # Hide facing spines for clean broken-axis styling
    ax_top.spines["bottom"].set_visible(False)
    ax_bot.spines["top"].set_visible(False)

    for ax in (ax_top, ax_bot):
        ax.grid(True, linestyle="--", linewidth=0.35, color="#E7EAEE", zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(
            axis="both",
            which="major",
            direction="out",
            length=2.0,
            width=0.48,
            color="#333333",
            pad=2.4,
            top=False,
            right=False,
        )

    ax_top.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
    _draw_break_marks(ax_top, ax_bot, top_span, bot_span)

    ax_bot.set_xlabel("Backdoor ASR (%) \u2193", labelpad=3.5, color="#1A1A1A")
    fig.text(
        0.036,
        0.568,
        "Retain Accuracy (%) \u2191",
        va="center",
        ha="center",
        rotation="vertical",
        fontsize=7.8,
        color="#1A1A1A",
    )

    for ext, kw in [("pdf", {"dpi": 300}), ("svg", {}), ("png", {"dpi": 600})]:
        out_path = os.path.join(OUT_DIR, f"fig2_tradeoff.{ext}")
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.035, facecolor="#FFFFFF", **kw)
        print(f"Saved {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    plot_fig2_tradeoff()
