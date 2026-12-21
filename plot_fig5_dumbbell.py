"""
plot_fig5_dumbbell.py

Standalone reproducible script to generate the redesigned IEEE IoT-J
single-column Fig. 5 (3.5 in): a clean horizontal dumbbell plot comparing
Residual Backdoor ASR (%) across 7 methods under SINE and Square-DC triggers.

Reads directly from verified workspace result tables:
  - ./results/ma_specdyn_master_summary.md (SINE macro ASR for canonical baselines)
  - ./results/upgrades/task_sine_macro.csv (SINE macro ASR for SFU*, SSFU*, Ours)
  - ./results/upgrades/task_pulse_macro.csv (Square-DC macro ASR for all 7 methods)

Outputs:
  ./figures/fig5_dumbbell.pdf  (vector, TrueType fonttype 42)
  ./figures/fig5_dumbbell.svg  (vector, editable text)
  ./figures/fig5_dumbbell.png  (600 DPI raster preview)
"""

from __future__ import annotations

import csv
import os
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.abspath(__file__))
MASTER_MD = os.path.join(ROOT, "results", "ma_specdyn_master_summary.md")
SINE_CSV = os.path.join(ROOT, "results", "upgrades", "task_sine_macro.csv")
PULSE_CSV = os.path.join(ROOT, "results", "upgrades", "task_pulse_macro.csv")
OUT_DIR = os.path.join(ROOT, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Match Fig. 2, Fig. 3, and Fig. 4 typography and restrained IEEE IoT-J styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "font.size": 7.6,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 7.3,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#2B2B2B",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})

# Low-saturation Nature / IEEE palette harmonized with Fig. 2-4
C_LINE = "#B4BDC6"        # light gray connector
C_SINE_EDGE = "#4E7EA8"   # low-saturation blue hollow circle
C_DC_FILL = "#C45C52"     # soft brick-red filled diamond
C_DC_EDGE = "#7A2E27"     # subtle dark brick border
C_TXT = "#1F2428"


def _read_upgrade_asr(csv_path: str) -> dict[str, float]:
    out: dict[str, float] = {}
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            name = row["method"].strip()
            val = float(row["asr_mean"])
            out[name] = val
    return out


def _read_master_asr(md_path: str) -> dict[str, float]:
    out: dict[str, float] = {}
    with open(md_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("|"):
                continue
            parts = [p.strip() for p in line.strip().strip("|").split("|")]
            if len(parts) < 6 or parts[0] in ("Method", "---"):
                continue
            m = re.match(r"([0-9]+(?:\.[0-9]+)?)", parts[5])
            if m:
                out[parts[0]] = float(m.group(1))
    return out


def load_verified_data() -> list[tuple[str, float, float, bool]]:
    sine_up = _read_upgrade_asr(SINE_CSV)
    pulse_up = _read_upgrade_asr(PULSE_CSV)
    master = _read_master_asr(MASTER_MD)

    mapping = [
        ("Ours (r=2)", "MA-SpecDyn-FU (r=2, Edge-STRUCT)", "MA-SpecDyn-FU (r=2, Edge-STRUCT)", True),
        ("Ours (r=0)", "MA-SpecDyn-FU (r=0)", "MA-SpecDyn-FU (r=0)", True),
        ("SFU*", "SFU (TMLR'26*)", "SFU (TMLR'26*)", False),
        ("FedHydra", "FedHydra", "FedHydra (TSC'26)", False),
        ("MoDe", "MoDe (IoT-J'24)", "MoDe (IoT-J'24)", False),
        ("SSFU*", "SSFU (IoT-J'26*)", "SSFU (IoT-J'26*)", False),
        ("NoT-Full", "NoT-Full (Stem-L1, r=5)", "NoT-Full (Stem-L1, r=5)", False),
    ]

    records: list[tuple[str, float, float, bool]] = []
    for label, sine_key, pulse_key, is_ours in mapping:
        s_val = sine_up[sine_key] if sine_key in sine_up else master[sine_key]
        p_val = pulse_up[pulse_key]
        records.append((label, s_val, p_val, is_ours))

    # Sort strictly ascending by SINE ASR (lowest at top)
    records.sort(key=lambda r: r[1])
    return records


def plot_fig5_dumbbell() -> None:
    data = load_verified_data()
    print("Verified 7-method ASR data (sorted ascending by SINE):")
    for lbl, s_val, p_val, is_ours in data:
        tag = " [ours]" if is_ours else ""
        print(f"  {lbl:10s}: SINE={s_val:5.2f}% | Square-DC={p_val:5.2f}%{tag}")

    n = len(data)
    y_pos = list(range(n))

    fig, ax = plt.subplots(
        figsize=(3.5, 2.26),
        gridspec_kw={"left": 0.225, "right": 0.968, "top": 0.865, "bottom": 0.195},
    )

    # Horizontal dumbbell segments and points (uniform encoding across all 7 methods)
    for y, (_lbl, s_val, p_val, _is_ours) in zip(y_pos, data):
        ax.plot([s_val, p_val], [y, y], color=C_LINE, linewidth=0.92, solid_capstyle="round", zorder=2)
        ax.scatter(
            s_val, y,
            s=27.5, marker="o",
            facecolors="#FFFFFF", edgecolors=C_SINE_EDGE, linewidths=1.00,
            zorder=4,
        )
        ax.scatter(
            p_val, y,
            s=22.7, marker="D",
            facecolors=C_DC_FILL, edgecolors=C_DC_EDGE, linewidths=0.46,
            zorder=5,
        )

    # Put lowest SINE ASR at the top
    ax.set_ylim(-0.58, n - 0.42)
    ax.invert_yaxis()

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in data], color=C_TXT)
    for tick_lbl, (_lbl, _s, _p, is_ours) in zip(ax.get_yticklabels(), data):
        if is_ours:
            tick_lbl.set_fontweight("bold")

    ax.set_xlim(0.0, 82.0)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xlabel("Residual Backdoor ASR (%) \u2193", labelpad=3.8, color=C_TXT)

    # Ultra-faint vertical dashed grid only
    ax.xaxis.grid(True, linestyle="--", linewidth=0.38, color="#E4E8EC", zorder=0)
    ax.yaxis.grid(False)
    ax.set_axisbelow(True)

    # Clean, thin spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.6)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.spines["left"].set_color("#2B2B2B")
    ax.spines["bottom"].set_color("#2B2B2B")

    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=2.2,
        width=0.55,
        color="#2B2B2B",
        pad=2.8,
        top=False,
        right=False,
    )

    # Compact borderless legend centered above plot (never covers any data point)
    handles = [
        Line2D(
            [0], [0],
            marker="o", linestyle="None",
            markersize=5.0, markerfacecolor="#FFFFFF",
            markeredgecolor=C_SINE_EDGE, markeredgewidth=1.00,
            label="SINE",
        ),
        Line2D(
            [0], [0],
            marker="D", linestyle="None",
            markersize=4.3, markerfacecolor=C_DC_FILL,
            markeredgecolor=C_DC_EDGE, markeredgewidth=0.46,
            label="Square-DC",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.595, 0.992),
        ncol=2,
        frameon=False,
        columnspacing=1.8,
        handletextpad=0.35,
    )

    for ext, kw in [("pdf", {"dpi": 300}), ("svg", {}), ("png", {"dpi": 600})]:
        out_path = os.path.join(OUT_DIR, f"fig5_dumbbell.{ext}")
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.035, facecolor="#FFFFFF", **kw)
        print(f"Saved {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    plot_fig5_dumbbell()
