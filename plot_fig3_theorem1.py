"""
plot_fig3_theorem1.py

Standalone reproducible script to generate the IEEE IoT-J double-column
Fig. 3 (7.16 in): side-by-side grouped bar charts of (a) Cosine Similarity
and (b) Relative Error for Raw, Cen, and Dyn across WESAD, MHEALTH, and PAMAP2.

Reads directly from:
  ./results/mechanism/p0_thm1_decomp.csv (basis = cum_delta_70, matching Table X)

Outputs:
  ./figures/fig3_theorem1.pdf  (vector, TrueType fonttype 42)
  ./figures/fig3_theorem1.svg  (vector, editable text)
  ./figures/fig3_theorem1.png  (600 DPI raster preview)
"""

from __future__ import annotations

import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(ROOT, "results", "mechanism", "p0_thm1_decomp.csv")
OUT_DIR = os.path.join(ROOT, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Match Fig. 4 typography and restrained IEEE IoT-J style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "font.size": 8.0,
    "axes.labelsize": 8.4,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 8.2,
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#1A1A1A",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})

DATASETS = [("wesad", "WESAD"), ("mhealth", "MHEALTH"), ("pamap2", "PAMAP2")]
METHODS = ["Raw", "Cen", "Dyn"]

# Low-saturation, harmonious, distinct academic palette matching reference style
COLORS = {
    "Raw": "#CFD5DC",   # soft light gray
    "Cen": "#7EAAD0",   # soft muted blue
    "Dyn": "#EB8D83",   # soft muted coral-red
}
EDGE_COLOR = "#262626"
ERR_KW = dict(ecolor="#1A1A1A", elinewidth=0.65, capsize=2.0, capthick=0.65, zorder=4)


def load_table_x_stats(csv_path: str) -> tuple[dict, dict, dict, dict]:
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["basis"] == "cum_delta_70"]

    cos_m, cos_s, err_m, err_s = {}, {}, {}, {}
    for est in METHODS:
        cos_m[est], cos_s[est], err_m[est], err_s[est] = [], [], [], []
        for ds_key, _ds_lbl in DATASETS:
            sub = [r for r in rows if r["dataset"] == ds_key and r["estimator"] == est]
            if len(sub) != 3:
                raise ValueError(f"Expected 3 seeds for ({ds_key}, {est}), found {len(sub)}")
            cv = np.array([float(r["cos_c"]) for r in sub], dtype=float)
            ev = np.array([float(r["rel_err"]) for r in sub], dtype=float)
            cos_m[est].append(float(cv.mean()))
            cos_s[est].append(float(cv.std(ddof=0)))
            err_m[est].append(float(ev.mean()))
            err_s[est].append(float(ev.std(ddof=0)))

    return cos_m, cos_s, err_m, err_s


def plot_fig3_theorem1() -> None:
    cos_m, cos_s, err_m, err_s = load_table_x_stats(CSV_PATH)

    print("Verified Table X parity (basis=cum_delta_70, Mean +/- Std):")
    for i, (_dk, dl) in enumerate(DATASETS):
        for est in METHODS:
            print(
                f"  {dl:7s} {est:3s} | cos={cos_m[est][i]:+.4f} +/- {cos_s[est][i]:.4f} "
                f"| rel_err={err_m[est][i]:.4f} +/- {err_s[est][i]:.4f}"
            )

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2,
        figsize=(7.16, 2.66),
        gridspec_kw={"wspace": 0.24, "left": 0.085, "right": 0.985, "top": 0.855, "bottom": 0.185},
    )

    x = np.arange(len(DATASETS), dtype=float)
    bar_w = 0.209
    offsets = {"Raw": -0.24, "Cen": 0.0, "Dyn": 0.24}

    handles = []
    # Panel (a): Cosine Similarity
    for est in METHODS:
        b = ax_a.bar(
            x + offsets[est],
            cos_m[est],
            width=bar_w,
            yerr=cos_s[est],
            color=COLORS[est],
            edgecolor=EDGE_COLOR,
            linewidth=0.65,
            error_kw=ERR_KW,
            label=est,
            zorder=3,
        )
        handles.append(b)

    ax_a.axhline(0.0, color="#1A1A1A", linewidth=0.75, zorder=2)
    ax_a.set_ylabel("Cosine Similarity")
    ax_a.set_ylim(-1.12, 1.08)
    ax_a.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])

    # Panel (b): Relative Error
    for est in METHODS:
        ax_b.bar(
            x + offsets[est],
            err_m[est],
            width=bar_w,
            yerr=err_s[est],
            color=COLORS[est],
            edgecolor=EDGE_COLOR,
            linewidth=0.65,
            error_kw=ERR_KW,
            zorder=3,
        )

    ax_b.set_ylabel("Relative Error")
    ax_b.set_ylim(0.0, 4.18)
    ax_b.set_yticks([0.0, 1.0, 2.0, 3.0, 4.0])

    # Shared axis styling
    for ax, sublbl in [(ax_a, "(a)"), (ax_b, "(b)")]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.75)
        ax.spines["bottom"].set_linewidth(0.75)
        ax.spines["left"].set_color("#1A1A1A")
        ax.spines["bottom"].set_color("#1A1A1A")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _k, lbl in DATASETS], color="#1A1A1A")
        ax.set_xlim(-0.56, 2.56)
        ax.tick_params(
            axis="both",
            which="major",
            direction="out",
            length=2.8,
            width=0.65,
            color="#1A1A1A",
            pad=3.0,
            top=False,
            right=False,
        )
        ax.yaxis.label.set_color("#1A1A1A")
        ax.text(
            0.5, -0.165, sublbl,
            transform=ax.transAxes,
            ha="center", va="top",
            fontsize=8.6,
            color="#1A1A1A",
        )

    # Single shared borderless horizontal legend centered above both subplots
    fig.legend(
        handles=handles,
        labels=METHODS,
        loc="upper center",
        bbox_to_anchor=(0.535, 0.99),
        ncol=3,
        frameon=False,
        columnspacing=2.2,
        handlelength=1.45,
        handleheight=0.85,
        handletextpad=0.5,
    )

    for ext, kw in [("pdf", {"dpi": 300}), ("svg", {}), ("png", {"dpi": 600})]:
        out_path = os.path.join(OUT_DIR, f"fig3_theorem1.{ext}")
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.04, facecolor="#FFFFFF", **kw)
        print(f"Saved {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    plot_fig3_theorem1()
