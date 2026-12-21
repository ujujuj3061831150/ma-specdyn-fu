"""
plot_fig_erasure_scope.py

Standalone reproducible script to generate an IEEE IoT-J double-column
side-by-side grouped bar chart (7.16 in) comparing architectural erasure
scopes from Table V (tab:where) of main.tex:
  (a) Backdoor ASR (%) down
  (b) KL vs. Retrain (nats) down
for Fusion-Only, Modality-Only, and Full Backbone across WESAD, MHEALTH, and PAMAP2.

Visual styling matches Fig. 3 (plot_fig3_theorem1.py) exactly.

Reads directly from:
  - ./results/ma_specdyn_master_summary.md (exact 3-seed Mean +/- Std)
Cross-checks every mean against:
  - ./main.tex (Table V / \\label{tab:where})

Outputs:
  - ./figures/fig_erasure_scope.pdf  (vector, TrueType fonttype 42)
  - ./figures/fig_erasure_scope.png  (600 DPI raster preview)
"""

from __future__ import annotations

import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
MASTER_MD = os.path.join(ROOT, "results", "ma_specdyn_master_summary.md")
TEX_PATH = os.path.join(ROOT, "main.tex")
OUT_DIR = os.path.join(ROOT, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Exact typography and restrained IEEE IoT-J styling from Fig. 3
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
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})

DATASETS = ["WESAD", "MHEALTH", "PAMAP2"]
SCOPES = ["Fusion-Only", "Modality-Only", "Full Backbone"]

# Match Fig. 3 palette identically
COLORS = {
    "Fusion-Only": "#CFD5DC",    # soft light gray
    "Modality-Only": "#7EAAD0",  # soft muted blue
    "Full Backbone": "#EB8D83",  # soft muted coral-red
}
EDGE_COLOR = "#262626"
ERR_KW = dict(ecolor="#1A1A1A", elinewidth=0.65, capsize=2.0, capthick=0.65, fmt="none", zorder=4)

# Matching keys inside results/ma_specdyn_master_summary.md
MD_KEYS = {
    "Fusion-Only": r"Fusion-Only \[Thm 3 Lower Bound\]",
    "Modality-Only": r"Modality-Only \(.*?\)",
    "Full Backbone": r"MA-SpecDyn-FU \(Full Backbone\)",
}

# Matching keys inside main.tex Table V (tab:where)
TEX_KEYS = {
    "Fusion-Only": r"\\texttt\{Fusion-Only\}",
    "Modality-Only": r"\\texttt\{Modality-Only\}",
    "Full Backbone": r"\\texttt\{Full Backbone\}",
}


def load_master_stats(md_path: str) -> tuple[dict, dict, dict, dict]:
    with open(md_path, "r", encoding="utf-8") as f:
        text = f.read()

    asr_m, asr_s, kl_m, kl_s = {s: [] for s in SCOPES}, {s: [] for s in SCOPES}, {s: [] for s in SCOPES}, {s: [] for s in SCOPES}

    for ds in DATASETS:
        sec_m = re.search(
            rf"### {ds} Modality-Selective Unlearning.*?(?=\n### |\Z)",
            text,
            flags=re.S,
        )
        if not sec_m:
            raise ValueError(f"Missing Modality-Selective section for {ds} in {md_path}")
        sec = sec_m.group(0)

        for sc in SCOPES:
            row_m = re.search(
                rf"\|\s*{MD_KEYS[sc]}\s*\|[^|]+\|\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\|",
                sec,
            )
            if not row_m:
                raise ValueError(f"Missing row ({ds}, {sc}) in {md_path}")
            asr_m[sc].append(float(row_m.group(1)))
            asr_s[sc].append(float(row_m.group(2)))
            kl_m[sc].append(float(row_m.group(3)))
            kl_s[sc].append(float(row_m.group(4)))

    return asr_m, asr_s, kl_m, kl_s


def verify_against_table_v(tex_path: str, asr_m: dict, kl_m: dict) -> None:
    with open(tex_path, "r", encoding="utf-8") as f:
        text = f.read()

    tbl_m = re.search(r"\\label\{tab:where\}.*?\\end\{table\*\}", text, flags=re.S)
    if not tbl_m:
        raise ValueError("Could not locate \\label{tab:where} in main.tex")
    block = tbl_m.group(0)

    for i, ds in enumerate(DATASETS):
        for sc in SCOPES:
            # Allow optional \textbf{...} wrapper on winning cells
            pat = (
                rf"^{ds}\s*&[^\n]*?{TEX_KEYS[sc]}[^\n]*?&[^&]*&\s*"
                r"(?:\\textbf\{)?([0-9.]+)\}?\s*&\s*"
                r"(?:\\textbf\{)?([0-9.]+)\}?\s*&"
            )
            m = re.search(pat, block, flags=re.M)
            if not m:
                raise ValueError(f"Could not parse Table V row ({ds}, {sc})")
            tex_asr, tex_kl = float(m.group(1)), float(m.group(2))
            if abs(tex_asr - asr_m[sc][i]) > 1e-6 or abs(tex_kl - kl_m[sc][i]) > 1e-6:
                raise AssertionError(
                    f"Mismatch for ({ds}, {sc}): Table V=({tex_asr}, {tex_kl}) "
                    f"vs master_summary=({asr_m[sc][i]}, {kl_m[sc][i]})"
                )


def plot_fig_erasure_scope() -> None:
    asr_m, asr_s, kl_m, kl_s = load_master_stats(MASTER_MD)
    verify_against_table_v(TEX_PATH, asr_m, kl_m)

    print("Verified Table V parity (3-seed Mean +/- Std):")
    for i, ds in enumerate(DATASETS):
        for sc in SCOPES:
            print(
                f"  {ds:7s} {sc:13s} | ASR={asr_m[sc][i]:5.2f} +/- {asr_s[sc][i]:5.2f}% "
                f"| KL={kl_m[sc][i]:.4f} +/- {kl_s[sc][i]:.4f}"
            )

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2,
        figsize=(7.16, 2.66),
        gridspec_kw={"wspace": 0.24, "left": 0.085, "right": 0.985, "top": 0.855, "bottom": 0.185},
    )

    x = np.arange(len(DATASETS), dtype=float)
    bar_w = 0.209
    offsets = {"Fusion-Only": -0.24, "Modality-Only": 0.0, "Full Backbone": 0.24}

    handles = []
    # Panel (a): Backdoor ASR (%) down
    for sc in SCOPES:
        xp = x + offsets[sc]
        ym = np.array(asr_m[sc], dtype=float)
        ys = np.array(asr_s[sc], dtype=float)
        b = ax_a.bar(
            xp, ym,
            width=bar_w,
            color=COLORS[sc],
            edgecolor=EDGE_COLOR,
            linewidth=0.65,
            label=sc,
            zorder=3,
        )
        # Draw error bars only where std > 0 so true-zero (0.00 +/- 0.00) stays crisp on baseline
        nz = ys > 0.0
        if np.any(nz):
            ax_a.errorbar(xp[nz], ym[nz], yerr=ys[nz], **ERR_KW)
        handles.append(b)

    ax_a.set_ylabel("Backdoor ASR (%) \u2193")
    ax_a.set_ylim(0.0, 68.0)
    ax_a.set_yticks([0, 15, 30, 45, 60])

    # Panel (b): KL vs. Retrain (nats) down
    for sc in SCOPES:
        xp = x + offsets[sc]
        ym = np.array(kl_m[sc], dtype=float)
        ys = np.array(kl_s[sc], dtype=float)
        ax_b.bar(
            xp, ym,
            width=bar_w,
            color=COLORS[sc],
            edgecolor=EDGE_COLOR,
            linewidth=0.65,
            zorder=3,
        )
        nz = ys > 0.0
        if np.any(nz):
            ax_b.errorbar(xp[nz], ym[nz], yerr=ys[nz], **ERR_KW)

    ax_b.set_ylabel("KL vs. Retrain (nats) \u2193")
    ax_b.set_ylim(0.0, 0.88)
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])

    # Shared axis styling matching Fig. 3
    for ax, sublbl in [(ax_a, "(a)"), (ax_b, "(b)")]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.75)
        ax.spines["bottom"].set_linewidth(0.75)
        ax.spines["left"].set_color("#1A1A1A")
        ax.spines["bottom"].set_color("#1A1A1A")
        ax.set_xticks(x)
        ax.set_xticklabels(DATASETS, color="#1A1A1A")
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
        labels=SCOPES,
        loc="upper center",
        bbox_to_anchor=(0.535, 0.99),
        ncol=3,
        frameon=False,
        columnspacing=2.2,
        handlelength=1.45,
        handleheight=0.85,
        handletextpad=0.5,
    )

    for ext, kw in [("pdf", {"dpi": 300}), ("png", {"dpi": 600})]:
        out_path = os.path.join(OUT_DIR, f"fig_erasure_scope.{ext}")
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.04, facecolor="#FFFFFF", **kw)
        print(f"Saved {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    plot_fig_erasure_scope()
