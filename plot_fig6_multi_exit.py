"""
plot_fig6_multi_exit.py

Standalone reproducible script to generate an IEEE IoT-J single-column
line plot visualizing Multi-Client Exit results from Table XIII (tab:extra)
of main.tex: Residual Backdoor ASR (%) vs. Number of Departing Clients (1, 2, 3)
across WESAD, MHEALTH, and PAMAP2.

Reads directly from:
  - ./main.tex (Table XIII / \\label{tab:extra}, authoritative source)
Cross-checks against:
  - ./results/ma_specdyn_master_summary.md

Outputs:
  - ./figures/fig6_multi_exit.pdf  (vector, TrueType fonttype 42)
  - ./figures/fig6_multi_exit.png  (600 DPI raster preview)
"""

from __future__ import annotations

import os
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
TEX_PATH = os.path.join(ROOT, "main.tex")
MASTER_MD = os.path.join(ROOT, "results", "ma_specdyn_master_summary.md")
OUT_DIR = os.path.join(ROOT, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Match Fig. 3 and Fig. 5 typography and restrained IEEE IoT-J styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "font.size": 7.6,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "axes.linewidth": 0.65,
    "axes.edgecolor": "#1A1A1A",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})

CLIENTS = [1, 2, 3]
DATASETS = ["WESAD", "MHEALTH", "PAMAP2"]

# Harmonized low-saturation palette matching Fig. 3 and Fig. 5,
# paired with distinct marker shapes for grayscale print legibility.
STYLE = {
    "WESAD": {
        "color": "#5485B0",     # low-saturation blue
        "marker": "o",          # circle
        "markersize": 4.2,
        "zorder": 5,
    },
    "MHEALTH": {
        "color": "#383E45",     # dark gray (distinct from black axes)
        "marker": "s",          # square
        "markersize": 3.8,
        "zorder": 3,
    },
    "PAMAP2": {
        "color": "#DC6E64",     # soft coral red
        "marker": "^",          # triangle
        "markersize": 4.6,
        "zorder": 4,
    },
}


def load_table_xiii_asr(tex_path: str) -> dict[str, list[float]]:
    with open(tex_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Scope strictly to Table XIII (tab:extra)
    m = re.search(r"\\label\{tab:extra\}.*?\\end\{table\*\}", text, flags=re.S)
    if not m:
        raise ValueError("Could not locate \\label{tab:extra} in main.tex")
    block = m.group(0)

    data: dict[str, list[float]] = {}
    for ds in DATASETS:
        row_m = re.search(
            rf"Multi-Client Exit \({ds}\)\s*&[^&]*&[^&]*&[^&]*&\s*([0-9.]+)\s*/\s*([0-9.]+)\s*/\s*([0-9.]+)",
            block,
        )
        if not row_m:
            raise ValueError(f"Could not parse Multi-Client Exit ASR row for {ds}")
        data[ds] = [float(row_m.group(i)) for i in (1, 2, 3)]
    return data


def verify_against_master_md(md_path: str, data: dict[str, list[float]]) -> None:
    with open(md_path, "r", encoding="utf-8") as f:
        text = f.read()

    for ds in DATASETS:
        sec_m = re.search(
            rf"### {ds} Multi-Client Unlearning.*?(?=\n### |\Z)",
            text,
            flags=re.S,
        )
        if not sec_m:
            raise ValueError(f"Missing {ds} Multi-Client Unlearning section in {md_path}")
        sec = sec_m.group(0)
        for k, expected in zip(CLIENTS, data[ds]):
            row_m = re.search(
                rf"\|\s*MA-SpecDyn-FU \(-{k}\)\s*\|[^|]+\|[^|]+\|\s*([0-9.]+)\s*±",
                sec,
            )
            if not row_m:
                raise ValueError(f"Missing MA-SpecDyn-FU (-{k}) row for {ds}")
            actual = float(row_m.group(1))
            if abs(actual - expected) > 1e-6:
                raise AssertionError(
                    f"Mismatch for {ds} (-{k}): Table XIII={expected} vs master_summary={actual}"
                )


def plot_fig6_multi_exit() -> None:
    data = load_table_xiii_asr(TEX_PATH)
    verify_against_master_md(MASTER_MD, data)

    print("Verified Table XIII Multi-Client Exit ASR (%) across datasets:")
    for ds in DATASETS:
        vals = " / ".join(f"{v:.2f}" for v in data[ds])
        print(f"  {ds:7s}: {vals}")

    fig, ax = plt.subplots(
        figsize=(3.46, 2.08),
        gridspec_kw={"left": 0.145, "right": 0.968, "top": 0.955, "bottom": 0.215},
    )

    # Plot straight-line segments connecting exact true means (no smoothing/fitting)
    for ds in DATASETS:
        st = STYLE[ds]
        ax.plot(
            CLIENTS,
            data[ds],
            color=st["color"],
            linestyle="-",
            linewidth=1.15,
            marker=st["marker"],
            markersize=st["markersize"],
            markerfacecolor=st["color"],
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.45,
            label=ds,
            zorder=st["zorder"],
            clip_on=False,
        )

    ax.set_xlim(0.84, 3.16)
    ax.set_xticks(CLIENTS)
    ax.set_xticklabels(["1", "2", "3"], color="#1A1A1A")
    ax.set_xlabel("Number of Departing Clients", labelpad=4.0, color="#1A1A1A")

    ax.set_ylim(0.0, 53.0)
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_ylabel("Residual Backdoor ASR (%)", labelpad=4.0, color="#1A1A1A")

    # Very faint horizontal dashed grid only
    ax.yaxis.grid(True, linestyle="--", linewidth=0.38, color="#E4E8EC", zorder=0)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)

    # Clean black axes; remove top and right spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.spines["left"].set_color("#1A1A1A")
    ax.spines["bottom"].set_color("#1A1A1A")

    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=2.4,
        width=0.6,
        color="#1A1A1A",
        pad=2.8,
        top=False,
        right=False,
    )

    # Borderless, transparent legend in upper-left whitespace
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.015, 0.985),
        frameon=False,
        handlelength=1.8,
        handletextpad=0.55,
        labelspacing=0.38,
        borderaxespad=0.2,
    )

    for ext, kw in [("pdf", {"dpi": 300}), ("png", {"dpi": 600})]:
        out_path = os.path.join(OUT_DIR, f"fig6_multi_exit.{ext}")
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.035, facecolor="#FFFFFF", **kw)
        print(f"Saved {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    plot_fig6_multi_exit()
