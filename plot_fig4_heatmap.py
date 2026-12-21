"""
plot_fig4_heatmap.py

Standalone reproducible script to generate the redesigned IEEE IoT-J
single-column Fig. 4: a minimal 3x4 diverging heatmap of blind modality
orthogonal dominance (rho_tilde_m) from the WESAD poisoned-modality shift
experiment.

Reads directly from:
  ./results/mechanism/p1_wesad_modality_shift.csv

Outputs:
  ./figures/fig4_blind_modality.pdf  (vector, TrueType fonttype 42)
  ./figures/fig4_blind_modality.svg  (vector, editable text)
  ./figures/fig4_blind_modality.png  (600 DPI raster preview)
"""

from __future__ import annotations

import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(ROOT, "results", "mechanism", "p1_wesad_modality_shift.csv")
OUT_DIR = os.path.join(ROOT, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# IEEE IoT-J single-column styling with Arial/Helvetica
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "mathtext.default": "it",
    "font.size": 8.0,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

MODALITIES = ["ppg", "eda", "temp", "acc"]
MOD_LABELS = ["PPG", "EDA", "TEMP", "ACC"]

PAIRS = [
    ("ppg+acc", "PPG + ACC", {"ppg", "acc"}),
    ("eda+temp", "EDA + TEMP", {"eda", "temp"}),
    ("ppg+temp", "PPG + TEMP", {"ppg", "temp"}),
]


def load_dominance_matrix(csv_path: str) -> tuple[np.ndarray, np.ndarray]:
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    mat = np.zeros((len(PAIRS), len(MODALITIES)), dtype=float)
    pois_mask = np.zeros((len(PAIRS), len(MODALITIES)), dtype=bool)

    for i, (pair_key, _label, pois_set) in enumerate(PAIRS):
        sub = [r for r in rows if r["pair"] == pair_key]
        if len(sub) != 3:
            raise ValueError(f"Expected 3 seeds for pair '{pair_key}', found {len(sub)}")
        for j, mod in enumerate(MODALITIES):
            vals = [float(r[f"rho_{mod}"]) for r in sub]
            mat[i, j] = float(np.mean(vals))
            pois_mask[i, j] = mod in pois_set

    return mat, pois_mask


def _rel_luminance(rgba: tuple[float, float, float, float]) -> float:
    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b, _ = rgba
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def plot_fig4(mat: np.ndarray, pois_mask: np.ndarray) -> None:
    # Symmetric range centered strictly at 1.0 for soft coolwarm appearance
    vmin, vmax = 0.80, 1.20
    cmap = plt.get_cmap("coolwarm")
    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)

    # IEEE single-column width (3.5 in); explicit axes placement for exact proportions
    fig = plt.figure(figsize=(3.5, 1.98))
    ax = fig.add_axes([0.235, 0.235, 0.565, 0.70])
    cax = fig.add_axes([0.822, 0.235, 0.0235, 0.70])

    im = ax.imshow(
        mat,
        cmap=cmap,
        norm=norm,
        aspect="auto",
        interpolation="nearest",
        rasterized=False,
    )

    # Borderless, tightly packed heatmap with outward short ticks
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_xticks(np.arange(len(MOD_LABELS)))
    ax.set_xticklabels(MOD_LABELS, color="#111111")
    ax.set_yticks(np.arange(len(PAIRS)))
    ax.set_yticklabels([p[1] for p in PAIRS], color="#111111")
    ax.tick_params(
        axis="both",
        which="major",
        length=2.3,
        width=0.58,
        color="#111111",
        direction="out",
        pad=2.8,
        top=False,
        right=False,
    )
    ax.set_xlabel("Sensor modality", color="#111111", labelpad=4.0)
    ax.set_ylabel("Poisoned pair", color="#111111", labelpad=5.0)

    # Cell annotations: 3 decimal places; bold for actually poisoned modalities
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            lum = _rel_luminance(cmap(norm(val)))
            # High-contrast adaptive text color (light text only on deep red/blue)
            txt_color = "#FFFFFF" if lum < 0.24 else "#1A1A1A"
            weight = "bold" if pois_mask[i, j] else "normal"
            ax.text(
                j, i, f"{val:.3f}",
                ha="center", va="center",
                fontsize=7.3,
                fontweight=weight,
                color=txt_color,
            )

    # Thin, borderless continuous colorbar on the right
    cbar = fig.colorbar(im, cax=cax, orientation="vertical")
    cbar.outline.set_visible(False)
    cbar.set_ticks([0.8, 0.9, 1.0, 1.1, 1.2])
    cbar.ax.tick_params(
        length=2.1,
        width=0.55,
        color="#111111",
        direction="out",
        labelsize=7.0,
        pad=2.4,
    )
    cbar.set_label(r"Dominance ($\tilde{\rho}_m$)", fontsize=7.2, color="#111111", labelpad=5.0)

    for ext, kw in [
        ("pdf", {"dpi": 300}),
        ("svg", {}),
        ("png", {"dpi": 600}),
    ]:
        out_path = os.path.join(OUT_DIR, f"fig4_blind_modality.{ext}")
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.04, **kw)
        print(f"Saved {out_path}")
    plt.close(fig)


def main() -> None:
    mat, pois_mask = load_dominance_matrix(CSV_PATH)
    print("Verified 3x4 dominance matrix (rows=pairs, cols=PPG/EDA/TEMP/ACC):")
    for i, (_k, lbl, _s) in enumerate(PAIRS):
        vals_str = "  ".join(
            f"{mat[i, j]:.3f}{'*' if pois_mask[i, j] else ' '}"
            for j in range(len(MODALITIES))
        )
        print(f"  {lbl:10s}: {vals_str}")
    plot_fig4(mat, pois_mask)


if __name__ == "__main__":
    main()
