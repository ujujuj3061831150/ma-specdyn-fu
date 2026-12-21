# MA-SpecDyn-FU

Official PyTorch implementation and archived reproducibility logs for:

> **Modality-Adaptive Federated Unlearning with Spectral Memory for Personalized Wearable Human State Monitoring**  
> Hongjie Chen and Fang Duan  
> *College of Information Science and Engineering, Huaqiao University, Xiamen 361021, China*

---

## Overview

**MA-SpecDyn-FU** (Modality-Adaptive Spectral-Memory Dynamical Federated Unlearning) performs target-offline, auxiliary-data-free client unlearning in personalized multimodal wearable federations:

1. **Online Curvature-Propagated Spectral Memory (Server, zero extra training traffic):** Tracks per-client historical influence in $O(KP)$ server storage without storing multi-round checkpoints or knowing future withdrawals.
2. **Prior-Free Blind Modality Diagnosis & Sparse Erasure (Server):** Applies continuous Wiener filtering and leave-one-out BatchNorm re-aggregation, scores residual dominance $\tilde{\rho}_m$ across sensor stems and fusion (48/48 top-2 localization hits across 24 runs), and allocates a fixed 25% erasure budget.
3. **Optional Channel-Structured Edge Recovery (`Edge-STRUCT`, $r \in \{0, 2\}$):** Compresses recovery masks by $37.0\times$ (330–333 B) and cuts aggregate recovery payload by 98.3% relative to exclusion retraining (3.964 MB vs. 235.211 MB) at a $10.70\times$ speedup.

### Summary Benchmark Results (Canonical `SINE`, 3-Dataset × 3-Seed Macro Average)

| Method | Ret. Acc (%) | Macro-F1 (%) | Worst-Client (%) | ASR (%) ↓ | KL (nats) ↓ | JSD (nats) ↓ | Payload (MB) ↓ | Speedup ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FedPer (Before) | 97.54 | 96.39 | 91.19 | 81.76 | 0.6181 | 0.1061 | 0.000 | — |
| Retrain (Reference) | 97.18 | 96.55 | 87.31 | 1.06 | 0.0000 | 0.0000 | 235.211 | 1.00× |
| **MA-SpecDyn-FU (`r=0`)** | 92.77 | 90.19 | 82.31 | 9.72 | 0.7734 | 0.0958 | **0.000** | **159.34×** |
| **MA-SpecDyn-FU (`r=2`)** | **98.53** | **98.38** | **90.81** | **5.00** | **0.3499** | 0.0594 | 3.964 | 10.70× |

---

## Repository Structure

```text
.
├── data_loader.py                  # Multimodal preprocessing, temporal-block splitting, boundary purging, triggers
├── models.py                       # Decoupled 1D-CNN stems, gated fusion, private personalized heads
├── fl_core.py                      # Synchronous FedPer training & online curvature-propagated spectral memory
├── unlearning.py                   # MA-SpecDyn-FU (r=0/2) + GA, FedEraser, NoT-Full, MoDe, FedHydra, SFU, SSFU, controls
├── metrics_privacy.py              # Retained utility, worst-client, forward KL/JSD, backdoor ASR, 5-fold loss MIA
├── run_ma_specdyn_benchmark.py     # Main 3-dataset x 3-seed benchmark (Tables III, IV, S4–S6)
├── run_mechanism_experiments.py    # Theorem 1 error decomposition, Benign Recovery-Only, WESAD shift (Figs. 3–4, S7, S10, S13)
├── run_upgrades_suite.py           # Target-online baselines (SFU/SSFU), Square-DC, Benign macro (Fig. 5, S9–S10)
├── plot_fig_*.py                   # Reproducible vector figure scripts (Figs. 2–5, S1–S2)
├── edge_deploy/
│   ├── export_and_bench.py         # FP32 ONNX export, parity verification, workstation CPU benchmark
│   ├── laptop_baseline.json        # Archived ONNX Runtime CPU timings & RSS (Table S1)
│   └── onnx/                       # Exported FP32 ONNX models (401.7–407.8 KB)
└── results/                        # Archived CSV/Markdown experiment logs matching all reported tables
```

---

## Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.11 and PyTorch 2.x on Windows / Linux (CPU or CUDA GPU).

---

## Dataset Preparation

No raw wearable datasets are redistributed in this repository. Download the three public benchmarks from their original sources and place them under `./data/`:

```text
data/
├── WESAD/              # https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx (Schmidt et al., ACM ICMI 2018)
├── MHEALTHDATASET/     # https://archive.ics.uci.edu/dataset/319/mhealth+dataset (Banos et al., IWAAL 2014, CC BY 4.0)
└── PAMAP2_Dataset/     # https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring (Reiss & Stricker, ISWC 2012, CC BY 4.0)
```

> **License note:** WESAD is distributed by the University of Siegen for scientific, non-commercial use with attribution to the dataset owners.

---

## Reproducing Experiments & Figures

### 1. Main Benchmark (Canonical `SINE`, Seeds 42 / 123 / 2026)
```bash
python run_ma_specdyn_benchmark.py --datasets wesad mhealth pamap2 --seeds 42 123 2026
```

### 2. Mechanism & Disentanglement Experiments (Theorem 1, Benign Matched-Mask Control, WESAD Modality Shift)
```bash
python run_mechanism_experiments.py
```

### 3. Target-Online Baselines, `Square-DC` Trigger, and Benign Cohort Benchmarks
```bash
python run_upgrades_suite.py
```

### 4. ONNX Export & Workstation CPU Footprint Profiling
```bash
python edge_deploy/export_and_bench.py
```

### 5. Regenerating Paper Figures (from Archived Results)
```bash
python plot_fig_erasure_scope.py
python plot_fig2_tradeoff.py
python plot_fig3_theorem1.py
python plot_fig4_heatmap.py
python plot_fig5_dumbbell.py
python plot_fig6_multi_exit.py
```

---

## Archived Logs

All numerical tables reported in the manuscript and Supplementary Material are audited against the archived CSV/Markdown outputs in `results/` (`results/ma_specdyn_*`, `results/mechanism/*`, `results/upgrades/*`) and `edge_deploy/laptop_baseline.json`.

---

## License

This codebase is released under the [MIT License](LICENSE). Third-party benchmark datasets remain governed by their respective licenses.
