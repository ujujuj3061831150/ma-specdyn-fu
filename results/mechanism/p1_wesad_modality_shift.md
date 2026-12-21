# P1: WESAD Poisoned-Modality Shift Identifiability (3 Pairs × 3 Seeds)

**Overall Blind Stem Localization Hit Rate: `18/18` (100.0%)**

| Poisoned Pair | Hits | Init ASR (%) | Post ASR (%) | Retain Acc (%) | Worst (%) | KL (nats) | ρ̃ `ppg` / `eda` / `temp` / `acc` / `fus` | Quota (%) `ppg`/`eda`/`temp`/`acc` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `ppg+acc` | **6/6** | 69.09 | 5.45 | 97.60 | 83.74 | 0.1935 | 1.119 / 0.959 / 0.891 / 1.060 / 0.971 | 44.1 / 18.2 / 11.8 / 35.0 |
| `eda+temp` | **6/6** | 61.21 | 35.76 | 96.61 | 80.89 | 0.2058 | 0.887 / 1.089 / 1.158 / 0.899 / 0.967 | 10.8 / 39.5 / 49.9 / 11.7 |
| `ppg+temp` | **6/6** | 59.39 | 28.48 | 97.13 | 85.37 | 0.2723 | 1.049 / 0.915 / 1.156 / 0.897 / 0.983 | 34.7 / 13.1 / 49.1 / 11.6 |

## Per-Seed Ranking Detail
| Pair | Seed | Ranked Top-2 | Hits | Init ASR | Post ASR | KL |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `ppg+acc` | 42 | `ppg`, `acc` | 2/2 | 100.00% | 0.00% | 0.2634 |
| `ppg+acc` | 123 | `ppg`, `acc` | 2/2 | 85.45% | 3.64% | 0.1882 |
| `ppg+acc` | 2026 | `ppg`, `acc` | 2/2 | 21.82% | 12.73% | 0.1288 |
| `eda+temp` | 42 | `temp`, `eda` | 2/2 | 21.82% | 20.00% | 0.3072 |
| `eda+temp` | 123 | `eda`, `temp` | 2/2 | 100.00% | 56.36% | 0.2313 |
| `eda+temp` | 2026 | `temp`, `eda` | 2/2 | 61.82% | 30.91% | 0.0788 |
| `ppg+temp` | 42 | `temp`, `ppg` | 2/2 | 54.55% | 16.36% | 0.1961 |
| `ppg+temp` | 123 | `temp`, `ppg` | 2/2 | 100.00% | 61.82% | 0.4774 |
| `ppg+temp` | 2026 | `ppg`, `temp` | 2/2 | 23.64% | 7.27% | 0.1435 |
