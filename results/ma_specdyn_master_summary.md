### THREE-DATASET MACRO AVERAGES (WESAD + MHEALTH + PAMAP2, 15 Methods, 3 seeds each)
| Method | Retain Acc (%) | Macro-F1 (%) | Worst-Client (%) | MIA Gap (%) | Backdoor ASR (%) | KL vs RT (nats) | JSD (nats) | Comm (MB) | Speedup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FedPer (Before) | 97.54 | 96.39 | 91.19 | 3.57 | 81.76 | 0.6181 | 0.1061 | 0.000 | - |
| Retrain (Upper) | 97.18 | 96.55 | 87.31 | 2.79 | 1.06 | 0.0000 | 0.0000 | 235.211 | 1.00x |
| GA | 97.64 | 96.83 | 89.24 | 4.00 | 40.63 | 0.7005 | 0.1047 | 8.625 | 31.81x |
| FedEraser | 97.71 | 97.41 | 90.68 | 2.90 | 16.97 | 0.3661 | 0.0579 | 62.723 | 2.43x |
| FedRecovery | 59.79 | 51.74 | 46.56 | 3.74 | 50.74 | 3.6970 | 0.3715 | 0.000 | 3460.94x |
| NoT | 97.82 | 97.12 | 88.41 | 2.22 | 74.77 | 0.4968 | 0.0857 | 15.681 | 15.11x |
| NoT-Full (Stem-L1, r=5) | 97.10 | 95.52 | 89.63 | 3.05 | 76.69 | 0.6675 | 0.1017 | 39.202 | 5.98x |
| MoDe (IoT-J'24) | 95.86 | 94.40 | 88.02 | 3.57 | 22.58 | 0.6476 | 0.1047 | 39.202 | 6.03x |
| FedHydra | 98.27 | 97.73 | 90.57 | 3.50 | 16.00 | 0.4467 | 0.0752 | 4.485 | 12.78x |
| MA-SpecDyn-FU w/o ModPower (r=2) | 98.40 | 98.18 | 90.07 | 3.76 | 11.16 | 0.3527 | 0.0592 | 3.955 | 10.71x |
| MA-SpecDyn-FU w/o CurvProp (r=2) | 98.37 | 97.85 | 90.39 | 3.28 | 12.63 | 0.4807 | 0.0761 | 3.954 | 10.68x |
| MA-SpecDyn-FU w/o Decouple (r=2) | 93.45 | 90.02 | 77.19 | 3.88 | 1.52 | 1.5017 | 0.1466 | 4.051 | 11.19x |
| MA-SpecDyn-FU (r=0, One-Shot) | 92.77 | 90.19 | 82.31 | 4.21 | 9.72 | 0.7734 | 0.0958 | 0.000 | 159.34x |
| MA-SpecDyn-FU (r=2, Unstruct) | 98.50 | 98.36 | 90.66 | 4.15 | 4.52 | 0.3553 | 0.0598 | 4.043 | 10.85x |
| MA-SpecDyn-FU (r=2, Edge-STRUCT) | 98.53 | 98.38 | 90.81 | 4.40 | 5.00 | 0.3499 | 0.0594 | 3.964 | 10.70x |

### WESAD Sensitivity to Modality Power Exponent gamma (3-Seed Mean ± Std)
| Power Exponent | Retain Acc (%) | Worst-Client (%) | Backdoor ASR (%) | KL vs RT (nats) | Comm (MB) |
| --- | --- | --- | --- | --- | --- |
| gamma=4 | 97.55 ± 0.26 | 83.33 ± 1.15 | 5.45 ± 4.45 | 0.1822 ± 0.0528 | 5.503 |
| gamma=6 | 97.60 ± 0.27 | 83.74 ± 0.57 | 5.45 ± 5.35 | 0.1935 ± 0.0551 | 5.530 |
| gamma=8 | 97.69 ± 0.27 | 83.74 ± 0.57 | 4.85 ± 4.54 | 0.1839 ± 0.0448 | 5.524 |

### WESAD Multi-Client Unlearning (1 -> 2 -> 3 clients, 3-Seed Mean ± Std)
| Setting | Remain Acc (%) | Worst-Client (%) | Client-0 ASR (%) | Client-0 KL vs Retrain |
| --- | --- | --- | --- | --- |
| Retrain (-1) | 94.39 ± 2.32 | 71.82 ± 11.60 | 0.00 ± 0.00 | 0.0000 ± 0.0000 |
| MA-SpecDyn-FU (-1) | 97.60 ± 0.27 | 83.74 ± 0.57 | 5.45 ± 5.35 | 0.1935 ± 0.0551 |
| Retrain (-2) | 93.32 ± 1.98 | 77.24 ± 7.20 | 0.00 ± 0.00 | 0.0000 ± 0.0000 |
| MA-SpecDyn-FU (-2) | 96.88 ± 1.50 | 85.37 ± 2.63 | 13.33 ± 4.77 | 0.1617 ± 0.0883 |
| Retrain (-3) | 93.88 ± 2.60 | 78.46 ± 5.01 | 0.00 ± 0.00 | 0.0000 ± 0.0000 |
| MA-SpecDyn-FU (-3) | 96.42 ± 1.09 | 83.33 ± 1.15 | 8.48 ± 3.43 | 0.1334 ± 0.0679 |

### MHEALTH Multi-Client Unlearning (1 -> 2 -> 3 clients, 3-Seed Mean ± Std)
| Setting | Remain Acc (%) | Worst-Client (%) | Client-0 ASR (%) | Client-0 KL vs Retrain |
| --- | --- | --- | --- | --- |
| Retrain (-1) | 97.74 ± 1.27 | 91.83 ± 1.19 | 3.17 ± 4.49 | 0.0000 ± 0.0000 |
| MA-SpecDyn-FU (-1) | 98.95 ± 0.70 | 93.41 ± 3.12 | 2.38 ± 1.94 | 0.2770 ± 0.0435 |
| Retrain (-2) | 98.59 ± 0.83 | 92.47 ± 3.51 | 3.17 ± 4.49 | 0.0000 ± 0.0000 |
| MA-SpecDyn-FU (-2) | 99.63 ± 0.52 | 97.04 ± 4.19 | 2.38 ± 1.94 | 0.3636 ± 0.1760 |
| Retrain (-3) | 99.33 ± 0.94 | 97.56 ± 3.45 | 0.00 ± 0.00 | 0.0000 ± 0.0000 |
| MA-SpecDyn-FU (-3) | 99.47 ± 0.40 | 96.30 ± 2.77 | 11.11 ± 6.25 | 0.3288 ± 0.1526 |

### PAMAP2 Multi-Client Unlearning (1 -> 2 -> 3 clients, 3-Seed Mean ± Std)
| Setting | Remain Acc (%) | Worst-Client (%) | Client-0 ASR (%) | Client-0 KL vs Retrain |
| --- | --- | --- | --- | --- |
| Retrain (-1) | 99.41 ± 0.49 | 98.28 ± 1.53 | 0.00 ± 0.00 | 0.0000 ± 0.0000 |
| MA-SpecDyn-FU (-1) | 99.05 ± 0.40 | 95.27 ± 3.51 | 7.17 ± 1.93 | 0.5791 ± 0.0905 |
| Retrain (-2) | 99.06 ± 0.47 | 97.19 ± 1.45 | 0.67 ± 0.94 | 0.0000 ± 0.0000 |
| MA-SpecDyn-FU (-2) | 98.77 ± 0.44 | 95.55 ± 1.75 | 31.50 ± 17.35 | 0.7771 ± 0.1686 |
| Retrain (-3) | 99.38 ± 0.48 | 98.08 ± 1.42 | 1.50 ± 2.12 | 0.0000 ± 0.0000 |
| MA-SpecDyn-FU (-3) | 96.83 ± 2.92 | 93.62 ± 4.70 | 47.50 ± 16.65 | 0.9271 ± 0.3982 |

### WESAD Modality-Selective Unlearning & Theorem 3 Fusion-Only Check (3-Seed Mean ± Std)
| Scope | Retain Acc (%) | Backdoor ASR (%) | KL vs Retrain | Comm (MB) |
| --- | --- | --- | --- | --- |
| MA-SpecDyn-FU (Full Backbone) | 97.60 ± 0.27 | 5.45 ± 5.35 | 0.1935 ± 0.0551 | 5.530 |
| Modality-Only (stems.ppg,stems.acc) | 97.72 ± 0.32 | 9.70 ± 6.18 | 0.3290 ± 0.0722 | 3.538 |
| Fusion-Only [Thm 3 Lower Bound] | 97.78 ± 0.96 | 27.88 ± 11.24 | 0.2592 ± 0.0576 | 2.849 |

### MHEALTH Modality-Selective Unlearning & Theorem 3 Fusion-Only Check (3-Seed Mean ± Std)
| Scope | Retain Acc (%) | Backdoor ASR (%) | KL vs Retrain | Comm (MB) |
| --- | --- | --- | --- | --- |
| MA-SpecDyn-FU (Full Backbone) | 98.95 ± 0.70 | 2.38 ± 1.94 | 0.2770 ± 0.0435 | 3.579 |
| Modality-Only (stems.ecg,stems.chest_acc) | 98.81 ± 0.17 | 0.00 ± 0.00 | 0.5215 ± 0.1303 | 2.270 |
| Fusion-Only [Thm 3 Lower Bound] | 99.27 ± 0.52 | 38.10 ± 18.54 | 0.3657 ± 0.1027 | 1.827 |

### PAMAP2 Modality-Selective Unlearning & Theorem 3 Fusion-Only Check (3-Seed Mean ± Std)
| Scope | Retain Acc (%) | Backdoor ASR (%) | KL vs Retrain | Comm (MB) |
| --- | --- | --- | --- | --- |
| MA-SpecDyn-FU (Full Backbone) | 99.05 ± 0.40 | 7.17 ± 1.93 | 0.5791 ± 0.0905 | 2.784 |
| Modality-Only (stems.hr_temp,stems.hand_imu) | 98.86 ± 0.54 | 13.00 ± 9.23 | 0.7062 ± 0.0993 | 1.787 |
| Fusion-Only [Thm 3 Lower Bound] | 99.13 ± 0.20 | 48.00 ± 15.31 | 0.5421 ± 0.1397 | 1.421 |
