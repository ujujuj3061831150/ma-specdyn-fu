### Three-Dataset Macro Averages (WESAD + MHEALTH + PAMAP2, 3 seeds each)
| Method | Retain Acc (%) | Macro-F1 (%) | Worst-Client (%) | Backdoor ASR (%) | KL vs RT (nats) | JSD (nats) | Comm (MB) | Speedup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FedPer (Before) | 97.54 | 96.39 | 91.19 | 81.76 | 0.6181 | 0.1061 | 0.000 | - |
| Retrain (Upper) | 97.18 | 96.55 | 87.31 | 1.06 | 0.0000 | 0.0000 | 235.211 | 1.00x |
| FedEraser | 97.71 | 97.41 | 90.68 | 16.97 | 0.3661 | 0.0579 | 62.723 | 2.44x |
| FedHydra | 98.27 | 97.73 | 90.57 | 16.00 | 0.4467 | 0.0752 | 4.485 | 12.55x |
| Aligned-OSP-FU (r=0) [Old] | 92.41 | 89.75 | 80.66 | 17.06 | 0.8001 | 0.1055 | 0.000 | 195.32x |
| Aligned-OSP-FU (r=2) [Old] | 98.12 | 97.76 | 89.77 | 9.55 | 0.3719 | 0.0600 | 4.043 | 11.15x |
| SpecDyn-FU w/o CurvProp (r=2) | 98.25 | 97.86 | 90.30 | 22.62 | 0.3574 | 0.0648 | 3.931 | 11.17x |
| SpecDyn-FU (r=0, STRUCT) | 95.70 | 93.97 | 87.11 | 23.47 | 0.5489 | 0.0813 | 0.000 | 186.80x |
| SpecDyn-FU (r=2, unstruct) | 98.56 | 98.36 | 90.44 | 10.30 | 0.3261 | 0.0554 | 4.043 | 10.79x |
| SpecDyn-FU (r=2, STRUCT) | 98.80 | 98.63 | 92.37 | 44.17 | 0.3532 | 0.0662 | 3.935 | 11.60x |

### Theorem 1 Quotient-Space Spectral Memory Attenuation (3-Seed Mean ± Std)
| Dataset | High-Curv Rank | cos(e_H, static_raw) | cos(e_H, static_cen) | cos(e_H, dyn_z) | Retention Ratio | Quotient RelErr Raw | Quotient RelErr Cen | Quotient RelErr Dyn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WESAD | 5.67 | 0.0435 ± 0.2576 | 0.7652 ± 0.1311 | 0.5364 ± 0.2211 | 0.3726 ± 0.0355 | 1.4706 ± 0.3744 | 1.4823 ± 0.2892 | 0.8111 ± 0.1693 |
| MHEALTH | 5.00 | 0.4176 ± 0.0608 | 0.8795 ± 0.0298 | 0.7903 ± 0.0299 | 0.5917 ± 0.0474 | 0.9174 ± 0.0172 | 0.7852 ± 0.1024 | 0.6484 ± 0.0417 |
| PAMAP2 | 4.00 | -0.5951 ± 0.0887 | -0.8808 ± 0.0302 | -0.9106 ± 0.0326 | -0.3368 ± 0.0461 | 1.3635 ± 0.0578 | 3.5700 ± 0.2907 | 2.4954 ± 0.1543 |
