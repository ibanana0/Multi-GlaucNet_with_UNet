# Laporan Ablasi Kausal: 2-Branch (Tanpa Vessel) vs 3-Branch (Dengan Vessel)

## 1. Perbandingan Metrik Test Set (N = 1.848)

| Metrik | 2-Branch (Tanpa Vessel) | 3-Branch (Hybrid_Scenario1_CE - Eval Split Sama) | 3-Branch (Hybrid_Scenario1_CE - Baseline Referensi N=1.853) |
| --- | --- | --- | --- |
| Accuracy | 88.96% | 92.21% | 89.31% |
| Sensitivity | 80.28% | 84.62% | 79.89% |
| Specificity | 94.44% | 97.00% | 95.25% |
| Precision | 90.11% | 94.68% | 91.37% |
| F1-Score | 84.91% | 89.36% | 85.25% |
| AUC-ROC | 0.9537 | 0.9743 | 0.9527 |
| TP / TN / FP / FN | 574 / 1070 / 63 / 141 | 605 / 1099 / 34 / 110 | 572 / 1083 / 54 / 144 |

## 2. Analisis Per-Sampel (McNemar Test & Transisi Prediksi)

- **McNemar Exact p-value**: `6.53e-08` (sangat signifikan secara statistik, $p < 0.001$)
- **McNemar Chi-square (continuity-corrected)**: `28.0726` ($p = 1.17e-07$)
- **Tabel Kontingensi McNemar**:
  - Kedua model benar ($n_{11}$): **1.612**
  - Kedua model salah ($n_{00}$): **112**
  - 2-Branch salah, 3-Branch benar ($n_{01}$): **92**
  - 2-Branch benar, 3-Branch salah ($n_{10}$): **32**
- **Total Sampel Berubah Prediksi**: **124** kasus (lihat `changed_cases.csv` / `changed_cases.json`)
- **Glaukoma (Positif)**:
  - TP (2-Branch) $\rightarrow$ FN (3-Branch): **20** kasus
  - FN (2-Branch) $\rightarrow$ TP (3-Branch): **51** kasus *(net gain: +31 kasus glaukoma tertolong)*
- **Normal (Negatif)**:
  - FP (2-Branch) $\rightarrow$ TN (3-Branch): **41** kasus *(net gain: -29 false positive)*
  - TN (2-Branch) $\rightarrow$ FP (3-Branch): **12** kasus
