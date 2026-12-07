# Laporan Ablasi Kausal (master_split_seed42.csv — Bebas Kebocoran Data): 2-Branch vs 3-Branch

> **Catatan Metodologi:** Kedua model (**2-Branch tanpa vessel** dan **3-Branch `Hybrid_Scenario1_CE` dengan vessel**) dilatih dan dievaluasi pada split resmi `master_split_seed42.csv` yang identik persis (`Train = 8.617`, `Val = 1.846`, `Test = 1.853` [1.137 Normal, 716 Glaukoma]), dengan Tahap 1 (`HybridDUNet` OD & Vessel) dibekukan (`requires_grad=False`) serta hiperparameter identik (Cross-Entropy `gamma=0.0, alpha=1.0`, AdamW `lr=5e-5, weight_decay=1e-4`, CosineAnnealingLR, `batch_size=4`, `epochs=20`, Dropout `0.4`, average fusion). Bebas kebocoran data uji ke data latih.

## 1. Perbandingan Metrik Test Set (N = 1.853)

| Metrik | 2-Branch (Tanpa Vessel) | 3-Branch (Hybrid_Scenario1_CE) | Selisih (Δ 3B - 2B) |
| --- | --- | --- | --- |
| Accuracy | 89.58% | 89.31% | -0.27% |
| Sensitivity | 79.75% | 79.47% | -0.28% |
| Specificity | 95.78% | 95.51% | -0.26% |
| Precision | 92.25% | 91.77% | -0.47% |
| F1-Score | 85.54% | 85.18% | -0.36% |
| AUC-ROC | 0.9541 | 0.9531 | -0.0011 |
| TP / TN / FP / FN | 571 / 1089 / 48 / 145 | 569 / 1086 / 51 / 147 | - |

## 2. Analisis Per-Sampel (McNemar Test & Transisi Prediksi)

- **McNemar Exact p-value**: `0.696468`
- **McNemar Chi-square (continuity-corrected)**: `0.1524` (`p = 0.696270`)
- **Tabel Kontingensi McNemar**:
  - Kedua model benar ($n_{11}$): **1605**
  - Kedua model salah ($n_{00}$): **143**
  - 2-Branch salah, 3-Branch benar ($n_{01}$): **50**
  - 2-Branch benar, 3-Branch salah ($n_{10}$): **55**
- **Total Sampel Berubah Prediksi**: **105** kasus (lihat `changed_cases.csv` / `changed_cases.json`)
- **Glaukoma (Positif, N = 716)**:
  - TP (2-Branch) $\rightarrow$ FN (3-Branch): **33** kasus
  - FN (2-Branch) $\rightarrow$ TP (3-Branch): **31** kasus *(net perubahan TP: -2)*
- **Normal (Negatif, N = 1.137)**:
  - FP (2-Branch) $\rightarrow$ TN (3-Branch): **19** kasus *(net perubahan TN: -3)*
  - TN (2-Branch) $\rightarrow$ FP (3-Branch): **22** kasus
