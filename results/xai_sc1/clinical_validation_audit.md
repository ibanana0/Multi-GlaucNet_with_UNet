# Laporan Audit Klinis, Biomarker Medis, & Anti-Shortcut Learning (Pilar 3)

Audit memverifikasi keselarasan keputusan model dengan biomarker klinis oftalmologi (vCDR, aCDR, Vessel Density) serta menguji integritas atensi retina (anti-shortcut).

## 1. Audit Retinal Boundary Energy & Biomarker Sampel Representatif (Grad-CAM)
Target: Minimal 85.0% energi atensi Grad-CAM berada di dalam lingkaran anatomi retina (dievaluasi terhadap kelas prediksi model).

| Kategori Kasus | Image ID | vCDR | Vessel Density | Energy (Orig) | Energy (OD) | Energy (Vessel) | Status Audit |
|---|---|---:|---:|---:|---:|---:|---|
| True Positive | `OIA-ODIR-TEST-ONLINE-135` | 0.83 | 6.22% | 97.6% | 99.6% | 83.3% | ⚠️ PERHATIAN |
| True Negative | `OIA-ODIR-TEST-OFFLINE-360` | 0.37 | 7.80% | 80.4% | 99.9% | 97.0% | ⚠️ PERHATIAN |
| False Positive | `OIA-ODIR-TEST-ONLINE-352` | 0.68 | 2.59% | 86.4% | 97.3% | 92.3% | ✅ LOLOS |
| False Negative | `OIA-ODIR-TEST-OFFLINE-41` | 0.45 | 8.05% | 69.8% | 99.5% | 89.1% | ⚠️ PERHATIAN |

## 2. Analisis Kuantitatif Misclassification & Biomarker Medis (Seluruh Test Set)
Membandingkan profil biomarker klinis dan atribusi cabang pada keempat kuadran hasil prediksi (**TP, TN, FP, FN**):

| Kuadran | N | vCDR (Mean ± Std) | aCDR (Mean ± Std) | Vessel Density (%) | Orig (%) | OD (%) | Vessel (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **TP** | 572 | 0.615 ± 0.189 | 0.403 ± 0.169 | 6.16 ± 2.21% | 86.5% | 3.9% | 9.7% |
| **TN** | 1083 | 0.447 ± 0.145 | 0.233 ± 0.108 | 7.56 ± 2.03% | 73.3% | 8.5% | 18.1% |
| **FP** | 54 | 0.572 ± 0.167 | 0.339 ± 0.132 | 5.70 ± 2.29% | 69.8% | 7.9% | 22.3% |
| **FN** | 144 | 0.507 ± 0.171 | 0.290 ± 0.148 | 6.97 ± 2.03% | 49.2% | 16.8% | 34.0% |

## 3. Audit Komparasi Misclassification vs Ground Truth Masker (Error Propagation Check)
Mengukur apakah kesalahan prediksi (FP/FN) disebabkan oleh kegagalan segmentasi Tahap 1 terhadap Ground Truth Masker, atau murni ambiguitas kasus klinis:

### A. Subset Beranotasi Ground Truth Optic Disc & Cup
| Kelompok | N | Dice OD | Dice OC | vCDR GT | vCDR Pred | |ΔvCDR| |
|---|---:|---:|---:|---:|---:|---:|
| **Prediksi Benar (TP+TN)** | 356 | 0.9376 | 0.8184 | 0.481 | 0.452 | 0.065 |
| **False Positive (FP)** | 23 | 0.8563 | 0.8075 | 0.540 | 0.527 | 0.077 |
| **False Negative (FN)** | 76 | 0.9438 | 0.7996 | 0.505 | 0.480 | 0.073 |

### B. Subset Beranotasi Ground Truth Pembuluh Darah (Vessel)
| Kelompok | N | Dice Vessel | Vessel Density GT | Vessel Density Pred | |ΔVD| |
|---|---:|---:|---:|---:|---:|
| **Prediksi Benar (TP+TN)** | 49 | 0.8435 | 7.93% | 7.98% | 0.48% |
| **False Positive (FP)** | 8 | 0.8081 | 5.21% | 5.20% | 0.25% |
| **False Negative (FN)** | 11 | 0.8328 | 7.76% | 7.97% | 0.44% |

## 4. Uji Korelasi Statistik Biomarker Klinis vs Model
| Pasangan Uji Korelasi | Pearson $r$ | $p$-value (Pearson) | Spearman $\rho$ | $p$-value (Spearman) |
|---|---:|---:|---:|---:|
| **vCDR vs Probabilitas Glaukoma (`pred_prob`)** | 0.4279 | 1.52e-82 | 0.4822 | 1.98e-107 |
| vCDR vs Kontribusi Logit OD (`S_od`) | 0.2160 | 8.40e-21 | 0.2963 | 1.71e-38 |
| Vessel Density vs Probabilitas Glaukoma (`pred_prob`) | -0.3198 | 2.50e-45 | -0.3570 | 7.97e-57 |
| Vessel Density vs Kontribusi Logit Vessel (`S_vessel`) | -0.2353 | 9.87e-25 | -0.3058 | 2.14e-41 |

## 5. Kesimpulan Integritas Klinis
- **Status Anti-Shortcut**: Sebagian besar energi aktivasi berada di dalam retina, dengan sedikit difusi pada citra bersudut tajam.
- **Validasi Medis**: Tabel kuadran TP/TN/FP/FN dan uji korelasi vCDR menyediakan bukti kuantitatif apakah kesalahan prediksi terjadi akibat kasus klinis ambigu (*physiological large cupping* pada FP / stadium dini tanpa *cupping* pada FN) atau karena keterbatasan fitur model.