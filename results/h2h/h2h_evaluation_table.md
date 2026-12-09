# Rangkuman Hasil Eksperimen Head-to-Head (H2H) REFUGE & Pembuluh Darah

> Sumber data: seluruh metrik di bawah direkap langsung dari berkas `checkpoints/h2h/test_metrics_*.json` dan `checkpoints/h2h/history_*.json` (skrip `run_phase1_h2h.sh`, partisi `master_split_seed42.csv`).

## 1. Kinerja Segmentasi Tahap 1 (H2H Terisolasi)

| Model | Target & Subset | N Uji | Ep Terbaik | Dice (F1) | IoU | Accuracy | Sensitivity | Specificity | Loss Uji |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla DUNet | Optic Disc (REFUGE) | 120 | 24/25 | **95.38%** | 91.37% | 99.83% | 95.68% | 99.92% | 0.0733 |
| Hybrid DUNet | Optic Disc (REFUGE) | 120 | 15/25 | **95.69%** | 91.76% | 99.84% | 97.27% | 99.89% | 0.2409 |
| Hybrid DUNet | Optic Cup (REFUGE) | 120 | 25/25 | **88.11%** | 78.81% | 99.87% | 94.00% | 99.91% | 0.4938 |
| Vanilla DUNet | Blood Vessel (SMDG-19 Guarded) | 69 | 22/25 | **89.56%** | 81.22% | 98.43% | 89.36% | 99.16% | 0.1679 |
| Hybrid DUNet | Blood Vessel (SMDG-19 Guarded) | 69 | 19/25 | **84.88%** | 73.86% | 97.67% | 86.79% | 98.55% | 0.3702 |

## 2. Kinerja Deteksi Glaukoma Tahap 2 pada REFUGE (H2H Skenario 3: Extreme Focal Loss)

| Konfigurasi Detektor | N Uji | Ep Terbaik | Accuracy | AUC-ROC | F1-Score | Sensitivity | Specificity | Precision | TP / TN / FP / FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| Vanilla DUNet + ResNet-50 (Sc3 Extreme Focal) | 121 | 18/20 | **95.04%** | 0.9343 | 72.73% | 66.67% | 98.17% | 80.00% | 8 / 107 / 2 / 4 |
| Hybrid DUNet + ResNet-50 (Sc3 Extreme Focal) | 121 | 16/20 | **96.69%** | 0.9190 | 81.82% | 75.00% | 99.08% | 90.00% | 9 / 108 / 1 / 3 |

## 3. Catatan Pemetaan ke Artikel & Subdataset REFUGE
- **Segmentasi OD & OC REFUGE** dan **Segmentasi Pembuluh Darah (`N = 69`)** pada label *H2H* di Tabel 6 artikel berasal langsung dari berkas pada Bagian 1 di atas (`checkpoints/h2h/test_metrics_*_refuge.json` dan `checkpoints/h2h/test_metrics_*_vessel.json`).
- **Jumlah sampel deteksi H2H (`N = 121`):** Nilai `N = 121` berasal langsung dari total matriks konfusi pada `checkpoints/h2h/test_metrics_detector_*_sc3_refuge.json` (`109` Normal + `12` Glaukoma; pembagian internal saat eksekusi `run_phase1_h2h.sh`), berbeda tipis 1 sampel dari `N = 120` pada partisi uji `master_split_seed42.csv` (`108` Normal + `12` Glaukoma).
- **Deteksi REFUGE pada Tabel 6 artikel (`CE`)** menggunakan evaluasi skenario *Cross-Entropy* (`Vanilla_Scenario1_CE` dan `Hybrid_Scenario1_CE` pada `N = 120`), sedangkan Bagian 2 di atas adalah hasil pelatihan terisolasi khusus REFUGE menggunakan *Extreme Focal Loss* (`gamma = 10.0, alpha = 3.0`), di mana **Hybrid DUNet + ResNet-50 (Sc3 REFUGE)** mencapai akurasi **96,69%** dan spesifisitas **99,08%** (`TP=9, TN=108, FP=1, FN=3`).
