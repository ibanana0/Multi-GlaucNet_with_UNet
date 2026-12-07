# Rangkuman Evaluasi Pilar 1: Closed-Form Branch Attribution

Evaluasi kontribusi aditif linier eksak pada lapisan klasifikasi Three-Branch ResNet-50.

- **Total Citra Test Set Teruji**: 1853
- **Jumlah Mata Normal**: 1137
- **Jumlah Mata Glaukoma**: 716

## 1. Rata-Rata Kontribusi Relatif Cabang (%)
| Kohort Evaluasi | Cabang Citra Asli (%) | Cabang Optic Disc (%) | Cabang Pembuluh Darah (%) |
|---|---|---|---|
| **Seluruh Test Set (N=1853)** | 75.40 ± 21.48% | **7.71 ± 9.26%** | 16.88 ± 15.35% |
| Kohort Normal (N=1137) | 73.14 ± 21.35% | 8.51 ± 9.49% | 18.35 ± 15.11% |
| Kohort Glaukoma (N=716) | 78.99 ± 21.23% | **6.45 ± 8.75%** | 14.56 ± 15.44% |

## 2. Analisis Kontribusi Cabang Berdasarkan Ketepatan Prediksi
- **Prediksi Benar (N=1655):** Orig `77.87%` | OD `6.92%` | Vessel `15.21%`
- **Salah Klasifikasi / Misclassification (N=198):** Orig `54.80%` | OD `14.35%` | Vessel `30.85%`

## 3. Kesimpulan Atribusi Aditif
- **Cabang Dominan**: Cabang **Citra Asli** memberikan kontribusi logit rata-rata terbesar pada lapisan fusi linier.
- **Sifat Dekomposisi Eksak**: Karena dihitung langsung dari sifat distributif aljabar linier, nilai atribusi bebas dari galat aproksimasi sampling (*zero estimation error*).