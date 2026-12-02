# Catatan metode dan reproduksibilitas (otomatis)

## Dataset dan definisi target
- Sumber: `notebooks/hasil_gabungan.csv` (SHA256 `36a2f2347ad9ffaa4a22eed5f231c6dfe2dfa61bdf2509a33609ab02eb446dda`).
- Data utama: Senin–Jumat, tidak menginterpolasi harga.
- Jumlah seri: 340; sampel berlabel: 322320; lookback: 30 observasi.
- H+1 adalah pengamatan hari kerja berikutnya, bukan esok kalender.
- Label: `r_next > max(0, mu90 + alpha_c*sigma90, 100*ln(1+0.5/100))`.
- Alpha: train awal sampai 2023-06-30; grid [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0] (target prevalensi kalibrasi 0.1).
- MAD: median(|return historis - median historis|) dari 90 return sebelum titik input, skala 1.4826*MAD.
- Epsilon: Q25 MAD positif per komoditas dari input TRAIN fold; fallback return nonnol atau global TRAIN.

## Model, validasi, dan pelaporan
- M1: 2-layer BiLSTM; M2: attention; M3: MAD-guided attention; M4: M3 + epsilon volatility floor.
- BiLSTM baseline adalah adaptasi arsitektur Handrian et al. (2026), bukan replikasi protokol horizon 14 hari.
- Pembagian pengembangan sampai 2025-06-30; test mulai 2025-07-01.
- Setiap fold mempunyai scaler training sendiri. AP adalah metrik utama (average_precision_score).
- Hasil dari smoke test tidak boleh dilaporkan sebagai hasil penelitian.
- Nilai ambang 0.5% dan epsilon merupakan keputusan operasional dengan keterbatasan validitas eksternal.

## Potensi keterbatasan
- Pola harga berulang dapat berasal dari harga stabil maupun carry-forward; data sumber perlu diverifikasi.
- Label adaptif adalah aturan statistik, belum diverifikasi dengan peristiwa ekonomi independen.
- Sampel waktu/provinsi saling bergantung; lima seed bukan replikasi independen pada dataset baru.
