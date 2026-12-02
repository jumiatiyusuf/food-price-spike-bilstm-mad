# Evaluasi Panduan Volatilitas Median MAD pada Temporal Attention BiLSTM untuk Deteksi Lonjakan Harga Pangan Indonesia

Penelitian ini mengevaluasi penggunaan panduan volatilitas berbasis Median Absolute Deviation (MAD) pada Temporal Attention BiLSTM untuk mendeteksi kenaikan signifikan harga pangan pada pengamatan hari kerja berikutnya (H+1).

## Dataset

Data diperoleh dari [Indonesia PIHPS Food Commodity Prices Dataset](https://www.kaggle.com/datasets/muhyusuf1112/indonesia-commodity-price-based-piphs-source) melalui Kaggle, dengan sumber yang dinyatakan berasal dari PIHPS Bank Indonesia. Data mencakup 10 komoditas di 34 provinsi selama Januari 2022–12 Februari 2026. Dari 481.236 observasi awal, diperoleh 322.320 sampel sekuens, terdiri atas 266.900 sampel pengembangan dan 55.420 sampel pengujian akhir.

Petunjuk penempatan dataset tersedia di [data/README.md](data/README.md).

## Metode

Setiap sampel menggunakan 30 pengamatan dengan 17 fitur numerik serta embedding provinsi dan komoditas. Empat konfigurasi model diuji menggunakan empat fold expanding-window dan tiga random seed (42, 123, 2024).

| Model | Konfigurasi                                                                     |
| ----- | ------------------------------------------------------------------------------- |
| M1    | BiLSTM                                                                          |
| M2    | BiLSTM + Temporal Attention                                                     |
| M3    | BiLSTM + MAD-Guided Temporal Attention dengan batas bawah tetap                 |
| M4    | BiLSTM + MAD-Guided Temporal Attention dengan Volatility Floor khusus komoditas |

## Hasil

Average Precision (AP) digunakan sebagai metrik utama. Berikut rata-rata AP yang dilaporkan dalam artikel.

| Model |    Validasi | Pengujian akhir |
| ----- | ----------: | --------------: |
| M1    | **0,17224** |         0,22504 |
| M2    |     0,16082 |         0,22123 |
| M3    |     0,16597 |     **0,22632** |
| M4    |     0,16737 |         0,22416 |

Panduan MAD memperbaiki attention standar pada 9 dari 12 pasangan validasi, tetapi belum menunjukkan keunggulan yang konsisten terhadap BiLSTM dasar. Precision yang rendah juga membatasi penggunaan model sebagai peringatan otomatis.

## Struktur repositori

```text
├── data/              # Informasi dataset
├── notebooks/         # Tahapan eksperimen (00–07)
├── src/               # Kode prapemrosesan, model, pelatihan, dan evaluasi
├── outputs/           # Hasil validasi dan pengujian akhir
├── config.json        # Konfigurasi eksperimen
├── requirements.txt   # Dependensi Python
└── README.md
```

## Cara menjalankan

Lingkungan yang diperiksa: Python 3.14.0, Windows 64-bit, PyTorch 2.13.0 (CPU).

Dari direktori utama proyek, jalankan:

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

Siapkan dataset sesuai `config.json`, lalu jalankan notebook 00–07 secara berurutan. Untuk melihat hasil penelitian yang sudah tersedia, buka folder `outputs/` tanpa melatih ulang model. Gunakan salinan proyek jika ingin mengulang eksperimen agar hasil asli tidak tertimpa.

## Penulis

Jumiati, Risdayanti A. Adam, Nur Azizah Eka Budiarti  
Program Studi Teknik Komputer, Universitas Negeri Makassar
