# Verifikasi teknis sebelum publikasi paket

Dokumen ini dibuat dari pengujian kode pada berkas `hasil_gabungan.csv` yang diberikan.

## Pengujian yang sudah dilaksanakan

- Preprocessing menghasilkan **363.460** baris setelah filter Senin–Jumat.
- Pembentukan sampel H+1 menghasilkan **322.320** contoh berlabel dari 340 seri.
- Train awal: **89.760** contoh, prevalensi kelas positif **7,1725%**.
- Development hingga 30 Juni 2025: **266.900** contoh; test holdout: **55.420** contoh.
- F1: train 89.760, validasi 44.200; F2: train 133.960, validasi 44.200; F3: train 178.160, validasi 44.880; F4: train 223.040, validasi 43.860.
- Preflight semua fold lulus: `tanggal_target > tanggal_input_akhir`; sekuens 30 baris satu seri; fitur jendela historis terdefinisi dan berurutan; label sesuai ambang.
- Unit test MAD lulus: perubahan return pada indeks `i` **tidak memengaruhi** MAD yang dihitung dari return sebelum `i`.
- Scaler dan epsilon per fold dihitung dari input unik yang termasuk sekuens TRAIN saja.
- Semua model M1–M4 lulus forward pass `(batch,30,17)`; M2–M4 attention berbobot sum=1.
- Smoke training M1–M4 selesai pada F1, seed 42, 256 sampel train dan 128 validasi, 1 epoch: tidak ada error numerik.
- Semua delapan notebook telah diuji struktur dengan `nbformat.validate`, dan seluruh sel kode dikompilasi tanpa SyntaxError.
- Gerbang holdout diuji: **menolak** evaluasi sebelum hasil lengkap validasi 80 run.

## Yang belum dilakukan

- **80 training penuh (4 model × 4 fold × 5 seed) belum dijalankan**, jadi tidak ada tabel skor eksperimen penuh untuk dikutip.
- Final retraining dan holdout belum dijalankan. Data test tidak pernah dipakai untuk memilih model.
- Asumsi data akhir pekan bersifat carry-forward belum diverifikasi secara eksternal.
- Ambang kenaikan minimum 0,5% dan aturan Q25 epsilon adalah keputusan operasional untuk dievaluasi, bukan klaim standar universal.

## Cara mengulang verifikasi sendiri

Jalankan notebook 00, 01, 02, lalu 03; atau setelah notebook 01:

```bash
python -m src.selftest
```

Smoke test menghasilkan hasil *diagnostik* di `outputs/smoke`, **jangan mengutip AP smoke sebagai hasil artikel**.
