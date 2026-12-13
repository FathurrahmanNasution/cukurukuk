# Cukurukuk

Klasifikasi postur duduk (**Good** / **Bad**) dari citra tampak samping kanan menggunakan ekstraksi keypoint **YOLO11n-pose** dan algoritma **K-Nearest Neighbors (KNN)**.

Proyek Akhir Mata Kuliah Computer Vision — Kelompok 3, Program Studi S-1 Ilmu Komputer, Universitas Sumatera Utara.

## Cara kerja

1. YOLO11n-pose (pretrained COCO) mendeteksi tiga keypoint sisi kanan: telinga, bahu, dan pinggul.
2. Dari keypoint dihitung 8 fitur: 6 koordinat ternormalisasi, sudut torso, dan sudut leher.
3. Pipeline StandardScaler + KNN (k = 39, jarak Manhattan, bobot distance) memprediksi label postur.

Hasil pada test set: akurasi 95,12% dan F1 macro 94,58%.

## Isi repository

| Berkas | Keterangan |
|---|---|
| `app.py` | Aplikasi web Streamlit (unggah gambar atau kamera) |
| `knn_postur_duduk.joblib` | Model KNN terlatih beserta daftar fitur |
| `requirements.txt` | Dependensi Python |
| `packages.txt` | Dependensi sistem untuk Streamlit Community Cloud |

## Menjalankan secara lokal

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

Bobot pretrained `yolo11n-pose.pt` diunduh otomatis dari Ultralytics saat aplikasi pertama kali dijalankan.

Gunakan foto dari samping kanan dengan kepala sampai pinggul terlihat.

## Anggota Kelompok 3

- Clarissa Halim (231401020)
- Ferarine (231401095)
- Fathurrahman Nasution (231401110)
- Rivaldo Juanda Tampubolon (231401098)
- Muhammad Rifki Bariq (231401089)
