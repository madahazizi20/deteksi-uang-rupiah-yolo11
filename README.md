# 💵 RupiahVision AI — Deteksi & Penghitung Uang Kertas Rupiah (YOLO11n)

Project Ujian Akhir Semester (UAS) Mata Kuliah **Kecerdasan Buatan**  
Program Studi **D3 Manajemen Informatika — PSDKU Kota Kediri, Politeknik Negeri Malang (2026)**

## 👥 Identitas Kelompok
- **Anggota 1:** [Abudullah Najib] — [243107030141]
- **Anggota 2:** [Muhammad Madah Azizi] — [243107030068]

## 🎯 Deskripsi & Fitur Inovasi
Sistem *Computer Vision* berbasis **Ultralytics YOLO11n** untuk mendeteksi 8 pecahan uang kertas Rupiah (`Rp 1.000`, `Rp 2.000`, `Rp 5.000`, `Rp 10.000`, `Rp 20.000`, `Rp 50.000`, `Rp 75.000`, dan `Rp 100.000`) secara *real-time*.

**Fitur Utama Aplikasi Web (`app.py`):**
1. **Deteksi Multi-Objek:** Mendukung input unggah gambar maupun kamera/webcam langsung.
2. **Kalkulasi Total Otomatis:** Menghitung jumlah lembar, variasi pecahan, serta total nominal uang secara instan.
3. **Asisten Suara (Text-to-Speech):** Membacakan hasil total nominal dalam Bahasa Indonesia untuk aksesibilitas penyandang tunanetra.

## 📊 Hasil Evaluasi Model (30 Epoch)
- **mAP@0.5:** `1.000` (100%)
- **mAP@0.5:0.95:** `0.897` (89.7%)
- **Precision:** `0.988` (98.8%)
- **Recall:** `0.984` (98.4%)

## 🚀 Cara Menjalankan Aplikasi Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```
