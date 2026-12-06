# Project Akhir Text Mining — Klasifikasi Berita Liputan6 Menggunakan Metode TF-IDF dan Algoritma LinearSVC

## Target penelitian
- 4 kelas: olahraga, politik, ekonomi, kesehatan
- Target: 100 artikel per kelas (400 total)
- Sumber yang diizinkan: Liputan6.com
- Periode: 1 Januari–31 Desember 2025
- Kolom: `judul`, `tanggal`, `link`, `isi_konten`, `kategori`, `sumber`
- Algoritma: TF-IDF + Linear Support Vector Classifier (LinearSVC)

## Instalasi (Windows 10/11)
1. Ekstrak ZIP.
2. Buka folder hasil ekstrak di VS Code.
3. Klik dua kali `run.bat`, tunggu instalasi selesai.
4. Di terminal yang terbuka, jalankan:
   `python main.py collect`
5. Setelah selesai, jalankan:
   `python main.py audit`
6. Buka `data/kandidat_liputan6_2025.csv` dan `logs/audit_detail.csv`.
7. Periksa manual bahwa isi artikel benar-benar sesuai kelas dan merupakan artikel utuh.
8. Hanya setelah review, simpan salinan dataset yang sudah disetujui sebagai:
   `data/dataset_final.csv`
9. Jalankan:
   `python main.py train`

## Hasil
- `data/checkpoint.csv`: checkpoint pengumpulan agar proses dapat dilanjutkan.
- `data/kandidat_liputan6_2025.csv`: kandidat artikel yang berhasil diekstrak.
- `logs/audit_detail.csv`, `logs/audit_rekap.csv`, `logs/perlu_perbaikan.csv`: laporan audit teknis.
- `data/dataset_kandidat_400.csv`: dibuat hanya bila tiap kelas memiliki setidaknya 100 artikel lolos audit teknis.
- `models/model_tfidf_linearsvc.joblib`: model terlatih.
- `logs/hasil_prediksi.csv`: hasil prediksi data uji.

## Catatan penting
- Scraper mematuhi HTTP status; bila server memberi 403/429, proses berhenti/menandai kegagalan. Jangan mencoba melewati pembatasan situs.
- Pengambilan artikel berjalan lama karena ada jeda permintaan. Proses dapat dihentikan dengan Ctrl+C; checkpoint disimpan setelah artikel valid ditambahkan.
- Indeks harian yang dapat diakses mungkin tidak menyediakan cukup artikel untuk semua kategori. Jika target belum tercapai, program melaporkan kekurangan. Tidak ada artikel sintetis atau sumber lain yang akan ditambahkan.
- Klasifikasi kategori otomatis bersifat heuristik. Wajib audit label manual sebelum membuat `dataset_final.csv`.
- Dataset kandidat bukan otomatis dataset final. Akurasi model harus dilaporkan bersama pembagian data dan metrik evaluasi.
- Hanya gunakan konten sesuai ketentuan situs dan arahan dosen; simpan URL dan metadata sumber untuk sitasi penelitian.
