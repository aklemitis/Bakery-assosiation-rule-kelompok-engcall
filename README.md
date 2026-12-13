# Evaluasi Stabilitas Aturan Asosiasi Antarperiode Waktu pada Data Transaksi Toko Roti

Proyek PjBL Mata Kuliah Machine Learning  
Dosen Pengampu: Marisha Pertiwi, S.Tr.Kom., M.Kom.

**Metode utama:** Apriori  
**Pembanding (baseline):** FP-Growth  
**Jenis tugas:** Aturan asosiasi

## Kelompok

| Keterangan | Isi |
|---|---|
| Nomor / nama kelompok | engcall |
| Kelas | C |
| Ketua | Siti Melka Rehngenana - 2401020132 |
| Anggota 2 | Munfarida - 2401020166 |
| Anggota 3 | Fitri Arfiana - 2401020135 |
| Anggota 4 | Atsilah Halimatus Sa'diyah - 2401020142 |

## Deskripsi Singkat

Proyek ini mencari aturan asosiasi antarproduk pada transaksi sebuah toko roti
dengan Apriori, lalu menguji apakah aturan yang ditemukan pada periode awal tetap
stabil pada periode berikutnya (perubahan support, confidence, dan lift). FP-Growth
dipakai sebagai pembanding hasil aturan dan waktu eksekusi.

Rumusan masalah:

1. Aturan asosiasi apa yang terbentuk dari transaksi periode awal?
2. Seberapa stabil aturan tersebut pada periode berikutnya?
3. Bagaimana perbandingan hasil dan waktu eksekusi Apriori dan FP-Growth?

## Dataset

| Keterangan | Isi |
|---|---|
| Nama | Bakery Sales (versi revised), berkas `bakery_sales_revised.csv` |
| Sumber | https://www.kaggle.com/datasets/akashdeepkuila/bakery |
| Lisensi | CC0 Public Domain |
| Tanggal akses | Rabu, 02 Desember 2026 |
| Ukuran | 20.507 baris, 5 fitur, 9.465 transaksi unik, 94 item |
| Rentang waktu | 30 Oktober 2016 sampai 9 April 2017 |

Dataset tidak memuat identitas pribadi. Berkas mentah ada di folder `data/raw/` dan hasil pembersihan ada di `data/processed/`.

### Data dictionary

| Fitur | Deskripsi |
|---|---|
| `Transaction` | Nomor identitas transaksi |
| `Item` | Nama produk yang dibeli dalam transaksi |
| `date_time` | Tanggal dan waktu transaksi (format bulan/hari/tahun jam:menit) |
| `period_day` | Kategori bagian hari saat transaksi terjadi |
| `weekday_weekend` | Penanda hari kerja atau akhir pekan |

## Struktur Repositori
```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── aplikasi/
│   ├── app.py                              # Aplikasi interaktif Streamlit
│   ├── .streamlit/                         # Konfigurasi tema tampilan
│   └── assets/                             # Ikon dan aset antarmuka aplikasi
├── data/
│   ├── raw/                                # Dataset mentah (bakery_sales_revised.csv)
│   └── processed/                          # Dataset bersih & pembagian periode (Periode 1, Periode 2, Split 70:30)
├── notebooks/
│   ├── eda/
│   │   └── 01_eda.ipynb                    # Eksplorasi data dan pembuatan grafik visualisasi
│   ├── preprocessing/
│   │   ├── prapemrosesan_bakery_sales.ows  # Workflow Orange Data Mining
│   │   ├── script_hapus_duplikat.py        # Skrip pembersihan duplikat & transaksi 1-item
│   │   └── catatan_keputusan_preprocessing.md
│   └── modeling/
│       ├── apriori_fpgrowth_pjbl.py        # Pemodelan Apriori, FP-Growth, dan uji stabilitas
│       └── cek_memori.py                   # Pengujian waktu eksekusi dan memori puncak
├── figures/
│   ├── eda/                                # Grafik hasil EDA
│   ├── preprocessing/                      # Dokumentasi tangkapan layar preprocessing
│   └── modeling/                           # Grafik perbandingan komputasi & evaluasi
└── reports/                                # Proposal, laporan akhir, dan lampiran
```
---
## Cara Menjalankan

Disarankan menggunakan **Python 3.10** atau versi lebih baru.

1. Clone repositori dan masuk ke foldernya:

   ```bash
   git clone https://github.com/aklemitis/Bakery-assosiation-rule-kelompok-engcall
   cd Bakery-assosiation-rule-kelompok-engcall
   ```

2. (Opsional) Buat virtual environment:

   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate
   ```

3. Pasang dependensi:

   ```bash
   pip install -r requirements.txt
   ```

4. Jalankan tahapan analisis **secara berurutan**:

   - **Eksplorasi Data (EDA):**
     ```bash
     jupyter notebook notebooks/eda/01_eda.ipynb
     ```

   - **Pra-pemrosesan Data:**
     Buka berkas `notebooks/preprocessing/prapemrosesan_bakery_sales.ows` menggunakan **Orange Data Mining** (yang memuat widget *Python Script* dari `script_hapus_duplikat.py`) untuk menghasilkan dataset bersih di `data/processed/`.

   - **Pemodelan, Evaluasi Stabilitas, & Pengujian Komputasi:**
     ```bash
     python notebooks/modeling/apriori_fpgrowth_pjbl.py
     python notebooks/modeling/cek_memori.py
     ```

   Seluruh proses memakai `random_state=42` agar hasil dapat direproduksi.

5. Jalankan aplikasi Streamlit:

   ```bash
   streamlit run aplikasi/app.py
   ```

## Alur Pengerjaan

1. Eksplorasi data (EDA)
2. Pra-pemrosesan: pembersihan item, penanganan duplikat, transaksi satu item, format biner
3. Pembagian periode: Periode 1 untuk mencari aturan dan menyetel parameter, Periode 2 hanya untuk menguji kestabilan
4. Pemodelan: Apriori (utama) dan FP-Growth (pembanding)
5. Penyetelan parameter `min_support` dan `min_confidence` hanya pada Periode 1
6. Evaluasi: support, confidence, lift, serta metrik kestabilan antarperiode dan waktu eksekusi

## Pembagian Tugas

| Anggota | Tugas |
| :--- | :--- |
| 1 (Ketua) | EDA dan visualisasi, repositori dan dokumentasi, koordinasi dengan dosen, Bab Pendahuluan dan Bab Deskripsi dan EDA, lampiran pernyataan AI, pengumpulan |
| 2 | Pra-pemrosesan, pembagian periode, data dictionary, Bab Metodologi, kesimpulan dan saran, daftar pustaka, penyatuan laporan |
| 3 | Implementasi Apriori dan FP-Growth, penyetelan parameter, perbandingan waktu, landasan teori dan hasil Apriori dan FP-Growth |
| 4 | Perhitungan kestabilan aturan, aplikasi Streamlit, hasil dan pembahasan stabilitas, slide presentasi |

## Alur Kerja Git

- `main` hanya berisi hasil yang sudah digabung dan dicek ketua.
- Setiap anggota bekerja di branch sendiri (contoh: `nama/tugas`) dan menggabungkannya lewat Pull Request.
- Setiap anggota melakukan commit atas akun GitHub masing-masing.

## Penggunaan AI

Penggunaan AI Generatif dalam proyek ini dideklarasikan pada Lembar Pernyataan Penggunaan AI yang dilampirkan di laporan.