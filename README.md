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
