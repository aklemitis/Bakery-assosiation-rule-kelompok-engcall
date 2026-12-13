# Data Dictionary — Proyek PjBL Machine Learning (Kelompok Engcall)

## 1. Dataset Mentah (`bakery_sales_revised.csv`)
- **Sumber:** Kaggle — Bakery Sales (Revised Version)
- **Lisensi:** CC0: Public Domain
- **Jumlah Baris:** 20.507 baris (9.465 transaksi unik, 94 item unik)
- **Rentang Waktu:** 30 Oktober 2016 – 9 April 2017

| Nama Kolom | Tipe Data | Deskripsi | Contoh Nilai / Rentang | Keterangan Pra-pemrosesan |
| :--- | :--- | :--- | :--- | :--- |
| `Transaction` | Integer (`int64`) | Nomor identitas unik untuk setiap transaksi pembelian pelanggan. | `1`, `2`, `9684` | Digunakan untuk mengelompokkan item per keranjang belanja. Transaksi dengan hanya 1 item unik dibuang. |
| `Item` | String (`object`) | Nama produk roti, minuman, atau suvenir yang dibeli dalam transaksi. | `Coffee`, `Bread`, `Medialuna`, `Tea` | Spasi berlebih dihapus (`strip()`), entri `Adjustment` dibuang, dan pasangan duplikat `(Transaction, Item)` disatukan. |
| `date_time` | Datetime (`datetime64`) | Tanggal dan waktu terjadinya transaksi (format awal teks `MM/DD/YYYY HH:MM`). | `2016-10-30 09:58:00` | Dikonversi ke tipe `datetime` asli untuk pengurutan kronologis dan pembagian periode waktu. |
| `period_day` | Categorical (`object`) | Kategori waktu dalam satu hari saat transaksi tercatat. | `morning`, `afternoon`, `evening`, `night` | Digunakan pada tahap Eksplorasi Data (EDA) untuk analisis pola waktu kunjungan. |
| `weekday_weekend` | Categorical (`object`) | Penanda apakah transaksi terjadi pada hari kerja atau akhir pekan. | `weekday`, `weekend` | Digunakan pada tahap Eksplorasi Data (EDA) untuk perbandingan volume transaksi harian. |

---

## 2. Dataset Hasil Pra-pemrosesan (`periode1_clean.csv`, `periode2_clean.csv`, `split70_clean.csv`, `split30_clean.csv`)
Dataset bersih berbentuk format *long/transactional* yang sudah disaring (hanya transaksi multi-item $\ge 2$ item unik, total 14.939 baris / 5.517 transaksi unik) sebelum ditransformasikan menjadi matriks basket biner (*one-hot encoding*) saat pemodelan.

| Nama File | Periode / Cakupan Waktu | Jumlah Baris | Transaksi Unik | Item Unik | Peran dalam Penelitian |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `periode1_clean.csv` | 30 Okt 2016 – 31 Des 2016 | 5.834 | 2.227 | 68 | Data latih utama (*rule mining* & *hyperparameter tuning*). |
| `periode2_clean.csv` | 3 Jan 2017 – 9 Apr 2017 | 9.105 | 3.290 | 67 | Data uji utama untuk mengevaluasi stabilitas aturan antarperiode. |
| `split70_clean.csv` | 30 Okt 2016 – 22 Feb 2017 | — | 3.862 | — | Data latih skema pembanding 70:30 (*robustness check*). |
| `split30_clean.csv` | 22 Feb 2017 – 9 Apr 2017 | — | 1.655 | — | Data uji skema pembanding 70:30 (*robustness check*). |