# Catatan Keputusan Pra-pemrosesan Data (Preprocessing)

Dokumen ini merangkum seluruh tahapan pembersihan, transformasi, dan pembagian dataset `bakery_sales_revised.csv` sebelum dilakukan penambangan aturan asosiasi (*association rule mining*) menggunakan Apriori dan FP-Growth.

---

## 1. Ringkasan Perubahan Jumlah Data

| Tahapan | Proses yang Dilakukan | Jumlah Baris | Transaksi Unik | Item Unik |
| :--- | :--- | :---: | :---: | :---: |
| **Data Mentah** | Dataset awal (`bakery_sales_revised.csv`) | 20.507 | 9.465 | 94 |
| **Pembersihan Non-Produk** | Menghapus entri `Adjustment` | 20.506 | 9.464 | 93 |
| **Pembersihan & Deduplikasi** | Menghapus spasi berlebih dan duplikat `(Transaction, Item)` | 18.886 | 9.464 | 93 |
| **Penyaringan Transaksi** | Menghapus transaksi yang hanya berisi 1 item | 14.939 | 5.517 | 92 |

---

## 2. Alasan Setiap Keputusan Pra-pemrosesan

### A. Penghapusan Entri Non-Produk (`Adjustment`)
* **Tindakan:** Menghapus 1 baris transaksi yang memiliki nama item `Adjustment` menggunakan widget *Select Rows* pada Orange Data Mining (`Item is not Adjustment`).
* **Alasan:** `Adjustment` merupakan catatan penyesuaian administrasi/kasir, bukan produk fisik yang dijual kepada pelanggan. Jika tidak dihapus, entri ini dapat mengganggu perhitungan frekuensi transaksi.
* **Catatan Item Suvenir:** Item non-makanan lain seperti *Tshirt* (21 transaksi), *Valentine's card* (13 transaksi), *Postcard* (10 transaksi), *Nomad bag* (8 transaksi), dan *Gift voucher* (1 transaksi) tetap dipertahankan karena merupakan produk fisik resmi toko dan frekuensinya sangat rendah (<0,25% transaksi) sehingga otomatis tersaring pada ambang *min_support*.

### B. Normalisasi Teks & Penghapusan Duplikasi Item per Transaksi
* **Tindakan:** Membersihkan spasi berlebih pada kolom `Item` (`.str.strip()`) dan menghapus 1.620 baris duplikat berdasarkan pasangan kolom `Transaction` dan `Item`.
* **Alasan:** Dataset tidak menyediakan kolom kuantitas pembelian. Kemunculan item yang sama dalam satu nomor transaksi menunjukkan pembelian lebih dari satu unit barang tersebut. Karena pemodelan aturan asosiasi menggunakan representasi keranjang biner (*ada* atau *tidak ada*), setiap item cukup dicatat satu kali per transaksi.

### C. Penghapusan Transaksi Satu Item (*Single-Item Transactions*)
* **Tindakan:** Menyaring dan membuang 3.947 transaksi (total 3.948 pada data mentah sebelum penghapusan `Adjustment`) yang hanya memuat satu jenis produk, menyisakan **5.517 transaksi multi-item**.
* **Alasan:** Aturan asosiasi ($X \rightarrow Y$) memerlukan keterkaitan antara minimal dua item berbeda dalam satu keranjang belanja. Transaksi tunggal tidak pernah dapat membentuk pasangan itemset maupun aturan asosiasi.

### D. Pembagian Periode Secara Kronologis (Mencegah *Data Leakage*)
* **Tindakan:** Mengonversi kolom `date_time` ke format *datetime* dan membagi data secara berurutan berdasarkan waktu (bukan pembagian acak), serta menerapkan aturan tanpa kebocoran data (*parameter tuning* hanya dilakukan pada data awal):
  1. **Skema Utama (Pergantian Tahun):**
     * **Periode 1 (`periode1_clean.csv`):** 30 Oktober 2016 – 31 Desember 2016 (5.834 baris; **2.227 transaksi multi-item**; 68 item unik) → digunakan untuk penambangan aturan awal dan penyetelan hiperparameter (*grid search*).
     * **Periode 2 (`periode2_clean.csv`):** 3 Januari 2017 – 9 April 2017 (9.105 baris; **3.290 transaksi multi-item**; 67 item unik) → digunakan khusus untuk menguji kestabilan aturan lintas periode. *(Catatan: tidak ada transaksi pada 1–2 Januari 2017).*
  2. **Skema Pembanding / *Robustness Check* (Split 70:30):**
     * **70% Awal (`split70_clean.csv`):** 30 Oktober 2016 – 22 Februari 2017 (**3.862 transaksi**).
     * **30% Akhir (`split30_clean.csv`):** 22 Februari 2017 – 9 April 2017 (**1.655 transaksi**).
* **Alasan:** Pembagian acak akan mencampur transaksi masa depan ke data pelatihan (*data leakage*) sehingga tidak mencerminkan kondisi nyata perubahan perilaku pelanggan dari waktu ke waktu.

### E. Transformasi Matriks Biner (*One-Hot Encoding*)
* **Tindakan:** Mengubah daftar transaksi bersih ke dalam format matriks biner (`True`/`False` atau `1`/`0`) menggunakan `TransactionEncoder` dari pustaka `mlxtend` pada tahap pemodelan.
* **Alasan:** Format matriks biner merupakan struktur masukan standar yang dibutuhkan oleh algoritma Apriori dan FP-Growth.