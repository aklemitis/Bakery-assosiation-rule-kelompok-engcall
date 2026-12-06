# %% [markdown]
# # EDA - Bakery Sales (versi revised)
# Tahap 2 PjBL ML: eksplorasi data. Setiap sel punya pertanyaan interpretasi
# yang harus DIJAWAB sendiri dengan kata-kata kelompok di laporan (Bab 3).

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

DATA_PATH = Path("data/bakery_sales_revised.csv")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

# %% [markdown]
# ## 1. Muat data dan lihat struktur

# %%
df = pd.read_csv(DATA_PATH)
df["date_time"] = pd.to_datetime(df["date_time"], format="%m/%d/%Y %H:%M")

print("Ukuran (baris, kolom):", df.shape)
print("\nTipe data:\n", df.dtypes)
print("\n5 baris pertama:\n", df.head())
print("\nTransaksi unik:", df["Transaction"].nunique())
print("Item unik:", df["Item"].nunique())
print("Rentang waktu:", df["date_time"].min(), "->", df["date_time"].max())

# Pertanyaan: apakah ukuran data memenuhi syarat dosen (>= 500 transaksi)?

# %% [markdown]
# ## 2. Kualitas data: data hilang dan duplikat

# %%
print("Data hilang per kolom:\n", df.isna().sum())
print("\nBaris duplikat persis:", df.duplicated().sum())
dup_item = df.duplicated(["Transaction", "Item"]).sum()
print("Baris item berulang dalam transaksi yang sama:", dup_item)

# Pertanyaan: kenapa item berulang tidak dihapus dari data mentah, tapi
# harus ditangani saat mengubah ke format biner? (hint: apa yang dihitung support?)

# %% [markdown]
# ## 3. Distribusi item

# %%
n_trx = df["Transaction"].nunique()
# Hitung jumlah TRANSAKSI yang memuat tiap item (bukan jumlah baris),
# karena support dihitung per transaksi.
item_trx = df.groupby("Item")["Transaction"].nunique().sort_values(ascending=False)
item_support = item_trx / n_trx

print("10 item teratas (jumlah transaksi dan support):")
print(pd.DataFrame({"transaksi": item_trx, "support": item_support.round(4)}).head(10))
print("\nItem dengan support < 1%:", (item_support < 0.01).sum(), "dari", len(item_support))

# Cek item yang kemungkinan bukan produk roti (tinjau manual daftar ini!)
print("\nSemua nama item (tinjau manual untuk entri non-produk):")
print(sorted(df["Item"].unique()))

fig, ax = plt.subplots(figsize=(8, 5))
item_trx.head(10).sort_values().plot.barh(ax=ax)
ax.set_title("10 item paling sering muncul (jumlah transaksi)")
ax.set_xlabel("Jumlah transaksi")
fig.tight_layout()
fig.savefig(FIG_DIR / "top10_item.png", dpi=150)

# Pertanyaan: apa artinya distribusi yang sangat timpang (sedikit item
# dominan, banyak item jarang) untuk pemilihan min_support?

# %% [markdown]
# ## 4. Ukuran keranjang (jumlah item unik per transaksi)

# %%
basket = df.groupby("Transaction")["Item"].nunique()
print(basket.describe())
print("\nTransaksi 1 item:", (basket == 1).sum(), f"({(basket == 1).mean():.1%})")
print("Transaksi >= 2 item:", (basket >= 2).sum())

fig, ax = plt.subplots(figsize=(8, 4))
basket.value_counts().sort_index().plot.bar(ax=ax)
ax.set_title("Distribusi ukuran keranjang (item unik per transaksi)")
ax.set_xlabel("Jumlah item unik")
ax.set_ylabel("Jumlah transaksi")
fig.tight_layout()
fig.savefig(FIG_DIR / "ukuran_keranjang.png", dpi=150)

# Pertanyaan: kenapa transaksi 1 item tidak berguna untuk aturan asosiasi?
# Berapa transaksi yang tersisa jika dibuang? Apakah masih jauh di atas 500?

# %% [markdown]
# ## 5. Pola waktu

# %%
trx_time = df.groupby("Transaction").agg(
    waktu=("date_time", "first"),
    period_day=("period_day", "first"),
    weekday_weekend=("weekday_weekend", "first"),
)

per_bulan = trx_time.groupby(trx_time["waktu"].dt.to_period("M")).size()
print("Transaksi per bulan:\n", per_bulan)
print("\nPer bagian hari:\n", trx_time["period_day"].value_counts())
print("\nWeekday vs weekend:\n", trx_time["weekday_weekend"].value_counts())

fig, ax = plt.subplots(figsize=(8, 4))
per_bulan.plot.bar(ax=ax)
ax.set_title("Jumlah transaksi per bulan")
ax.set_xlabel("Bulan")
ax.set_ylabel("Jumlah transaksi")
fig.tight_layout()
fig.savefig(FIG_DIR / "transaksi_per_bulan.png", dpi=150)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
trx_time["period_day"].value_counts().plot.bar(ax=axes[0], title="Per bagian hari")
trx_time["weekday_weekend"].value_counts().plot.bar(ax=axes[1], title="Weekday vs weekend")
fig.tight_layout()
fig.savefig(FIG_DIR / "pola_waktu.png", dpi=150)

# Pertanyaan: bulan mana yang jumlah transaksinya paling sedikit dan kenapa
# (cek bulan pertama dan terakhir)? Bagaimana ini mempengaruhi pembagian
# Periode 1 dan Periode 2 untuk analisis stabilitas?

# %% [markdown]
# ## 6. Catatan keputusan pra-pemrosesan (diisi anggota 1 dan 2)
# Tulis temuan di atas menjadi daftar keputusan beserta alasannya:
# - item non-produk apa yang dibuang?
# - item berulang dalam transaksi diapakan?
# - transaksi 1 item diapakan?
# - bagaimana pembagian Periode 1 dan Periode 2?
