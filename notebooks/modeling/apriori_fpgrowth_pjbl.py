"""
PjBL Machine Learning - Aturan Asosiasi pada Data Transaksi Toko Roti
=====================================================================
Kelompok Engcall | Bagian: Apriori, tuning FP-Growth, perbandingan waktu

Isi skrip (berurutan):
  1. Memuat data hasil pra-pemrosesan Orange -> matriks basket biner (kronologis)
  2. Apriori dari nol (from scratch) + pembentukan aturan dari nol
  3. Wrapper Apriori & FP-Growth (mlxtend) + pembentukan aturan
  4. Uji kebenaran: scratch == mlxtend Apriori == mlxtend FP-Growth
  5. Grid search hiperparameter (min_support x min_confidence, lift > 1)
     memakai FP-Growth, divalidasi temporal DI DALAM data latih (tanpa leakage)
  6. Aturan final (Apriori & FP-Growth) pada parameter terpilih
  7. Benchmark waktu eksekusi & memori vs min_support, plus uji skalabilitas
  8. Simpan tabel (CSV) dan gambar (PNG)

Cara menjalankan:
    pip install -r requirements.txt
    python apriori_fpgrowth_pjbl.py --data prapemrosesan --out hasil

Catatan reproduksibilitas: Apriori dan FP-Growth bersifat deterministik
(tidak ada komponen acak), jadi hasil aturan selalu sama. Hanya waktu
eksekusi yang bervariasi antarmesin, sehingga diukur berulang kali.
"""
from __future__ import annotations

import argparse
import gc
import math
import platform
import statistics
import time
import tracemalloc
from collections import Counter
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # backend tanpa layar, aman dijalankan di server/terminal
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401  (formatter sumbu)
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

# ----------------------------------------------------------------------
# KONFIGURASI (sesuai Tabel 4.3 laporan; jangan diubah setelah melihat
# hasil Periode 2 agar tidak terjadi kebocoran keputusan)
# ----------------------------------------------------------------------
SCHEMES = {  # skema utama + skema robustness check 70:30
    "periode1": "periode1_clean.csv",
    "split70": "split70_clean.csv",
}
GRID_SUPPORT = [0.005, 0.01, 0.02, 0.03]
GRID_CONFIDENCE = [0.2, 0.3, 0.4, 0.5]
MIN_LIFT = 1.0  # aturan dipertahankan jika lift > 1 (hubungan positif)

# Kriteria pemilihan parameter (ditetapkan SEBELUM melihat Periode 2):
#   (a) jumlah aturan antara 10 dan 40 -> cukup untuk dievaluasi, masih terbaca
#   (b) pilih retensi validasi-internal tertinggi; seri -> support lebih besar,
#       lalu confidence lebih besar (lebih kokoh secara statistik)
MIN_RULES, MAX_RULES = 10, 40

# Rentang support untuk benchmark waktu (diperluas ke nilai kecil agar
# perbedaan algoritma terlihat; ini bukan grid tuning)
BENCH_SUPPORT = [0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.03]
N_REPEAT, N_REPEAT_SCRATCH, N_WARMUP = 30, 10, 3
SCALE_FACTORS = [1, 2, 4, 8, 16]
SCALE_SUPPORT = 0.005

Itemset = frozenset
RuleKey = tuple  # (frozenset antecedent, frozenset consequent)


# ======================================================================
# 1. DATA
# ======================================================================
def load_basket(csv_path: Path) -> pd.DataFrame:
    """Baca CSV hasil Orange -> matriks biner (baris=transaksi, kolom=item).

    Baris diurutkan kronologis menurut waktu transaksi pertama agar bisa
    dipotong berdasarkan waktu (bukan acak) tanpa data leakage.
    """
    df = pd.read_csv(csv_path, parse_dates=["date_time"])
    df["Item"] = df["Item"].str.strip()
    df = df.drop_duplicates(["Transaction", "Item"])  # jaga-jaga: biner murni
    urutan = df.groupby("Transaction")["date_time"].min().sort_values(kind="stable")
    basket = pd.crosstab(df["Transaction"], df["Item"]).gt(0)
    basket = basket.loc[urutan.index]
    assert basket.sum(axis=1).min() >= 2, "ada transaksi satu item (harusnya sudah dibuang)"
    return basket


# ======================================================================
# 2. APRIORI DARI NOL
# ======================================================================
def apriori_scratch(basket: pd.DataFrame, min_support: float) -> dict[Itemset, float]:
    """Apriori murni: join -> prune -> hitung support -> ulangi.

    Kompleksitas per level k: O(N * C(L, k)) dengan L = panjang keranjang
    (maks. 10 pada data ini), jauh lebih murah dari O(N * |C_k|) karena kita
    hanya menghitung k-subset yang ada di setiap transaksi.
    """
    n = len(basket)
    kolom = basket.columns.to_numpy()
    # setiap transaksi = tuple item terurut (urutan leksikografis konsisten)
    transaksi = [tuple(sorted(kolom[baris])) for baris in basket.to_numpy()]

    # --- Level 1: hitung item tunggal
    hitung = Counter(item for t in transaksi for item in t)
    frequent = {(i,): c for i, c in hitung.items() if c / n >= min_support}
    hasil: dict[Itemset, float] = {Itemset(k): c / n for k, c in frequent.items()}

    k = 2
    while frequent:
        sebelumnya = sorted(frequent)  # L_{k-1}, terurut -> join efisien
        himpunan_prev = set(sebelumnya)

        # --- Join: gabung dua itemset yang berbagi k-2 item awal
        kandidat = []
        for i, a in enumerate(sebelumnya):
            for b in sebelumnya[i + 1:]:
                if a[:-1] != b[:-1]:
                    break  # terurut: setelah prefix beda, tidak ada pasangan lagi
                c = a + (b[-1],)
                # --- Prune (sifat antimonoton): semua subset ukuran k-1 harus sering
                if all(sub in himpunan_prev for sub in combinations(c, k - 1)):
                    kandidat.append(c)

        # --- Hitung support kandidat lewat satu kali pindai data
        cacah = dict.fromkeys(kandidat, 0)
        for t in transaksi:
            if len(t) < k:
                continue
            for sub in combinations(t, k):
                if sub in cacah:
                    cacah[sub] += 1

        frequent = {c: v for c, v in cacah.items() if v / n >= min_support}
        hasil.update({Itemset(c): v / n for c, v in frequent.items()})
        k += 1
    return hasil


def rules_scratch(supports: dict[Itemset, float], min_conf: float, min_lift: float = MIN_LIFT) -> pd.DataFrame:
    """Bentuk aturan X -> Y dari frequent itemset (tanpa pustaka)."""
    baris = []
    for itemset, sup in supports.items():
        if len(itemset) < 2:
            continue
        for r in range(1, len(itemset)):
            for ante in combinations(sorted(itemset), r):
                ante = Itemset(ante)
                cons = itemset - ante
                conf = sup / supports[ante]  # semua subset pasti ada (antimonoton)
                lift = conf / supports[cons]
                if conf >= min_conf and lift > min_lift:
                    baris.append({"antecedents": ante, "consequents": cons, "support": sup,
                                  "confidence": conf, "lift": lift})
    return pd.DataFrame(baris, columns=["antecedents", "consequents", "support", "confidence", "lift"])


# ======================================================================
# 3. WRAPPER PUSTAKA (mlxtend)
# ======================================================================
def mine_itemsets(basket: pd.DataFrame, algo: str, min_support: float) -> pd.DataFrame:
    fungsi = {"apriori": apriori, "fpgrowth": fpgrowth}[algo]
    return fungsi(basket, min_support=min_support, use_colnames=True)


def make_rules(fi: pd.DataFrame, n_trx: int, min_conf: float, min_lift: float = MIN_LIFT) -> pd.DataFrame:
    """Frequent itemset -> aturan (confidence >= min_conf dan lift > min_lift)."""
    kosong = pd.DataFrame(columns=["antecedents", "consequents", "antecedent support",
                                   "consequent support", "support", "confidence", "lift",
                                   "leverage", "conviction"])
    if fi.empty or fi["itemsets"].map(len).max() < 2:
        return kosong
    r = association_rules(fi, num_itemsets=n_trx, metric="confidence", min_threshold=min_conf)
    r = r[r["lift"] > min_lift]
    return r[kosong.columns].reset_index(drop=True)


def rule_keys(rules: pd.DataFrame) -> set[RuleKey]:
    return {(Itemset(a), Itemset(c)) for a, c in zip(rules["antecedents"], rules["consequents"])}


def fmt(itemset) -> str:
    return " + ".join(sorted(itemset))


# ======================================================================
# 4. UJI KEBENARAN IMPLEMENTASI
# ======================================================================
def verify_equivalence(basket: pd.DataFrame, supports: list[float], confs: list[float]) -> pd.DataFrame:
    """Bandingkan scratch vs mlxtend Apriori vs mlxtend FP-Growth."""
    n, baris = len(basket), []
    for s in supports:
        sc = apriori_scratch(basket, s)
        ap = mine_itemsets(basket, "apriori", s)
        fp = mine_itemsets(basket, "fpgrowth", s)
        d_ap = {Itemset(i): v for i, v in zip(ap["itemsets"], ap["support"])}
        d_fp = {Itemset(i): v for i, v in zip(fp["itemsets"], fp["support"])}
        sama_itemset = set(sc) == set(d_ap) == set(d_fp)
        sama_support = sama_itemset and all(
            math.isclose(sc[k], d_ap[k], abs_tol=1e-12) and math.isclose(d_ap[k], d_fp[k], abs_tol=1e-12)
            for k in sc)
        for c in confs:
            r_sc, r_ap, r_fp = rules_scratch(sc, c), make_rules(ap, n, c), make_rules(fp, n, c)
            sama_aturan = rule_keys(r_sc) == rule_keys(r_ap) == rule_keys(r_fp)
            baris.append({"min_support": s, "min_confidence": c, "n_frequent_itemset": len(sc),
                          "n_aturan": len(r_ap), "itemset_identik": sama_itemset,
                          "support_identik": sama_support, "aturan_identik": sama_aturan})
    return pd.DataFrame(baris)


# ======================================================================
# 5. GRID SEARCH (FP-GROWTH) + VALIDASI TEMPORAL INTERNAL
# ======================================================================
def grid_search(basket: pd.DataFrame) -> pd.DataFrame:
    """Grid search min_support x min_confidence.

    Efisiensi: frequent itemset hanya ditambang SEKALI per min_support
    (confidence hanyalah filter di tahap aturan) -> 4 penambangan, bukan 16.

    Stabilitas internal: data latih dipotong kronologis jadi paruh A (awal)
    dan paruh B (akhir). Retensi = |aturan(A) irisan aturan(B)| / |aturan(A)|.
    Periode 2 TIDAK disentuh sama sekali.
    """
    n = len(basket)
    tengah = n // 2
    bagian = {"all": basket, "A": basket.iloc[:tengah], "B": basket.iloc[tengah:]}
    baris = []
    for s in GRID_SUPPORT:
        fi = {k: mine_itemsets(v, "fpgrowth", s) for k, v in bagian.items()}
        for c in GRID_CONFIDENCE:
            r = {k: make_rules(fi[k], len(bagian[k]), c) for k in bagian}
            ka, kb = rule_keys(r["A"]), rule_keys(r["B"])
            baris.append({
                "min_support": s, "min_confidence": c,
                "min_count_transaksi": math.ceil(s * n - 1e-9),
                "n_frequent_itemset": len(fi["all"]),
                "n_aturan": len(r["all"]),
                "rata2_confidence": r["all"]["confidence"].mean() if len(r["all"]) else np.nan,
                "rata2_lift": r["all"]["lift"].mean() if len(r["all"]) else np.nan,
                "maks_lift": r["all"]["lift"].max() if len(r["all"]) else np.nan,
                "n_aturan_A": len(ka), "n_aturan_B": len(kb),
                "retensi_internal": len(ka & kb) / len(ka) if ka else np.nan,
            })
    return pd.DataFrame(baris)


def select_best(grid: pd.DataFrame) -> pd.Series:
    layak = grid[grid["n_aturan"].between(MIN_RULES, MAX_RULES)]
    if layak.empty:  # cadangan: ambil yang jumlah aturannya terdekat dengan batas bawah
        layak = grid.iloc[[(grid["n_aturan"] - MIN_RULES).abs().argmin()]]
    return layak.sort_values(["retensi_internal", "min_support", "min_confidence"],
                             ascending=False).iloc[0]


# ======================================================================
# 7. BENCHMARK WAKTU & MEMORI
# ======================================================================
def _timed(fn, *args) -> float:
    gc.collect()
    gc.disable()  # seperti timeit: hindari jeda GC di tengah pengukuran
    try:
        t0 = time.perf_counter()
        fn(*args)
        return time.perf_counter() - t0
    finally:
        gc.enable()


def _peak_mem_kib(fn, *args) -> float:
    gc.collect()
    tracemalloc.start()
    try:
        fn(*args)
        return tracemalloc.get_traced_memory()[1] / 1024
    finally:
        tracemalloc.stop()


def benchmark_time_memory(basket: pd.DataFrame) -> pd.DataFrame:
    fungsi = {
        "Apriori (mlxtend)": lambda s: apriori(basket, min_support=s, use_colnames=True),
        "FP-Growth (mlxtend)": lambda s: fpgrowth(basket, min_support=s, use_colnames=True),
        "Apriori (scratch)": lambda s: apriori_scratch(basket, s),
    }
    baris = []
    for s in BENCH_SUPPORT:
        waktu = {k: [] for k in fungsi}
        for k, f in fungsi.items():  # pemanasan (cache, import malas, dsb.)
            for _ in range(N_WARMUP):
                f(s)
        for rep in range(N_REPEAT):
            urutan = list(fungsi)
            if rep % 2:  # balik urutan tiap ulangan -> kurangi bias urutan
                urutan.reverse()
            for k in urutan:
                if k == "Apriori (scratch)" and rep >= N_REPEAT_SCRATCH:
                    continue
                waktu[k].append(_timed(fungsi[k], s))
        for k, f in fungsi.items():
            t = waktu[k]
            mem = statistics.median(_peak_mem_kib(f, s) for _ in range(3))
            baris.append({"min_support": s, "algoritma": k, "n_ulangan": len(t),
                          "rata2_detik": statistics.mean(t), "std_detik": statistics.stdev(t),
                          "median_detik": statistics.median(t), "memori_puncak_KiB": mem})
        print(f"  benchmark min_support={s} selesai")
    return pd.DataFrame(baris)


def benchmark_scaling(basket: pd.DataFrame) -> pd.DataFrame:
    """Uji skalabilitas pada data SINTETIS: keranjang diduplikasi m kali.

    Support relatif tidak berubah (itemset identik); yang berubah hanya N.
    Jadi eksperimen ini mengisolasi pengaruh jumlah transaksi terhadap waktu.
    """
    baris = []
    for m in SCALE_FACTORS:
        besar = pd.concat([basket] * m, ignore_index=True)
        for nama, algo in [("Apriori (mlxtend)", apriori), ("FP-Growth (mlxtend)", fpgrowth)]:
            f = lambda: algo(besar, min_support=SCALE_SUPPORT, use_colnames=True)
            f()  # pemanasan
            t = [_timed(f) for _ in range(10)]
            baris.append({"faktor": m, "n_transaksi": len(besar), "algoritma": nama,
                          "rata2_detik": statistics.mean(t), "std_detik": statistics.stdev(t)})
    return pd.DataFrame(baris)


# ======================================================================
# 8. GAMBAR
# ======================================================================
def _heatmap(ax, data: pd.DataFrame, title: str, fmt_str: str, cmap: str):
    im = ax.imshow(data.values, cmap=cmap, aspect="auto")
    ax.set_xticks(range(data.shape[1]), [str(c) for c in data.columns])
    ax.set_yticks(range(data.shape[0]), [str(i) for i in data.index])
    ax.set_xlabel("min_confidence")
    ax.set_ylabel("min_support")
    ax.set_title(title, fontsize=10)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data.values[i, j]
            gelap = not pd.isna(v) and (v - np.nanmin(data.values)) / (np.ptp(data.values[~np.isnan(data.values)]) or 1) > 0.55
            ax.text(j, i, "-" if pd.isna(v) else format(v, fmt_str), ha="center", va="center",
                    fontsize=9, color="white" if gelap else "black")
    return im


def plot_grid(grid: pd.DataFrame, terpilih: pd.Series, path: Path, judul: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    a = grid.pivot(index="min_support", columns="min_confidence", values="n_aturan")
    b = grid.pivot(index="min_support", columns="min_confidence", values="retensi_internal")
    _heatmap(axes[0], a, "Jumlah aturan (lift > 1)", ".0f", "Blues")
    _heatmap(axes[1], b, "Retensi internal (paruh A -> paruh B)", ".2f", "Greens")
    i = list(a.index).index(terpilih["min_support"])
    j = list(a.columns).index(terpilih["min_confidence"])
    for ax in axes:
        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="red", lw=2.5))
    fig.suptitle(f"Grid search skema {judul} (kotak merah = parameter terpilih)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_time_memory(bench: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for nama, g in bench.groupby("algoritma"):
        axes[0].errorbar(g["min_support"], g["rata2_detik"] * 1000, yerr=g["std_detik"] * 1000,
                         marker="o", capsize=3, label=nama)
        axes[1].plot(g["min_support"], g["memori_puncak_KiB"], marker="o", label=nama)
    for ax, yl, jd in [(axes[0], "Waktu eksekusi (milidetik, skala log)", "Waktu vs min_support"),
                       (axes[1], "Memori puncak (KiB, skala log)", "Memori vs min_support")]:
        ax.set_xscale("log"), ax.set_yscale("log")
        ax.set_xlabel("min_support (skala log)"), ax.set_ylabel(yl), ax.set_title(jd)
        ax.grid(True, which="both", alpha=.3), ax.legend(fontsize=8)
        ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.yaxis.set_minor_formatter(matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_scaling(sc: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for nama, g in sc.groupby("algoritma"):
        ax.errorbar(g["n_transaksi"], g["rata2_detik"] * 1000, yerr=g["std_detik"] * 1000,
                    marker="o", capsize=3, label=nama)
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("Jumlah transaksi (data diduplikasi, skala log)")
    ax.set_ylabel("Waktu eksekusi (milidetik, skala log)")
    ax.set_title(f"Skalabilitas pada min_support = {SCALE_SUPPORT}\n(data sintetis: keranjang diduplikasi)", fontsize=10)
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.grid(True, which="both", alpha=.3), ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_top_rules(rules: pd.DataFrame, path: Path, judul: str) -> None:
    r = rules.sort_values("lift").copy()
    label = [f"{fmt(a)} -> {fmt(c)}" for a, c in zip(r["antecedents"], r["consequents"])]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(r) + 1.2))
    ax.barh(label, r["lift"], color="#3b7dd8")
    ax.axvline(1, color="red", ls="--", lw=1)
    for y, (l, s, c) in enumerate(zip(r["lift"], r["support"], r["confidence"])):
        ax.text(l + .02, y, f"lift {l:.2f} | sup {s:.3f} | conf {c:.2f}", va="center", fontsize=7)
    ax.set_xlabel("Lift (garis merah = 1, tanpa hubungan)")
    ax.set_title(f"Aturan terpilih {judul}", fontsize=10)
    ax.set_xlim(0, r["lift"].max() * 1.45)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ======================================================================
# MAIN
# ======================================================================
def run_scheme(nama: str, csv_name: str, data_dir: Path, out_dir: Path, do_benchmark: bool) -> dict:
    print(f"\n{'=' * 70}\nSKEMA: {nama}  ({csv_name})\n{'=' * 70}")
    out = out_dir / nama
    out.mkdir(parents=True, exist_ok=True)
    basket = load_basket(data_dir / csv_name)
    n = len(basket)
    print(f"Transaksi: {n} | Item unik: {basket.shape[1]} | "
          f"Rata-rata ukuran keranjang: {basket.sum(axis=1).mean():.3f}")

    # --- Grid search + pemilihan
    grid = grid_search(basket)
    terpilih = select_best(grid)
    grid.to_csv(out / "grid_search.csv", index=False)
    print("\nHASIL GRID SEARCH:\n", grid.round(3).to_string(index=False))
    s_best, c_best = float(terpilih["min_support"]), float(terpilih["min_confidence"])
    print(f"\n>>> PARAMETER TERPILIH: min_support={s_best}, min_confidence={c_best}, lift>{MIN_LIFT} "
          f"({int(terpilih['n_aturan'])} aturan, retensi internal {terpilih['retensi_internal']:.2f})")
    plot_grid(grid, terpilih, out / "fig_grid_search.png", nama)

    # --- Uji kebenaran pada seluruh grid
    ver = verify_equivalence(basket, GRID_SUPPORT, GRID_CONFIDENCE)
    ver.to_csv(out / "verifikasi_kebenaran.csv", index=False)
    print("\nUJI KEBENARAN (scratch = Apriori = FP-Growth):",
          "SEMUA IDENTIK" if ver[["itemset_identik", "support_identik", "aturan_identik"]].all().all()
          else "ADA PERBEDAAN!")

    # --- Aturan final: Apriori & FP-Growth pada parameter terpilih
    hasil = {}
    for algo in ["apriori", "fpgrowth"]:
        fi = mine_itemsets(basket, algo, s_best)
        rules = make_rules(fi, n, c_best).sort_values(["lift", "confidence"], ascending=False)
        hasil[algo] = (fi, rules)
        fi_out = fi.assign(itemsets=fi["itemsets"].map(fmt), ukuran=fi["itemsets"].map(len))
        fi_out.sort_values(["ukuran", "support"], ascending=[True, False]).to_csv(
            out / f"frequent_itemsets_{algo}.csv", index=False)
        r_out = rules.assign(antecedents=rules["antecedents"].map(fmt), consequents=rules["consequents"].map(fmt))
        r_out.to_csv(out / f"aturan_{algo}.csv", index=False)
    sama = rule_keys(hasil["apriori"][1]) == rule_keys(hasil["fpgrowth"][1])
    print(f"Aturan final identik (Apriori vs FP-Growth): {sama}")
    print("\nATURAN FINAL (urut lift):\n",
          hasil["fpgrowth"][1].assign(
              antecedents=lambda d: d["antecedents"].map(fmt),
              consequents=lambda d: d["consequents"].map(fmt))[
              ["antecedents", "consequents", "support", "confidence", "lift"]].round(4).to_string(index=False))
    plot_top_rules(hasil["fpgrowth"][1], out / "fig_aturan_terpilih.png", f"({nama})")

    # --- Benchmark (hanya skema utama)
    if do_benchmark:
        print("\nBENCHMARK WAKTU & MEMORI ...")
        bench = benchmark_time_memory(basket)
        bench.to_csv(out / "benchmark_waktu_memori.csv", index=False)
        piv = bench.pivot(index="min_support", columns="algoritma", values="rata2_detik")
        piv["rasio_Apriori/FPGrowth"] = piv["Apriori (mlxtend)"] / piv["FP-Growth (mlxtend)"]
        print((piv * 1000).round(3).assign(**{"rasio_Apriori/FPGrowth": piv["rasio_Apriori/FPGrowth"].round(2)})
              .to_string(), "\n(satuan: milidetik)")
        plot_time_memory(bench, out / "fig_waktu_memori.png")
        sc = benchmark_scaling(basket)
        sc.to_csv(out / "benchmark_skalabilitas.csv", index=False)
        print("\nSKALABILITAS (data sintetis):\n", sc.round(4).to_string(index=False))
        plot_scaling(sc, out / "fig_skalabilitas.png")
    return {"skema": nama, "n_transaksi": n, "min_support": s_best, "min_confidence": c_best,
            "n_aturan": int(terpilih["n_aturan"]), "retensi_internal": terpilih["retensi_internal"]}


def main() -> None:
    # Otomatis mendeteksi folder data di GitHub, Google Colab, dan Lokal
    if Path("../../data/processed/periode1_clean.csv").exists():
        default_data = "../../data/processed"
    elif Path("data/processed/periode1_clean.csv").exists():
        default_data = "data/processed"
    elif Path("prapemrosesan/periode1_clean.csv").exists():
        default_data = "prapemrosesan"
    else:
        default_data = "."

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=default_data, help="folder berisi CSV hasil pra-pemrosesan")
    ap.add_argument("--out", default="hasil", help="folder keluaran")
    args, _ = ap.parse_known_args()
    data_dir, out_dir = Path(args.data), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    import mlxtend
    print(f"Python {platform.python_version()} | pandas {pd.__version__} | numpy {np.__version__} | "
          f"mlxtend {mlxtend.__version__} | {platform.platform()}")

    ringkas = [run_scheme(nama, f, data_dir, out_dir, do_benchmark=(nama == "periode1"))
               for nama, f in SCHEMES.items()]
    pd.DataFrame(ringkas).to_csv(out_dir / "ringkasan_parameter_terpilih.csv", index=False)
    print("\nRINGKASAN PARAMETER TERPILIH:\n", pd.DataFrame(ringkas).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
