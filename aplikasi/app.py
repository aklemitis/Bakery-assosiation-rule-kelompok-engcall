import base64
import time
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd
import streamlit as st
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

# ======================================================================
# KONFIGURASI HALAMAN & IKON CROISSANT SUNGGUHAN
# ======================================================================
ICON_PATH = Path("croissant_icon.jpg")
WARN_PATH = Path("warning_icon.jpg")

st.set_page_config(
    page_title="Rekomendasi Paket Produk Toko Roti",
    page_icon=str(ICON_PATH) if ICON_PATH.exists() else "🥐",
    layout="wide",
)


def get_img_html(path: Path, size_px: int = 34, fallback: str = "") -> str:
    if path.exists():
        b64 = base64.b64encode(path.read_bytes()).decode()
        return (
            f'<img src="data:image/jpeg;base64,{b64}" '
            f'style="width:{size_px}px; height:{size_px}px; object-fit:contain; '
            f'vertical-align:middle; margin-right:8px; mix-blend-mode:multiply;" />'
        )
    return fallback


icon_judul = get_img_html(ICON_PATH, 52, "🥐 ")
icon_kartu = get_img_html(ICON_PATH, 34, "🥐 ")
icon_warn = get_img_html(WARN_PATH, 22, "⚠️ ")

# ======================================================================
# BRAND PALETTE BUNNY BUN (#f9edde, #c68c5c, #8f422c, #64190b) & FONT
# ======================================================================
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Baloo+Paaji+2:wght@700;800&family=Poppins:wght@400;500;600;700&display=swap');

    /* Latar utama & sidebar mengikuti color palette Bunny Bun */
    .stApp {{
        background-color: #f9edde;
        color: #64190b;
        font-family: 'Poppins', sans-serif !important;
    }}
    section[data-testid="stSidebar"] {{
        background-color: #ebd5bd;
        border-right: 2px solid #c68c5c;
    }}

    /* Perbesar tulisan dasar seluruh aplikasi */
    html, body, [class*="css"] {{
        font-size: 18px !important;
        color: #64190b;
        font-family: 'Poppins', sans-serif !important;
    }}

    /* HEADER SIMPEL TANPA GAMBAR LATAR (RATA TENGAH, FONT MEMBULAT) */
    .simple-bakery-header {{
        background-color: #f4e2cb;
        border-radius: 18px;
        padding: 32px 24px;
        margin-bottom: 28px;
        text-align: center;
        border: 1.5px solid #e2c7a7;
    }}
    .simple-bakery-header h1 {{
        font-family: 'Baloo Paaji 2', cursive, sans-serif !important;
        color: #522814 !important;
        margin: 0 !important;
        font-size: 3rem !important;
        font-weight: 800 !important;
        line-height: 1.15 !important;
        letter-spacing: -0.5px;
    }}
    .simple-bakery-header p {{
        color: #7A4B2E !important;
        margin: 10px auto 0 auto !important;
        font-size: 1.18rem !important;
        font-weight: 500;
    }}

    /* Perbesar subjudul */
    h2, .stSubheader {{
        font-family: 'Baloo Paaji 2', cursive, sans-serif !important;
        font-size: 1.95rem !important;
        color: #64190b !important;
        font-weight: 800 !important;
    }}

    p, label, .stMarkdown {{
        font-size: 1.18rem !important;
        line-height: 1.5 !important;
        color: #64190b;
    }}

    /* TOMBOL PILIHAN PRODUK BESAR */
    div.stButton > button {{
        width: 100% !important;
        min-height: 58px !important;
        border-radius: 14px !important;
        border: 2px solid #c68c5c !important;
        background-color: #FFFBF5 !important;
        color: #64190b !important;
        padding: 10px 14px !important;
        box-shadow: 0 2px 6px rgba(100, 25, 11, 0.06) !important;
        transition: all 0.15s ease-in-out;
    }}
    div.stButton > button:hover {{
        background-color: #ebd5bd !important;
        border-color: #8f422c !important;
        transform: translateY(-1px);
    }}
    div.stButton > button[kind="primary"] {{
        background-color: #8f422c !important;
        border-color: #64190b !important;
        color: #f9edde !important;
    }}
    div.stButton > button[kind="primary"] p {{
        color: #f9edde !important;
    }}
    div.stButton > button p {{
        font-size: 1.28rem !important;
        font-weight: 700 !important;
        margin: 0 !important;
    }}

    /* KARTU REKOMENDASI CUSTOM */
    .rekom-card {{
        background-color: #FFFBF5;
        border: 1.5px solid #c68c5c;
        border-left: 8px solid #8f422c;
        border-radius: 16px;
        padding: 22px 26px;
        margin-bottom: 16px;
        box-shadow: 0 4px 12px rgba(100, 25, 11, 0.07);
    }}
    .rekom-title {{
        font-size: 1.48rem;
        font-weight: 700;
        color: #64190b;
        margin-bottom: 14px;
        display: flex;
        align-items: center;
    }}
    .rekom-badges {{
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        align-items: center;
    }}
    /* Badge netral (Peluang & Lift) */
    .badge-pill {{
        background-color: #f9edde;
        border: 1.5px solid #c68c5c;
        color: #64190b;
        padding: 6px 16px;
        border-radius: 999px;
        font-size: 1.08rem;
        font-weight: 600;
    }}
    /* Badge HIJAU LEBIH TEGAS & STAND OUT */
    .badge-green-soft {{
        background-color: rgba(34, 153, 68, 0.28);
        border: 2px solid #1E823C;
        color: #0E471E;
        padding: 6px 16px;
        border-radius: 999px;
        font-size: 1.08rem;
        font-weight: 700;
        box-shadow: 0 2px 6px rgba(30, 130, 60, 0.14);
    }}
    /* Badge KUNING/AMBER LEBIH TEGAS & STAND OUT */
    .badge-yellow-soft {{
        background-color: rgba(245, 180, 0, 0.34);
        border: 2px solid #D48800;
        color: #5C3A00;
        padding: 6px 16px;
        border-radius: 999px;
        font-size: 1.08rem;
        font-weight: 700;
        box-shadow: 0 2px 6px rgba(212, 136, 0, 0.16);
    }}

    /* Perbesar tulisan di dalam tabel */
    div[data-testid="stDataFrame"] * {{
        font-size: 1.12rem !important;
    }}

    /* Perbesar angka metrik di kotak detail bawah */
    div[data-testid="stMetricValue"] {{
        font-size: 2rem !important;
        color: #8f422c !important;
        font-weight: 700 !important;
    }}
    div[data-testid="stMetricLabel"] p {{
        font-size: 1.1rem !important;
        color: #64190b !important;
    }}
    </style>

    <div class="simple-bakery-header">
        <h1>{icon_judul}Rekomendasi Paket Produk Toko Roti</h1>
        <p>Pola pembelian <b>"Jika Beli A, Maka Cenderung Beli B"</b> menggunakan algoritma <b>Apriori</b></p>
    </div>
    """,
    unsafe_allow_html=True,
)

Itemset = frozenset


# ======================================================================
# FUNGSI DATA & ALGORITMA
# ======================================================================
@st.cache_data
def load_basket(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["Item"] = df["Item"].astype(str).str.strip()
    df = df[df["Item"] != "Adjustment"].drop_duplicates(["Transaction", "Item"])

    if "date_time" in df.columns:
        df["date_time"] = pd.to_datetime(df["date_time"], format="mixed")
        urutan = df.groupby("Transaction")["date_time"].min().sort_values(kind="stable")
        basket = pd.crosstab(df["Transaction"], df["Item"]).gt(0)
        basket = basket.loc[urutan.index]
    else:
        basket = pd.crosstab(df["Transaction"], df["Item"]).gt(0)

    return basket[basket.sum(axis=1) >= 2]


def mine_rules(basket: pd.DataFrame, algo: str, min_sup: float, min_conf: float):
    t0 = time.perf_counter()
    if algo == "Apriori":
        fi = apriori(basket, min_support=min_sup, use_colnames=True)
    else:
        fi = fpgrowth(basket, min_support=min_sup, use_colnames=True)
    waktu_ms = (time.perf_counter() - t0) * 1000

    if fi.empty or fi["itemsets"].map(len).max() < 2:
        return fi, pd.DataFrame(), waktu_ms

    rules = association_rules(fi, num_itemsets=len(basket), metric="confidence", min_threshold=min_conf)
    rules = rules[rules["lift"] > 1.0].sort_values(["lift", "confidence"], ascending=False)
    return fi, rules.reset_index(drop=True), waktu_ms


def fmt_item(iset) -> str:
    return " + ".join(sorted(iset))


# ======================================================================
# VALIDASI FILE DATA
# ======================================================================
if not Path("periode1_clean.csv").exists() or not Path("periode2_clean.csv").exists():
    st.error("Pastikan `periode1_clean.csv` dan `periode2_clean.csv` berada di folder yang sama dengan `app.py`.")
    st.stop()

with st.sidebar:
    st.header("Skema Data")
    skema = st.radio(
        "Pilih Skema Data:",
        ["Periode 1 → Periode 2 (Utama)", "Split 70% → 30% (Pembanding)"],
        label_visibility="collapsed",
    )
    min_sup = st.slider("Minimum Support", 0.005, 0.030, 0.010, 0.005, format="%.3f")
    min_conf = st.slider("Minimum Confidence", 0.10, 0.60, 0.20, 0.05, format="%.2f")
if skema == "Periode 1 → Periode 2 (Utama)":
    file_awal, file_uji = "periode1_clean.csv", "periode2_clean.csv"
else:
    file_awal, file_uji = "split70_clean.csv", "split30_clean.csv"

basket_awal = load_basket(file_awal)
basket_uji = load_basket(file_uji)

fi_ap, rules_ap, ms_ap = mine_rules(basket_awal, "Apriori", min_sup, min_conf)
fi_fp, rules_fp, ms_fp = mine_rules(basket_awal, "FP-Growth", min_sup, min_conf)
_, rules_uji, _ = mine_rules(basket_uji, "Apriori", min_sup, min_conf)

if rules_ap.empty:
    st.warning("Tidak ada aturan ditemukan pada pengaturan saat ini. Turunkan nilai Support/Confidence di panel kiri.")
    st.stop()

set_uji = {(Itemset(r["antecedents"]), Itemset(r["consequents"])) for _, r in rules_uji.iterrows()} if not rules_uji.empty else set()

baris_utama = []
for _, r in rules_ap.iterrows():
    kunci = (Itemset(r["antecedents"]), Itemset(r["consequents"]))
    is_bertahan = kunci in set_uji
    is_kuat = r["lift"] >= 1.15
    baris_utama.append({
        "Jika Pelanggan Membeli": fmt_item(r["antecedents"]),
        "Maka Cenderung Membeli": fmt_item(r["consequents"]),
        "Peluang (Confidence)": f"{r['confidence']*100:.1f}%",
        "Kekuatan Hubungan (Lift)": round(r["lift"], 2),
        "Saran Bisnis": "Paket Bundling Kuat" if is_kuat else "Bias Produk Populer",
        "Stabilitas Antarperiode": "Bertahan di Periode 2" if is_bertahan else "Hanya di Periode 1",
        "_is_kuat": is_kuat,
        "_is_bertahan": is_bertahan,
    })

df_utama = pd.DataFrame(baris_utama)

# ======================================================================
# 1. KOTAK SIMULATOR BESAR DI ATAS
# ======================================================================
st.subheader("🔍 Cek Rekomendasi Produk")
produk_beraturan = sorted(df_utama["Jika Pelanggan Membeli"].unique().tolist())

if "produk_aktif" not in st.session_state or st.session_state["produk_aktif"] not in produk_beraturan:
    st.session_state["produk_aktif"] = "Medialuna" if "Medialuna" in produk_beraturan else produk_beraturan[0]

col_pilih, col_hasil = st.columns([1.25, 1.75], gap="large")
with col_pilih:
    st.write(f"**Klik produk yang dibeli ({len(produk_beraturan)} pilihan):**")
    grid_btn = st.columns(2)
    for idx, prod in enumerate(produk_beraturan):
        is_selected = prod == st.session_state["produk_aktif"]
        with grid_btn[idx % 2]:
            if st.button(
                prod,
                key=f"btn_{prod}",
                type="primary" if is_selected else "secondary",
                use_container_width=True,
            ):
                st.session_state["produk_aktif"] = prod
                st.rerun()

pilih_produk = st.session_state["produk_aktif"]

with col_hasil:
    st.write(f"**Rekomendasi pasangan jika pelanggan membeli {pilih_produk}:**")
    cocok = df_utama[df_utama["Jika Pelanggan Membeli"] == pilih_produk]
    for _, row in cocok.iterrows():
        kelas_saran = "badge-green-soft" if row["_is_kuat"] else "badge-yellow-soft"
        kelas_stabil = "badge-green-soft" if row["_is_bertahan"] else "badge-yellow-soft"

        ikon_saran = "" if row["_is_kuat"] else icon_warn
        ikon_stabil = "" if row["_is_bertahan"] else icon_warn

        st.markdown(
            f"""
            <div class="rekom-card">
                <div class="rekom-title">{icon_kartu}<span>Tawarkan: {row['Maka Cenderung Membeli']}</span></div>
                <div class="rekom-badges">
                    <span class="badge-pill">Peluang: {row['Peluang (Confidence)']}</span>
                    <span class="badge-pill">Lift: {row['Kekuatan Hubungan (Lift)']}</span>
                    <span class="{kelas_saran}">{ikon_saran}{row['Saran Bisnis']}</span>
                    <span class="{kelas_stabil}">{ikon_stabil}{row['Stabilitas Antarperiode']}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()

# ======================================================================
# 2. TABEL UTAMA SELURUH ATURAN ASOSIASI
# ======================================================================
st.subheader(f"📋 Daftar {len(df_utama)} Aturan Asosiasi Terpilih")
df_tampil = df_utama.drop(columns=["_is_kuat", "_is_bertahan"])
st.dataframe(df_tampil, use_container_width=True, hide_index=True)

st.divider()

# ======================================================================
# 3. BAGIAN PENDUKUNG (DISEMBUNYIKAN DALAM EXPANDER)
# ======================================================================
st.write("**Detail evaluasi penelitian (klik untuk membuka jika ditanyakan saat presentasi):**")

with st.expander("📊 Detail 1: Ringkasan Uji Stabilitas Antarperiode (Periode 1 vs Periode 2)"):
    set_awal = {(Itemset(r["antecedents"]), Itemset(r["consequents"])) for _, r in rules_ap.iterrows()}
    bertahan_set = set_awal & set_uji
    gabungan_set = set_awal | set_uji

    retention = (len(bertahan_set) / len(set_awal) * 100) if set_awal else 0.0
    jaccard = (len(bertahan_set) / len(gabungan_set) * 100) if gabungan_set else 0.0

    m1, m2, m3 = st.columns(3)
    m1.metric("Aturan Awal", f"{len(set_awal)} aturan")
    m2.metric("Bertahan di Periode Uji", f"{len(bertahan_set)} aturan")
    m3.metric("Retention Rate / Jaccard", f"{retention:.1f}% / {jaccard:.1f}%")

with st.expander("⚡ Detail 2: Perbandingan Apriori vs FP-Growth (Kesamaan, Waktu & Memori)"):
    set_fp = {(Itemset(r["antecedents"]), Itemset(r["consequents"])) for _, r in rules_fp.iterrows()} if not rules_fp.empty else set()
    identik = (len(fi_ap) == len(fi_fp)) and (set_awal == set_fp)

    k1, k2, k3 = st.columns(3)
    k1.metric("Hasil Aturan", "100% Identik" if identik else "Berbeda")
    k2.metric("Waktu Apriori", f"{ms_ap:.2f} ms")
    k3.metric("Waktu FP-Growth", f"{ms_fp:.2f} ms")

    bench_path = Path("benchmark_waktu_memori.csv")
    if bench_path.exists():
        df_bench = pd.read_csv(bench_path)
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
        for nama_algo, grp in df_bench.groupby("algoritma"):
            axes[0].plot(grp["min_support"], grp["rata2_detik"] * 1000, marker="o", label=nama_algo)
            axes[1].plot(grp["min_support"], grp["memori_puncak_KiB"], marker="o", label=nama_algo)
        for ax, ylabel, title in [
            (axes[0], "Waktu (ms)", "Kecepatan Eksekusi"),
            (axes[1], "Memori Puncak (KiB)", "Penggunaan Memori"),
        ]:
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("min_support")
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontsize=11)
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(fontsize=9)
            ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
            ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
        plt.tight_layout()
        st.pyplot(fig)