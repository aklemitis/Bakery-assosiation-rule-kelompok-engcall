from pathlib import Path
import pandas as pd

base = Path(__file__).parent
# Otomatis mendeteksi lokasi file di struktur GitHub dan lokal
github_csv = base.parent.parent / "reports" / "modeling" / "periode1" / "benchmark_waktu_memori.csv"
local_csv = base / "hasil" / "periode1" / "benchmark_waktu_memori.csv"

csv = github_csv if github_csv.exists() else local_csv

b = pd.read_csv(csv)
m = b.pivot(index="min_support", columns="algoritma", values="memori_puncak_KiB")
m["rasio_Apriori/FPGrowth"] = m["Apriori (mlxtend)"] / m["FP-Growth (mlxtend)"]
print(m.round(1).to_string())