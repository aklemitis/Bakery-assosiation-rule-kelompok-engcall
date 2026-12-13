import pandas as pd
from Orange.data.pandas_compat import table_to_frame, table_from_frame

df = table_to_frame(in_data, include_metas=True)

df['Item'] = df['Item'].astype(str).str.strip()
df = df.drop_duplicates(subset=['Transaction', 'Item'])


counts = df.groupby('Transaction')['Item'].transform('count')
df = df[counts > 1].copy()

# 3. Ubah teks date_time menjadi format tanggal asli
df['date_time'] = pd.to_datetime(df['date_time'], format='mixed')

out_data = table_from_frame(df)