"""Build the REAL sample extract from UCI Online Retail II (CC BY 4.0).

Usage: python scripts/prepare_real_sample.py path/to/online+retail+ii.zip
Source: https://archive.ics.uci.edu/dataset/502/online+retail+ii
"""
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd

TARGET = Path(__file__).resolve().parents[1] / "data" / "samples" / "REAL_online_retail_II_non_uk.csv"

with zipfile.ZipFile(sys.argv[1]) as archive:
    workbook = io.BytesIO(archive.read("online_retail_II.xlsx"))
sheets = pd.read_excel(workbook, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
first, second = sheets["Year 2009-2010"], sheets["Year 2010-2011"]
# The two sheets both contain 1-9 December 2010; keep that period once.
first = first[first["InvoiceDate"] < second["InvoiceDate"].min()]
full = pd.concat([first, second], ignore_index=True)
extract = full[full["Country"] != "United Kingdom"].copy()
extract["Customer ID"] = extract["Customer ID"].astype("Int64")
extract.to_csv(TARGET, index=False, date_format="%Y-%m-%d %H:%M", lineterminator="\n")
print(f"source rows: {sum(len(s) for s in sheets.values())}, after overlap removal: {len(full)}, "
      f"extract: {len(extract)}, {extract.InvoiceDate.min()} to {extract.InvoiceDate.max()}, "
      f"{extract.Country.nunique()} countries, {TARGET.stat().st_size / 1e6:.1f} MB")
