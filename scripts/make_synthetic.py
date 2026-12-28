"""Create the SYNTHETIC samples. Their totals are fixed by construction (see tests).

Every month 2023-01..2024-12 has one row per region and product.
units = region factor x product units; June 2024 is doubled (a planted anomaly).
"""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "samples"
REGIONS = {"North": 4, "South": 3, "East": 2, "West": 1}
PRODUCTS = {"Alpha": (10, 10), "Beta": (6, 20), "Gamma": (4, 50)}  # units, unit price


def sales() -> pd.DataFrame:
    rows = []
    for month in pd.date_range("2023-01-01", "2024-12-01", freq="MS"):
        boost = 2 if (month.year, month.month) == (2024, 6) else 1
        for region, factor in REGIONS.items():
            for product, (units, price) in PRODUCTS.items():
                quantity = units * factor * boost
                rows.append({"Order Date": month.strftime("%Y-%m-%d"), "Region": region,
                             "Product": product, "Units": quantity, "Unit Price": price,
                             "Revenue": quantity * price})
    return pd.DataFrame(rows)


def messy() -> pd.DataFrame:
    """Small file with known defects for trying the cleaning page."""
    return pd.DataFrame({
        "Employee ID": [1, 2, 3, 4, 5, 6, 6],
        "Team": ["Ops", "ops ", "OPS", "Sales", "Sales", None, None],
        "Joined": ["2021-01-05", "2021-02-10", "not a date", "2022-03-01", "2022-04-15",
                   "2023-05-20", "2023-05-20"],
        "Salary": ["42,000", "39,500", "41,000", "", "45,000", "40,000", "40,000"],
    })


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sales().to_csv(OUT / "SYNTHETIC_sales.csv", index=False, lineterminator="\n")
    messy().to_csv(OUT / "SYNTHETIC_messy_staff.csv", index=False, lineterminator="\n")
    with pd.ExcelWriter(OUT / "SYNTHETIC_two_sheets.xlsx") as writer:
        sales().to_excel(writer, sheet_name="Sales", index=False)
        messy().to_excel(writer, sheet_name="Staff", index=False)
        writer.book.properties.creator = "Mohammed Sharmeel"
    print("Total revenue:", sales()["Revenue"].sum())
