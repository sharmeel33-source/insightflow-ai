import io
import zipfile

import openpyxl
import pandas as pd
import pytest
from conftest import SAMPLES, load_sample

from insightflow import cleaning, ingestion, profiling


def workbook_bytes(**sheets):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer) as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
    return buffer.getvalue()


def test_csv_delimiters_and_encodings():
    frame, info = ingestion.load("a.csv", "city;total\nZürich;5\nParis;7\n".encode("cp1252"))
    assert info["delimiter"] == ";" and info["encoding"] == "cp1252"
    assert frame["city"].tolist() == ["Zürich", "Paris"] and frame["total"].sum() == 12
    utf16, _ = ingestion.load("b.csv", "a,b\n1,2\n".encode("utf-16"))
    assert utf16.shape == (1, 2)


def test_excel_multiple_sheets():
    content = (SAMPLES / "SYNTHETIC_two_sheets.xlsx").read_bytes()
    assert ingestion.sheet_names("x.xlsx", content) == ["Sales", "Staff"]
    assert len(load_sample("SYNTHETIC_two_sheets.xlsx", "Sales")) == 288
    assert len(load_sample("SYNTHETIC_two_sheets.xlsx", "Staff")) == 7
    with pytest.raises(ingestion.IngestionError, match="No sheet"):
        ingestion.load("x.xlsx", content, "Nope")


@pytest.mark.parametrize("name, content, message", [
    ("a.txt", b"x", "Unsupported"),
    ("a.xlsm", b"x", "Unsupported"),
    ("a.csv", b"", "empty"),
    ("a.csv", b"only,header\n", "no rows"),
    ("a.csv", b"\x00\x01\x02", "binary"),
    ("a.csv", b'a,b\n"open', "malformed"),
    ("a.xlsx", b"not a zip file", "corrupted"),
])
def test_bad_files_are_rejected_with_a_reason(name, content, message):
    with pytest.raises(ingestion.IngestionError, match=message):
        ingestion.load(name, content)


def test_limits(monkeypatch):
    monkeypatch.setattr(ingestion, "MAX_BYTES", 10)
    with pytest.raises(ingestion.IngestionError, match="exceeds"):
        ingestion.load("a.csv", b"a,b\n1,2\n3,4\n")
    monkeypatch.undo()
    monkeypatch.setattr(ingestion, "MAX_ROWS", 2)
    with pytest.raises(ingestion.IngestionError, match="rows"):
        ingestion.load("a.csv", b"a\n1\n2\n3\n")
    monkeypatch.setattr(ingestion, "MAX_UNZIPPED", 100)
    bomb = io.BytesIO()
    with zipfile.ZipFile(bomb, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("xl/big", "0" * 1000)
    with pytest.raises(ingestion.IngestionError, match="unreasonable"):
        ingestion.load("a.xlsx", bomb.getvalue())


def test_workbook_formulas_are_not_evaluated():
    book = openpyxl.Workbook()
    book.active.append(["a"])
    book.active.append(['=HYPERLINK("http://example.com")'])
    buffer = io.BytesIO()
    book.save(buffer)
    with pytest.raises(ingestion.IngestionError, match="no rows"):
        ingestion.load("f.xlsx", buffer.getvalue())  # no cached value, so nothing to read


def test_duplicate_headers_are_made_unique():
    frame, _ = ingestion.load("a.xlsx", workbook_bytes(s=pd.DataFrame(
        [[1, 2, 3]], columns=["A", "a", "A_2"])))
    assert len({c.lower() for c in frame.columns}) == 3


def test_type_inference(real):
    types = profiling.column_types(real)
    assert types["Invoice"] == "identifier" and types["StockCode"] == "identifier"
    assert types["Customer ID"] == "identifier" and types["InvoiceDate"] == "datetime"
    assert types["Quantity"] == "numeric" and types["Country"] == "categorical"
    text = pd.DataFrame({"money": ["$1,200.50", "(3)", "4%"],
                         "when": ["13/01/2024", "02/03/2024", "28/02/2024"],
                         "flag": ["Yes", "No", "Yes"]})
    assert profiling.column_types(text) == {"money": "numeric", "when": "datetime", "flag": "boolean"}
    assert profiling.parse_numbers(text["money"]).tolist() == [1200.5, -3.0, 4.0]
    assert profiling.parse_dates(text["when"]).dt.month.tolist() == [1, 3, 2]  # day-first


def test_profile_finds_planted_defects():
    report = profiling.profile(load_sample("SYNTHETIC_messy_staff.csv"))
    found = {(f.column, f.issue): f.count for f in report["findings"].itertuples()}
    assert found[("(rows)", "duplicate rows")] == 1
    assert found[("Team", "missing values")] == 2
    assert found[("Team", "inconsistent categories")] == 2
    assert found[("Joined", "invalid dates")] == 1
    assert found[("Salary", "type stored as text")] == 6
    assert report["components"]["uniqueness"] == pytest.approx(6 / 7, abs=1e-4)
    assert report["components"]["completeness"] == pytest.approx(1 - 3 / 28, abs=1e-4)


def test_duplicate_columns_and_perfect_score(sales):
    doubled = sales.assign(Copy=sales["Region"])
    assert profiling.duplicate_columns(doubled) == [("Region", "Copy")]
    assert profiling.profile(sales)["score"] == 100


def test_cleaning_previews_without_changing_and_leaves_an_audit_trail():
    frame = load_sample("SYNTHETIC_messy_staff.csv")
    original = frame.copy()
    unify = cleaning.Operation("unify_case", "Team")
    change = cleaning.preview(frame, unify)
    assert change["cells_changed"] == 2
    operations = [cleaning.Operation("drop_duplicate_rows"), unify,
                  cleaning.Operation("convert_numeric", "Salary"),
                  cleaning.Operation("fill_median", "Salary"),
                  cleaning.Operation("fill_label", "Team"),
                  cleaning.Operation("convert_date", "Joined"),
                  cleaning.Operation("drop_missing", "Joined")]
    cleaned, trail = cleaning.apply_all(frame, operations)
    pd.testing.assert_frame_equal(frame, original)
    assert len(cleaned) == 5  # 7 rows - 1 duplicate - 1 invalid date
    assert cleaned["Team"].str.lower().value_counts()["ops"] == 2  # the third had the bad date
    assert cleaned["Salary"].tolist() == [42000, 39500, 41000, 45000, 40000]
    assert [t["step"] for t in trail] == list(range(1, 8))
    with pytest.raises(ValueError):
        cleaning.apply(frame, cleaning.Operation("delete_everything", "Team"))


def test_every_suggestion_can_be_applied():
    frame = load_sample("SYNTHETIC_messy_staff.csv")
    for operation in cleaning.suggest(frame):
        cleaning.preview(frame, operation)


def test_cap_outliers():
    frame = pd.DataFrame({"v": [10, 11, 12, 13, 14, 1000]})
    capped = cleaning.apply(frame, cleaning.Operation("cap_outliers", "v"))
    assert capped["v"].max() == pytest.approx(13.75 + 1.5 * 2.5)
