import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from insightflow import ingestion, semantic  # noqa: E402
from insightflow.database import Database  # noqa: E402

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"


def load_sample(name, sheet=None):
    return ingestion.load(name, (SAMPLES / name).read_bytes(), sheet)[0]


@pytest.fixture(scope="session")
def sales():
    return load_sample("SYNTHETIC_sales.csv")


@pytest.fixture(scope="session")
def model(sales):
    return semantic.build(sales)


@pytest.fixture(scope="session")
def database(model):
    return Database(model.frame)


@pytest.fixture(scope="session")
def real():
    return load_sample("REAL_online_retail_II_non_uk.csv")
