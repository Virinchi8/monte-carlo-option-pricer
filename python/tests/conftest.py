import csv
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[2] / "data"


@pytest.fixture(scope="session")
def reference_rows():
    with open(DATA / "analytic_reference.csv", newline="") as f:
        return list(csv.DictReader(f))
