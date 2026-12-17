import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creator_analytics.data import prepare  # noqa: E402
from creator_analytics.model import PerformanceModel  # noqa: E402
from creator_analytics.synthetic import generate  # noqa: E402


@pytest.fixture(scope="session")
def raw():
    return generate(seed=123)


@pytest.fixture(scope="session")
def df(raw):
    return prepare(raw)


@pytest.fixture(scope="session")
def model(df):
    m = PerformanceModel()
    m.fit(df)
    return m
