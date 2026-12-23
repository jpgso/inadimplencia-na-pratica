import numpy as np
import pandas as pd
import pytest

from credit_risk import data, features


@pytest.fixture(scope="session")
def raw_clients() -> pd.DataFrame:
    """Clientes inventados, no formato do arquivo da UCI. Quem atrasa mais, deixa mais de pagar."""
    rng = np.random.default_rng(0)
    n = 400
    limit = rng.integers(1, 50, n) * 10_000
    columns = {
        "ID": np.arange(1, n + 1),
        "LIMIT_BAL": limit,
        "SEX": rng.integers(1, 3, n),
        "EDUCATION": rng.integers(0, 7, n),
        "MARRIAGE": rng.integers(0, 4, n),
        "AGE": rng.integers(21, 70, n),
    }
    for month in (0, 2, 3, 4, 5, 6):
        columns[f"PAY_{month}"] = rng.integers(-2, 4, n)
    for month in range(1, 7):
        columns[f"BILL_AMT{month}"] = (limit * rng.uniform(-0.05, 1.1, n)).astype(int)
    for month in range(1, 7):
        columns[f"PAY_AMT{month}"] = (limit * rng.uniform(0, 0.3, n)).astype(int)
    risk = 1 / (1 + np.exp(1.5 - columns["PAY_0"]))
    columns[data.TARGET] = (rng.uniform(size=n) < risk).astype(int)
    return pd.DataFrame(columns)


@pytest.fixture(scope="session")
def warehouse(raw_clients):
    """As três camadas montadas com o SQL do projeto."""
    with data.build(raw_clients) as con:
        yield con


@pytest.fixture
def gold(warehouse) -> pd.DataFrame:
    return warehouse.table("gold.default_risk").df().set_index(features.ID).sort_index()
