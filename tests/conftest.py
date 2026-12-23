import numpy as np
import pandas as pd
import pytest

from credit_risk import features, pipeline


@pytest.fixture
def con():
    connection = pipeline.connect()
    yield connection
    connection.close()


@pytest.fixture
def make_table(con):
    """Cria uma tabela (ex.: "bronze.uci") com uma linha por dicionário."""

    def _make(name, rows, types=None):
        types = dict(types or {})
        columns: list[str] = []
        for row in rows:
            for key in row:
                if key not in columns:
                    columns.append(key)
        for key in types:
            if key not in columns:
                columns.append(key)
        # Colunas sem tipo informado são deduzidas pelo DuckDB a partir dos valores.
        # Monta linha a linha com UNION ALL para preservar a ordem dos parâmetros.
        selects = []
        for row in rows:
            cols = []
            for col in columns:
                cast = f"::{types[col]}" if col in types else ""
                cols.append(f"{'NULL' if row.get(col) is None else '?'}{cast} AS {col}")
            selects.append("SELECT " + ", ".join(cols))
        params = [row[c] for row in rows for c in columns if row.get(c) is not None]
        schema, _, _table = name.partition(".")
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
        con.execute(f"CREATE OR REPLACE TABLE {name} AS " + " UNION ALL ".join(selects), params)

    return _make


@pytest.fixture
def raw_clients():
    """Trezentos clientes inventados, no formato do arquivo da UCI."""
    rng = np.random.default_rng(0)
    n = 300
    limit = rng.integers(1, 50, n) * 10_000
    frame = {
        "ID": np.arange(1, n + 1),
        "LIMIT_BAL": limit,
        "SEX": rng.integers(1, 3, n),
        "EDUCATION": rng.integers(0, 7, n),
        "MARRIAGE": rng.integers(0, 4, n),
        "AGE": rng.integers(21, 70, n),
    }
    for month in (0, 2, 3, 4, 5, 6):
        frame[f"PAY_{month}"] = rng.integers(-2, 4, n)
    for month in range(1, 7):
        frame[f"BILL_AMT{month}"] = (limit * rng.uniform(-0.05, 1.1, n)).astype(int)
    for month in range(1, 7):
        frame[f"PAY_AMT{month}"] = (limit * rng.uniform(0, 0.3, n)).astype(int)
    risk = 1 / (1 + np.exp(1.5 - frame["PAY_0"]))
    frame["default payment next month"] = (rng.uniform(size=n) < risk).astype(int)
    return pd.DataFrame(frame)


@pytest.fixture
def gold(raw_clients):
    """As variáveis dos clientes inventados, pelo mesmo SQL do projeto."""
    con = pipeline.build(raw_clients)
    frame = con.execute("SELECT * FROM gold.features").df().set_index(features.ID).sort_index()
    con.close()
    return frame
