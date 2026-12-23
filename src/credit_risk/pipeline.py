"""Camadas de dados em DuckDB: bronze, silver e gold.

Uso: python -m credit_risk.pipeline

- bronze: o arquivo da UCI como veio, só em outro formato;
- silver: clientes sem repetição e uma tabela longa, com um cliente por mês;
- gold: uma linha por cliente, com as variáveis do modelo.

As transformações ficam em `sql/`, na ordem do nome dos arquivos. Cada camada é gravada em Parquet.
"""

import argparse
import sys
from pathlib import Path

import duckdb
import pandas as pd

from credit_risk import BRONZE_DIR, DATA_DIR, SQL_DIR, cards

SCHEMAS = ("bronze", "silver", "gold")
BRONZE_PATH = BRONZE_DIR / "uci.parquet"


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    for schema in SCHEMAS:
        con.execute(f"CREATE SCHEMA {schema}")
    return con


def load_bronze(con: duckdb.DuckDBPyConnection, raw: pd.DataFrame) -> None:
    con.register("raw_frame", raw)
    con.execute("CREATE OR REPLACE TABLE bronze.uci AS SELECT * FROM raw_frame")
    con.unregister("raw_frame")


def run_layer(con: duckdb.DuckDBPyConnection, layer: str) -> None:
    for path in sorted((SQL_DIR / layer).glob("*.sql")):
        con.execute(path.read_text(encoding="utf-8"))


def tables(con: duckdb.DuckDBPyConnection, layer: str) -> list[str]:
    query = "SELECT table_name FROM information_schema.tables WHERE table_schema = ? ORDER BY 1"
    return [row[0] for row in con.execute(query, [layer]).fetchall()]


def build(raw: pd.DataFrame, data_dir: Path | None = None) -> duckdb.DuckDBPyConnection:
    """Monta as três camadas a partir do arquivo original; grava em Parquet se houver pasta."""
    con = connect()
    load_bronze(con, raw)
    for layer in ("silver", "gold"):
        run_layer(con, layer)
    if data_dir is not None:
        for layer in SCHEMAS:
            (data_dir / layer).mkdir(parents=True, exist_ok=True)
            for table in tables(con, layer):
                target = (data_dir / layer / f"{table}.parquet").as_posix()
                con.execute(f"COPY {layer}.{table} TO '{target}' (FORMAT parquet)")
    return con


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    try:
        cards.download()
        con = build(cards.read_raw(), DATA_DIR)
    except (cards.CardsError, OSError) as error:
        print(f"Não foi possível preparar os dados: {error}", file=sys.stderr)
        return 1
    for layer in SCHEMAS:
        for table in tables(con, layer):
            count = con.execute(f"SELECT count(*) FROM {layer}.{table}").fetchone()[0]
            print(f"{layer}.{table}: {count} linhas")
    return 0


if __name__ == "__main__":
    sys.exit(main())
