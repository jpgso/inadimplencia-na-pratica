"""Baixa a base da UCI e monta as camadas bronze, silver e gold no DuckDB (ADR-0001).

As transformações ficam em `sql/`, na ordem do nome dos arquivos. Aqui só há o download, a
conferência do arquivo e a gravação em Parquet.
"""

import hashlib
import io
import sys
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

import duckdb
import pandas as pd

from credit_risk import DATA_DIR, SQL_DIR

DOWNLOAD_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
RAW_PATH = DATA_DIR / "bronze" / "default_of_credit_card_clients.xls"
SHA256 = "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"
TARGET = "default payment next month"
COLUMNS = (
    *("ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"),
    *(f"PAY_{m}" for m in (0, 2, 3, 4, 5, 6)),
    *(f"BILL_AMT{m}" for m in range(1, 7)),
    *(f"PAY_AMT{m}" for m in range(1, 7)),
    TARGET,
)
LAYERS = ("bronze", "silver", "gold")


class DataError(RuntimeError):
    """O arquivo da UCI faltou ou não é o esperado."""


def download(path: Path = RAW_PATH, opener: Callable = urllib.request.urlopen) -> None:
    """Baixa o arquivo se ele faltar. Só grava se o hash for o do arquivo já estudado."""
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == SHA256:
        return
    with opener(DOWNLOAD_URL, timeout=120) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    names = [name for name in archive.namelist() if name.endswith(".xls")]
    content = archive.read(names[0]) if len(names) == 1 else b""
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise DataError("O arquivo da UCI mudou ou veio incompleto: o hash não confere.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def read_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    if not path.is_file():
        raise DataError("Falta a base da UCI: rode `uv run just dados`.")
    return pd.read_excel(path, header=1, engine="calamine")


def check(raw: pd.DataFrame) -> pd.DataFrame:
    """Para antes de montar as camadas se o arquivo quebrar alguma suposição do SQL."""
    missing = [c for c in COLUMNS if c not in raw]
    if missing:
        raise DataError(f"Colunas ausentes: {', '.join(missing)}.")
    raw = raw[list(COLUMNS)]
    problems = {
        "valores nulos": raw.isna().any().any(),
        "IDs repetidos": raw["ID"].duplicated().any(),
        "alvo diferente de 0 e 1": not raw[TARGET].isin([0, 1]).all(),
        "limite que não é positivo": (raw["LIMIT_BAL"] <= 0).any(),
    }
    found = [name for name, bad in problems.items() if bad]
    if found:
        raise DataError(f"A base tem {' e '.join(found)}.")
    return raw


def read_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise DataError(f"Falta {path.name}: rode `uv run just tudo`.")
    return duckdb.connect().read_parquet(str(path)).df()


def write_table(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    duckdb.connect().from_df(frame.reset_index()).write_parquet(str(path))


def tables(con: duckdb.DuckDBPyConnection, layer: str) -> list[str]:
    query = "SELECT table_name FROM information_schema.tables WHERE table_schema = ? ORDER BY 1"
    return [name for (name,) in con.execute(query, [layer]).fetchall()]


def build(raw: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.register("raw_frame", check(raw))
    con.execute("CREATE SCHEMA bronze; CREATE TABLE bronze.uci AS SELECT * FROM raw_frame")
    for layer in LAYERS[1:]:
        con.execute(f"CREATE SCHEMA {layer}")
        for path in sorted((SQL_DIR / layer).glob("*.sql")):
            con.execute(path.read_text(encoding="utf-8"))
    return con


def save(con: duckdb.DuckDBPyConnection, folder: Path = DATA_DIR) -> dict[str, int]:
    rows = {}
    for layer in LAYERS:
        (folder / layer).mkdir(parents=True, exist_ok=True)
        for table in tables(con, layer):
            relation = con.table(f"{layer}.{table}")
            relation.write_parquet(str(folder / layer / f"{table}.parquet"))
            rows[f"{layer}.{table}"] = len(relation)
    return rows


def main() -> int:
    try:
        download()
        rows = save(build(read_raw()))
    except (DataError, OSError, zipfile.BadZipFile) as error:
        print(f"Não foi possível preparar os dados: {error}", file=sys.stderr)
        return 1
    for name, count in rows.items():
        print(f"{name}: {count} linhas")
    return 0


if __name__ == "__main__":
    sys.exit(main())
