"""Séries públicas do Banco Central (SGS) para a página do Brasil (ADR-0009).

Nada daqui entra nos modelos de clientes, que usam uma base de outro país.
"""

import json
import sys
import time
import urllib.request
from collections.abc import Callable
from http.client import HTTPException
from pathlib import Path

import pandas as pd

from credit_risk import REPORTS_DIR

API_URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados?formato=json"
SERIES_PATH = REPORTS_DIR / "brasil_series.csv"
ATTEMPTS = 3
# Código no SGS e primeiro mês publicado de cada série.
SERIES = {
    "delinquency": (21084, "2011-03"),  # atraso acima de 90 dias, pessoas físicas
    "debt": (29037, "2005-01"),  # dívida das famílias sobre a renda de 12 meses
    "debt_service": (29034, "2005-03"),  # renda que vai para juros e parcelas
}


class SeriesError(RuntimeError):
    """A resposta do Banco Central faltou ou não tem o formato esperado."""


def fetch(code: int, opener: Callable = urllib.request.urlopen, wait: float = 2.0) -> str:
    """Texto JSON de uma série; tenta de novo porque o serviço cai com frequência."""
    for attempt in range(ATTEMPTS):
        time.sleep(wait * attempt)
        try:
            with opener(API_URL.format(code=code), timeout=60) as response:
                return response.read().decode("utf-8")
        except (OSError, HTTPException, UnicodeDecodeError) as error:
            failure = error
    raise SeriesError(f"não foi possível baixar a série {code}: {failure}")


def parse(name: str, text: str) -> pd.Series:
    """A resposta como série mensal, sem mês repetido, sem buraco e com valores de 0 a 100."""
    code, first_month = SERIES[name]
    try:
        rows = json.loads(text)
        dates = pd.to_datetime([row["data"] for row in rows], format="%d/%m/%Y")
        values = [float(row["valor"]) for row in rows]
    except (ValueError, KeyError, TypeError) as error:
        raise SeriesError(f"resposta inesperada da série {code}: {error}") from error
    series = pd.Series(values, index=pd.PeriodIndex(dates, freq="M"), name=name).sort_index()
    if series.empty or str(series.index[0]) != first_month:
        raise SeriesError(f"a série {code} deveria começar em {first_month}")
    if not series.index.equals(pd.period_range(series.index[0], series.index[-1], freq="M")):
        raise SeriesError(f"a série {code} tem meses repetidos ou faltando")
    if not series.between(0, 100).all():
        raise SeriesError(f"a série {code} tem valores fora de 0 a 100%")
    return series


def load_table(path: Path = SERIES_PATH) -> pd.DataFrame:
    table = pd.read_csv(path)
    return table.set_index(pd.PeriodIndex(table.pop("month"), freq="M"))


def refresh(path: Path = SERIES_PATH, opener: Callable = urllib.request.urlopen) -> pd.DataFrame:
    """Baixa e confere todas as séries antes de trocar o arquivo."""
    columns = [parse(name, fetch(code, opener)) for name, (code, _) in SERIES.items()]
    table = pd.concat(columns, axis=1).sort_index().rename_axis("month")
    table.to_csv(path, lineterminator="\n")
    return table


def main() -> None:
    try:
        table = refresh()
    except SeriesError as error:
        sys.exit(f"As séries não foram atualizadas: {error}.")
    for name in table:
        print(f"{name}: até {table[name].last_valid_index()}")


if __name__ == "__main__":
    main()
