"""Séries públicas do Banco Central (SGS) para a página do Brasil (ADR-0005).

Uso: python -m credit_risk.bcb

Baixa as séries mensais, confere cada uma e grava:

- `data/bronze/bcb/<código>.json`: a resposta como veio (fora do git);
- `reports/brasil_series.csv`: a tabela que o painel lê. São dados abertos e agregados do país, por
  isso esta cópia pode ir para o repositório, com a fonte citada.

Nada daqui entra nos modelos de clientes, que usam uma base de outro país.
"""

import argparse
import http.client
import json
import sys
import time
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from credit_risk import BRONZE_DIR, REPORTS_DIR

API_URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados?formato=json"
BCB_BRONZE_DIR = BRONZE_DIR / "bcb"
SERIES_PATH = REPORTS_DIR / "brasil_series.csv"
TIMEOUT_SECONDS = 60
ATTEMPTS = 3
PORTAL = "https://dadosabertos.bcb.gov.br/dataset/"


@dataclass(frozen=True)
class Series:
    """Uma série do SGS: código, rótulo na tela, definição e página da fonte."""

    code: int
    label: str
    definition: str
    source_url: str
    first_month: str  # primeiro mês publicado, conferido no download


SERIES: dict[str, Series] = {
    "delinquency": Series(
        21084,
        "Inadimplência das pessoas físicas",
        "Parte da carteira de crédito das pessoas físicas com atraso acima de 90 dias.",
        PORTAL + "21084-inadimplencia-da-carteira-de-credito---pessoas-fisicas---total",
        "2011-03",
    ),
    "debt": Series(
        29037,
        "Endividamento das famílias",
        "Dívida das famílias com o sistema financeiro sobre a renda acumulada em 12 meses.",
        PORTAL
        + "29037-endividamento-das-familias-com-o-sistema-financeiro-nacional-em-relacao-a-renda"
        "-acumulada-dos",
        "2005-01",
    ),
    "debt_service": Series(
        29034,
        "Renda comprometida com dívidas",
        "Parte da renda das famílias que vai para juros e parcelas, com ajuste sazonal.",
        PORTAL + "29034-comprometimento-de-renda-das-familias-com-o-servico-da-divida-com-o-sistema"
        "-financeiro-nacion",
        "2005-03",
    ),
}


class SeriesError(RuntimeError):
    """A resposta do Banco Central faltou ou não tem o formato esperado."""


def fetch(code: int, opener: Callable = urllib.request.urlopen, wait: float = 2.0) -> str:
    """Texto JSON de uma série. `opener` existe para os testes não acessarem a rede."""
    url = API_URL.format(code=code)
    error: Exception | None = None
    for attempt in range(ATTEMPTS):
        if attempt:
            time.sleep(wait * attempt)
        try:
            with opener(url, timeout=TIMEOUT_SECONDS) as response:
                return response.read().decode("utf-8")
        # OSError cobre servidor fora do ar, tempo esgotado e conexão que cai durante a leitura.
        except (OSError, http.client.HTTPException, UnicodeDecodeError) as exc:
            error = exc
    raise SeriesError(f"Não foi possível baixar a série {code} do Banco Central: {error}")


def parse(name: str, text: str) -> pd.Series:
    """A resposta como série mensal conferida: sem mês repetido, sem buraco, valores de 0 a 100."""
    code = SERIES[name].code
    try:
        rows = json.loads(text)
        months = pd.PeriodIndex(
            pd.to_datetime([row["data"] for row in rows], format="%d/%m/%Y"), freq="M"
        )
        values = [float(row["valor"]) for row in rows]
    except (ValueError, KeyError, TypeError) as exc:
        raise SeriesError(f"Resposta inesperada da série {code}: {exc}") from exc
    if not values:
        raise SeriesError(f"A série {code} voltou vazia.")
    series = pd.Series(values, index=months, name=name).sort_index()
    if series.index.has_duplicates:
        raise SeriesError(f"A série {code} tem meses repetidos.")
    if str(series.index[0]) != SERIES[name].first_month:
        raise SeriesError(
            f"A série {code} começa em {series.index[0]}; esperado {SERIES[name].first_month}."
        )
    expected = pd.period_range(series.index[0], series.index[-1], freq="M")
    if len(expected) != len(series):
        raise SeriesError(f"A série {code} tem meses faltando.")
    if series.isna().any() or not series.between(0, 100).all():
        raise SeriesError(f"A série {code} tem valores nulos ou fora de 0 a 100%.")
    return series


def to_table(series: Mapping[str, pd.Series]) -> pd.DataFrame:
    """Uma linha por mês, uma coluna por série; mês sem publicação fica vazio."""
    table = pd.concat([series[name] for name in SERIES], axis=1).sort_index()
    table.index.name = "month"
    return table


def load_table(path: Path = SERIES_PATH) -> pd.DataFrame:
    """A tabela gravada, com o mês como período."""
    table = pd.read_csv(path)
    table["month"] = pd.PeriodIndex(table["month"], freq="M")
    return table.set_index("month")[list(SERIES)]


def refresh(
    bronze_dir: Path = BCB_BRONZE_DIR,
    table_path: Path = SERIES_PATH,
    opener: Callable = urllib.request.urlopen,
) -> pd.DataFrame:
    """Baixa e confere todas as séries antes de gravar qualquer uma."""
    texts = {name: fetch(item.code, opener) for name, item in SERIES.items()}
    table = to_table({name: parse(name, text) for name, text in texts.items()})
    bronze_dir.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (bronze_dir / f"{SERIES[name].code}.json").write_text(text, encoding="utf-8")
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(table_path, lineterminator="\n")
    return table


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    try:
        table = refresh()
    except SeriesError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"Séries consultadas em {date.today():%d/%m/%Y} e gravadas em {SERIES_PATH}.")
    for name, item in SERIES.items():
        values = table[name].dropna()
        print(f"  {item.label} ({item.code}): {values.index[0]} a {values.index[-1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
