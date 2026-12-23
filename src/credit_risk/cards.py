"""Base aberta de clientes de cartão de crédito da UCI (ADR-0001).

"Default of Credit Card Clients", de I-Cheng Yeh: 30 mil clientes de um banco de Taiwan, de abril a
setembro de 2005, com o calote (ou não) no mês seguinte. A licença CC BY 4.0 permite publicar e
adaptar os dados com crédito ao autor.

Este módulo baixa o arquivo, confere, dá nomes legíveis às colunas e monta as variáveis. Todas são
anteriores ao mês do alvo. Gênero, idade, escolaridade e estado civil ficam só para a auditoria:
não entram no modelo nem na lista de clientes.
"""

import hashlib
import io
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk import BRONZE_DIR

SOURCE_URL = "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients"
DOWNLOAD_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
CITATION = (
    "Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. "
    "https://doi.org/10.24432/C55S3H. Licença CC BY 4.0. Dados adaptados."
)
RAW_PATH = BRONZE_DIR / "uci" / "default_of_credit_card_clients.xls"
EXPECTED_ROWS = 30_000

# No arquivo, o sufixo 1 é setembro (o mês mais recente) e o 6 é abril de 2005.
MONTHS = (1, 2, 3, 4, 5, 6)
MONTH_NAMES = {1: "setembro", 2: "agosto", 3: "julho", 4: "junho", 5: "maio", 6: "abril"}
SENSITIVE = ("sex", "education", "marriage", "age")
TARGET = "target"
INDEBTED_USAGE = 0.80  # endividado: fatura de 80% do limite ou mais


class CardsError(RuntimeError):
    """O arquivo da UCI faltou ou não tem o formato esperado."""


def download(path: Path = RAW_PATH, opener: Callable = urllib.request.urlopen) -> str:
    """Baixa e extrai o arquivo; devolve o SHA-256 dele."""
    if not path.is_file():
        with opener(DOWNLOAD_URL, timeout=120) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        names = [name for name in archive.namelist() if name.endswith(".xls")]
        if len(names) != 1:
            raise CardsError(f"O pacote da UCI deveria ter um .xls; tem {len(names)}.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(archive.read(names[0]))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Nomes legíveis, tipos conferidos e clientes repetidos removidos.

    Linhas idênticas em tudo menos no ID poderiam cair no treino e no teste ao mesmo tempo.
    """
    names = {
        "ID": "client_id",
        "LIMIT_BAL": "credit_limit",
        "SEX": "sex",
        "EDUCATION": "education",
        "MARRIAGE": "marriage",
        "AGE": "age",
        "PAY_0": "status_1",
        "default payment next month": TARGET,
    }
    names |= {f"PAY_{m}": f"status_{m}" for m in MONTHS if m > 1}
    names |= {f"BILL_AMT{m}": f"bill_{m}" for m in MONTHS}
    names |= {f"PAY_AMT{m}": f"paid_{m}" for m in MONTHS}
    missing = sorted(set(names) - set(raw.columns))
    if missing:
        raise CardsError(f"Colunas ausentes no arquivo da UCI: {', '.join(missing)}.")
    data = raw[list(names)].rename(columns=names)
    if data.isna().any().any():
        raise CardsError("O arquivo da UCI tem valores nulos, e não deveria.")
    data = data.astype("int64")
    if data["client_id"].duplicated().any() or not data[TARGET].isin([0, 1]).all():
        raise CardsError("IDs repetidos ou alvo diferente de 0 e 1 no arquivo da UCI.")
    if (data["credit_limit"] <= 0).any():
        raise CardsError("Há cliente com limite de crédito que não é positivo.")
    data = data.set_index("client_id")
    return data[~data.duplicated()]


def read_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    """O arquivo como veio da UCI, com os nomes originais das colunas."""
    if not path.is_file():
        raise CardsError("Falta a base da UCI: rode `uv run just dados`.")
    raw = pd.read_excel(path, header=1, engine="calamine")
    if len(raw) != EXPECTED_ROWS:
        raise CardsError(f"O arquivo da UCI tem {len(raw)} linhas; esperado {EXPECTED_ROWS}.")
    return raw


def load(path: Path = RAW_PATH) -> pd.DataFrame:
    return clean(read_raw(path))


def usage(data: pd.DataFrame, month: int = 1) -> pd.Series:
    """Parte do limite tomada pela fatura do mês (pode passar de 1; crédito a favor vira 0)."""
    return (data[f"bill_{month}"].clip(lower=0) / data["credit_limit"]).rename("usage")


def window_features(data: pd.DataFrame, months: tuple[int, ...]) -> pd.DataFrame:
    """As variáveis de uma janela de meses, do mais recente (`_0`) ao mais antigo.

    Os nomes não dizem o mês: a mesma janela, deslocada, serve ao modelo de endividamento.
    Aqui o uso pode ser negativo: crédito a favor do cliente é informação para o modelo. Só
    `usage()`, que mede a dívida, troca o negativo por 0.
    """
    out = {"credit_limit": data["credit_limit"].astype(float)}
    for lag, month in enumerate(months):
        out[f"status_{lag}"] = data[f"status_{month}"].astype(float)
        out[f"usage_{lag}"] = data[f"bill_{month}"] / data["credit_limit"]
        out[f"paid_share_{lag}"] = data[f"paid_{month}"] / data["credit_limit"]
    frame = pd.DataFrame(out, index=data.index)
    lags = range(len(months))
    status = frame[[f"status_{lag}" for lag in lags]]
    used = frame[[f"usage_{lag}" for lag in lags]]
    paid = frame[[f"paid_share_{lag}" for lag in lags]]
    frame["late_months"] = (status > 0).sum(axis=1).astype(float)
    frame["worst_status"] = status.max(axis=1)
    frame["usage_mean"] = used.mean(axis=1)
    frame["usage_change"] = used.iloc[:, 0] - used.iloc[:, -1]
    # Quanto da dívida média é paga por mês; quem não deve nada fica em 1 (paga tudo).
    owed = used.clip(lower=0).mean(axis=1)
    frame["paid_to_owed"] = np.where(owed > 0, paid.mean(axis=1) / owed.where(owed > 0), 1.0)
    frame["paid_to_owed"] = frame["paid_to_owed"].clip(upper=1.0)
    return frame


GROUPS = {
    "late": "Atraso recente",
    "usage": "Uso do limite",
    "paid": "Pagamentos baixos",
    "limit": "Limite de crédito",
}


def feature_group(column: str) -> str:
    """Grupo legível de cada variável, para somar as contribuições na explicação."""
    if column.startswith(("status", "late", "worst")):
        return "late"
    if column.startswith("usage"):
        return "usage"
    if column.startswith("paid"):
        return "paid"
    if column == "credit_limit":
        return "limit"
    raise KeyError(column)
