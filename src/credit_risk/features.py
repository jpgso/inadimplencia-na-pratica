"""Os conjuntos de variáveis, definidos só aqui e usados por todos os modelos.

- `cadastral`: o que o banco sabe do cliente sem olhar como ele paga;
- `cadastral_ultimo_mes`: o cadastro mais a situação de setembro, o último mês;
- `completo`: o cadastro mais os seis meses de comportamento (a hipótese H2 compara com o primeiro);
- `modelo_final`: o completo sem gênero, idade, escolaridade e estado civil (ADR-0004).
"""

from pathlib import Path

import pandas as pd

from credit_risk import FEATURES_PATH

ID = "client_id"
TARGET = "target"
SENSITIVE = ("sex", "education", "marriage", "age")
REGISTRATION = ("credit_limit", *SENSITIVE)
LAST_MONTH = ("status_0", "usage_0", "paid_share_0")
HISTORY = (
    *(f"{name}_{lag}" for lag in range(1, 6) for name in ("status", "usage", "paid_share")),
    "late_months",
    "worst_status",
    "usage_mean",
    "usage_change",
    "paid_to_owed",
)
BEHAVIOR = (*LAST_MONTH, *HISTORY)

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "cadastral": REGISTRATION,
    "cadastral_ultimo_mes": (*REGISTRATION, *LAST_MONTH),
    "completo": (*REGISTRATION, *BEHAVIOR),
    "modelo_final": ("credit_limit", *BEHAVIOR),
}

LABELS = {
    "credit_limit": "Limite de crédito",
    "sex": "Gênero",
    "education": "Escolaridade",
    "marriage": "Estado civil",
    "age": "Idade",
    "late_months": "Meses com atraso",
    "worst_status": "Pior atraso em seis meses",
    "usage_mean": "Uso médio do limite",
    "usage_change": "Mudança no uso do limite",
    "paid_to_owed": "Parte da dívida paga por mês",
}
_MONTHLY = {
    "status": "Situação",
    "usage": "Uso do limite",
    "paid_share": "Pagamento sobre o limite",
}
_MONTH = ("setembro", "agosto", "julho", "junho", "maio", "abril")


def label(column: str) -> str:
    """Nome legível de uma variável, para gráficos e relatórios."""
    if column in LABELS:
        return LABELS[column]
    name, _, lag = column.rpartition("_")
    return f"{_MONTHLY[name]} em {_MONTH[int(lag)]}"


def load(path: Path = FEATURES_PATH) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError("Faltam os dados: rode `uv run just dados`.")
    return pd.read_parquet(path).set_index(ID).sort_index()
