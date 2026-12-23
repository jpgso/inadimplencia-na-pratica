"""Os conjuntos de variáveis, definidos só aqui e usados por todos os modelos.

- `cadastral`: o que o banco sabe do cliente sem olhar como ele paga;
- `cadastral_ultimo_mes`: o cadastro mais a situação de setembro, o último mês;
- `completo`: o cadastro mais os seis meses de comportamento (a H2 compara com o primeiro);
- `modelo_final`: o completo sem gênero, idade, escolaridade e estado civil (ADR-0004);
- `endividamento`: as mesmas variáveis do modelo final, em uma janela de três meses.
"""

import pandas as pd

from credit_risk import DATA_DIR
from credit_risk.data import read_table

ID = "client_id"
TARGET = "target"
SENSITIVE = ("sex", "education", "marriage", "age")
REGISTRATION = ("credit_limit", *SENSITIVE)
LAST_MONTH = ("status_0", "usage_0", "paid_share_0")
SUMMARY = ("late_months", "worst_status", "usage_mean", "usage_change", "paid_to_owed")


def monthly(lags: range) -> tuple[str, ...]:
    return tuple(f"{name}_{lag}" for lag in lags for name in ("status", "usage", "paid_share"))


BEHAVIOR = (*LAST_MONTH, *monthly(range(1, 6)), *SUMMARY)

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "cadastral": REGISTRATION,
    "cadastral_ultimo_mes": (*REGISTRATION, *LAST_MONTH),
    "completo": (*REGISTRATION, *BEHAVIOR),
    "modelo_final": ("credit_limit", *BEHAVIOR),
    "endividamento": ("credit_limit", *monthly(range(3)), *SUMMARY),
}

MONTHS = ("setembro", "agosto", "julho", "junho", "maio", "abril")
# Os assuntos em que o extrato do cliente junta as 24 variáveis do modelo final.
GROUPS = ("september", "delays", "usage", "payments", "limit")
# Quando a variável cresce, a chance de não pagar só pode subir (1) ou só pode cair (-1). Uso e
# tamanho do limite ficam livres: neles, a relação dos dados não é reta (ADR-0008).
DIRECTION = {"september": 1, "delays": 1, "payments": -1}


def group(column: str) -> str:
    if column == "status_0":
        return "september"
    if column.startswith("status") or column in ("late_months", "worst_status"):
        return "delays"
    if column.startswith("usage"):
        return "usage"
    return "payments" if column.startswith("paid") else "limit"


def load(table: str = "default_risk") -> pd.DataFrame:
    return read_table(DATA_DIR / "gold" / f"{table}.parquet").set_index(ID).sort_index()
