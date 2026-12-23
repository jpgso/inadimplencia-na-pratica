"""Simulador: um cliente digitado na tela passa pelo mesmo modelo do painel (ADR-0005).

Uso: python -m credit_risk.simulator   (ajusta e grava o modelo em models/)

O modelo vai no repositório, então o simulador abre num clone novo. Ele é o mesmo XGBoost avaliado
no teste: mesmas linhas de treino, mesma configuração e mesma semente.
"""

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost

from credit_risk import MODELS_DIR, cards, cards_model

MODEL_PATH = MODELS_DIR / "inadimplencia.json"
MONTHS = tuple(cards.MONTH_NAMES)  # 1 é setembro, o mês mais recente
STATUS = {
    "Sem uso": -2,
    "Pagou a fatura inteira": -1,
    "Pagou parte, sem atraso": 0,
    "1 mês de atraso": 1,
    "2 meses de atraso": 2,
    "3 meses de atraso": 3,
    "4 meses ou mais": 4,
}
MAX_LIMIT = 1_000_000
# Nomes neutros: aqui cada grupo pode aumentar ou reduzir o risco.
GROUP_LABELS = {
    "late": "Atrasos",
    "usage": "Uso do limite",
    "paid": "Pagamentos",
    "limit": "Limite de crédito",
}


@dataclass(frozen=True)
class Profile:
    """Um cliente inventado: limite e, por mês (setembro primeiro), situação, fatura e pagamento."""

    limit: float
    status: tuple[str, ...]
    bill: tuple[float, ...]
    paid: tuple[float, ...]


@dataclass(frozen=True)
class Result:
    probability: float
    band: str
    contributions: dict[str, float] = field(repr=False)  # log-chance, por grupo de variáveis


PROFILES = {
    "Paga tudo em dia": Profile(
        200_000,
        ("Pagou a fatura inteira",) * 6,
        (18_000, 15_000, 22_000, 17_000, 14_000, 19_000),
        (15_000, 22_000, 17_000, 14_000, 19_000, 16_000),
    ),
    "Usa quase todo o limite, sem atraso": Profile(
        50_000,
        ("Pagou parte, sem atraso",) * 6,
        (47_000, 46_000, 45_500, 44_000, 43_000, 41_000),
        (2_000, 2_000, 2_000, 1_800, 1_800, 1_700),
    ),
    "Começou a atrasar": Profile(
        80_000,
        ("2 meses de atraso", "2 meses de atraso", *("Pagou parte, sem atraso",) * 4),
        (62_000, 60_000, 57_000, 50_000, 46_000, 40_000),
        (0, 0, 2_500, 2_500, 2_000, 2_000),
    ),
}


def problems(profile: Profile) -> list[str]:
    """O que impede a conta, em frases para a tela; vazio quando está tudo certo."""
    found = []
    if not 0 < profile.limit <= MAX_LIMIT:
        found.append("O limite precisa ser maior que zero e de até NT$ 1 milhão.")
    values = (*profile.bill, *profile.paid)
    if len(values) != 2 * len(MONTHS) or not np.isfinite(np.array(values, dtype=float)).all():
        return [*found, "Preencha a fatura e o pagamento dos seis meses."]
    if any(status not in STATUS for status in profile.status):
        return [*found, "Escolha a situação dos seis meses."]
    if min(values) < 0:
        found.append("Faturas e pagamentos não podem ser negativos.")
    if profile.limit > 0 and max(profile.bill) > 1.5 * profile.limit:
        found.append("A fatura não pode passar de uma vez e meia o limite.")
    return found


def to_features(profile: Profile) -> pd.DataFrame:
    row: dict[str, float] = {"credit_limit": profile.limit}
    for i, month in enumerate(MONTHS):
        row[f"status_{month}"] = STATUS[profile.status[i]]
        row[f"bill_{month}"] = profile.bill[i]
        row[f"paid_{month}"] = profile.paid[i]
    return cards.window_features(pd.DataFrame([row]), cards_model.DEFAULT_WINDOW)


def load(path: Path = MODEL_PATH) -> xgboost.Booster:
    booster = xgboost.Booster()
    booster.load_model(path)
    return booster


def thresholds(path: Path = cards_model.CHOICE_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["tasks"]["default"]


def score(booster: xgboost.Booster, profile: Profile, block: dict) -> Result:
    X = to_features(profile)[booster.feature_names]
    matrix = xgboost.DMatrix(X)
    p = pd.Series(booster.predict(matrix).astype(float))
    values = booster.predict(matrix, pred_contribs=True)[0, :-1]
    by_group = pd.Series(values, index=X.columns).groupby(cards.feature_group).sum()
    return Result(
        probability=float(p[0]),
        band=str(cards_model.risk_band(p, block)[0]),
        contributions={GROUP_LABELS[g]: float(by_group[g]) for g in cards.GROUPS},
    )


def train(path: Path = MODEL_PATH) -> None:
    data = cards.load()
    train_ids, _ = cards_model.split_ids(data)
    X, y = cards_model.task_xy(data.loc[train_ids], "default")
    model = cards_model.fit(thresholds()["chosen"], X, y)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.named_steps["model"].get_booster().save_model(path)


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    try:
        train()
    except cards.CardsError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"Modelo gravado em {MODEL_PATH}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
