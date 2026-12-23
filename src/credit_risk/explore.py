"""Exploração da base: qualidade, alvo e força de cada variável (ADR-0001).

Uso: python -m credit_risk.explore

O que olha o alvo usa só os 80% de treino. A conferência de qualidade usa a base inteira.
"""

import argparse
import sys

import pandas as pd

from credit_risk import REPORTS_DIR, benchmark, cards, cards_model, features, leakage

RESULTS_PATH = REPORTS_DIR / "exploracao.json"
MIN_GROUP = cards_model.MIN_GROUP


def quality(raw: pd.DataFrame, clean: pd.DataFrame) -> dict:
    status = clean[[f"status_{m}" for m in cards.MONTHS]]
    return {
        "raw_rows": len(raw),
        "clients": len(clean),
        "duplicates": len(raw) - len(clean),
        "missing_values": int(raw.isna().sum().sum()),
        "undocumented_education": int(clean["education"].isin([0, 5, 6]).sum()),
        "undocumented_marriage": int((clean["marriage"] == 0).sum()),
        # O dicionário da UCI só define -1 (pagou em dia) e 1 a 9 (meses de atraso).
        "undocumented_status_share": round(float(status.isin([-2, 0]).to_numpy().mean()), 4),
        "one_month_late": {
            cards.MONTH_NAMES[m]: int((clean[f"status_{m}"] == 1).sum()) for m in cards.MONTHS
        },
    }


def rate_table(group: pd.Series, y: pd.Series) -> list[dict]:
    """Inadimplência por grupo; grupos com menos de 100 clientes ficam de fora."""
    table = y.groupby(group, observed=True).agg(["size", "mean"])
    return [
        {"group": str(g), "clients": int(row["size"]), "default_rate": round(float(row["mean"]), 4)}
        for g, row in table.iterrows()
        if row["size"] >= MIN_GROUP
    ]


def single_auc(train: pd.DataFrame) -> dict[str, float]:
    """AUC de cada variável sozinha: ordena a força e denuncia vazamento."""
    X = train[list(features.FEATURE_SETS["completo"])]
    y = train[features.TARGET]
    numeric = X.select_dtypes("number").astype(float)
    return {c: round(float(v), 4) for c, v in cards_model.single_feature_auc(numeric, y).items()}


def run(raw: pd.DataFrame, frame: pd.DataFrame) -> dict:
    clean = cards.clean(raw)
    train = benchmark.training_rows(frame)
    y = train[features.TARGET]
    late = train["late_months"].astype(int)
    usage = pd.cut(
        train["usage_0"],
        [-float("inf"), 0, 0.3, 0.8, float("inf")],
        labels=["Sem dívida", "Até 30%", "30% a 80%", "Mais de 80%"],
    )
    strength = single_auc(train)
    if max(strength.values()) > leakage.AUC_LIMIT:
        raise RuntimeError("Uma variável sozinha prevê demais: procure vazamento.")
    return {
        "quality": quality(raw, clean),
        "training_clients": len(train),
        "default_rate": round(float(y.mean()), 4),
        "by_late_months": rate_table(late, y),
        "by_usage": rate_table(usage, y),
        "single_auc": strength,
    }


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    try:
        result = run(cards.read_raw(), features.load())
    except (FileNotFoundError, cards.CardsError) as error:
        print(error, file=sys.stderr)
        return 1
    benchmark.write_json(RESULTS_PATH, result)
    print(f"{result['quality']['clients']} clientes conferidos.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
