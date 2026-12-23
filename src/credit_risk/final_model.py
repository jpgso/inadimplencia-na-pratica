"""Os dois modelos da página: quem não paga em outubro e quem chega a 80% do limite (ADR-0008).

Nenhum dos dois recebe gênero, idade, escolaridade ou estado civil. Nas variáveis de atraso, a
chance só pode subir. Tudo sai da validação cruzada: cada cliente é pontuado por um modelo que não
o viu.
"""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from credit_risk import DATA_DIR, REPORTS_DIR, features, metrics, write_json
from credit_risk.data import write_table
from credit_risk.models import boosted_trees
from credit_risk.validation import Scorer, cross_scores, folds, split_ids

COLUMNS = list(features.FEATURE_SETS["modelo_final"])
DEBT_COLUMNS = list(features.FEATURE_SETS["endividamento"])
PARAMS = {"max_depth": 4, "n_estimators": 250, "min_child_weight": 10}
HIGH_USAGE = 0.8  # a partir daqui a página chama o cliente de endividado
SCORES_PATH = DATA_DIR / "predictions" / "final.parquet"
DEBT_PATH = DATA_DIR / "predictions" / "debt.parquet"


def build(columns: list[str], coherent: bool = True) -> XGBClassifier:
    """Sem pesos de classe: esta chance multiplica dinheiro, então precisa valer como chance."""
    rising = [c for c in columns if features.measures_delay(c)] if coherent else None
    return boosted_trees(rising, **PARAMS)


def scorer(coherent: bool = True) -> Scorer:
    def score(X, y, X_valid):
        model = build(list(X), coherent).fit(X, y)
        return model.predict_proba(X_valid)[:, 1], {}

    return score


def worsen(X: pd.DataFrame, lag: int) -> pd.DataFrame:
    """Os mesmos clientes com um mês a mais de atraso em um dos seis meses."""
    status = [f"status_{i}" for i in range(6)]
    X = X.copy()
    X[status[lag]] = X[status[lag]].clip(lower=0) + 1
    X["late_months"] = (X[status] > 0).sum(axis=1).astype(float)
    X["worst_status"] = X[status].max(axis=1)
    return X


def contradictions(model: XGBClassifier, X: pd.DataFrame) -> dict[str, float]:
    """Entre os clientes já atrasados no mês, a parte cuja chance cai se esse atraso piorar."""
    before = model.predict_proba(X)[:, 1]
    result = {}
    for lag, month in enumerate(features.MONTHS):
        late = (X[f"status_{lag}"] > 0).to_numpy()
        after = model.predict_proba(worsen(X, lag))[:, 1]
        result[month] = round(float(np.mean(after[late] < before[late] - 1e-7)), 4)
    return result


def debt_scores(past: pd.DataFrame, today: pd.DataFrame) -> pd.DataFrame:
    """Chance de usar 80% ou mais do limite: em setembro, para conferir, e em dezembro."""
    y = past[features.TARGET]
    scores = pd.DataFrame(index=past.index, columns=["september", "december"], dtype=float)
    for _, train, valid in folds(y, repeats=1):
        model = build(DEBT_COLUMNS).fit(past.iloc[train][DEBT_COLUMNS], y.iloc[train])
        for column, frame in (("september", past), ("december", today)):
            scores.iloc[valid, scores.columns.get_loc(column)] = model.predict_proba(
                frame.iloc[valid][DEBT_COLUMNS]
            )[:, 1]
    return scores


def debt_report(past: pd.DataFrame, scores: pd.DataFrame) -> dict:
    y, p, june = past[features.TARGET], scores["september"], past["usage_0"]
    everyone = pd.Series(True, index=y.index)

    def block(rows: pd.Series) -> dict[str, float]:
        return {
            "clients": int(rows.sum()),
            "rate": round(float(y[rows].mean()), 4),
            "auc": round(metrics.auc(y[rows], p[rows]), 4),
            "auc_repeating_june": round(metrics.auc(y[rows], june[rows]), 4),
        }

    return {"everyone": block(everyone), "not_yet_in_debt": block(june < HIGH_USAGE)}


def run(frame: pd.DataFrame, n_boot: int = metrics.N_BOOTSTRAP) -> tuple[dict, pd.DataFrame]:
    X, y = frame[COLUMNS], frame[features.TARGET]
    scores, _ = cross_scores({"final": (scorer(), X), "free": (scorer(coherent=False), X)}, y)
    boot = metrics.bootstrap_auc(scores, y, n_boot)
    models = {"final": build(COLUMNS).fit(X, y), "free": build(COLUMNS, False).fit(X, y)}
    result = {
        "clients": len(y),
        "default_rate": round(float(y.mean()), 4),
        "variables": len(COLUMNS),
        "models": {
            name: metrics.mean_summary(scores[name], y)
            | {
                "auc_interval": metrics.interval(boot[name][1:]),
                "contradictions": contradictions(model, X),
            }
            for name, model in models.items()
        },
        "cost_of_coherence": metrics.rounded(metrics.difference(boot, "final", "free")),
    }
    return result, scores


def main() -> None:
    frame = features.load()
    train_ids, _ = split_ids(frame)
    result, scores = run(frame.loc[train_ids])
    past, today = (features.load(t).loc[train_ids] for t in ("debt_training", "debt_today"))
    debt = debt_scores(past, today)
    write_table(scores, SCORES_PATH)
    write_table(debt, DEBT_PATH)
    write_json(REPORTS_DIR / "modelo_final.json", result | {"debt": debt_report(past, debt)})
    print(f"AUC de {result['models']['final']['auc']} na validação cruzada.")


if __name__ == "__main__":
    main()
