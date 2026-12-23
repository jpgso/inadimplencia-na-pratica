"""Os dois modelos da página: quem não paga em outubro e quem chega a 80% do limite (ADR-0008).

Nenhum dos dois recebe gênero, idade, escolaridade ou estado civil. No primeiro, a chance nunca cai
quando um atraso piora nem sobe quando um pagamento aumenta. Tudo sai da validação cruzada: cada
cliente é pontuado por um modelo que não o viu.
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
EXTRA_PAYMENT = 0.1  # em parte do limite
SCORES_PATH = DATA_DIR / "predictions" / "final.parquet"
DEBT_PATH = DATA_DIR / "predictions" / "debt.parquet"


def build(columns: list[str], coherent: bool = True) -> XGBClassifier:
    """Sem pesos de classe: esta chance multiplica dinheiro, então precisa valer como chance."""
    directions = {c: features.DIRECTION.get(features.group(c), 0) for c in columns}
    return boosted_trees(directions if coherent else None, **PARAMS)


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


def pay_more(X: pd.DataFrame, lag: int) -> pd.DataFrame:
    """Os mesmos clientes com 10% do limite pagos a mais em um dos seis meses."""
    owed = X[[f"usage_{i}" for i in range(6)]].clip(lower=0).mean(axis=1)
    X = X.copy()
    X[f"paid_share_{lag}"] += EXTRA_PAYMENT
    X["paid_to_owed"] = (X["paid_to_owed"] + EXTRA_PAYMENT / 6 / owed).clip(upper=1)
    return X


def contradictions(model: XGBClassifier, X: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Por mês, a parte dos clientes cuja chance vai para o lado errado.

    `delay`: entre os já atrasados, a chance cai se o atraso piora. `payment`: entre os que ainda
    deviam 10% do limite, a chance sobe se eles pagam esses 10%.
    """
    before = model.predict_proba(X)[:, 1]

    def share(clients: pd.Series, changed: pd.DataFrame, wrong: int) -> float:
        change = (model.predict_proba(changed)[:, 1] - before)[clients.to_numpy()]
        return round(float(np.mean(wrong * change > 1e-7)), 4)

    result = {"delay": {}, "payment": {}}
    for lag, month in enumerate(features.MONTHS):
        late, owing = X[f"status_{lag}"] > 0, X[f"usage_{lag}"] >= EXTRA_PAYMENT
        result["delay"][month] = share(late, worsen(X, lag), wrong=-1)
        result["payment"][month] = share(owing, pay_more(X, lag), wrong=1)
    return result


def debt_scores(past: pd.DataFrame, today: pd.DataFrame) -> pd.DataFrame:
    """Chance de usar 80% ou mais do limite: em setembro, para conferir, e em dezembro."""
    y = past[features.TARGET]
    scores = pd.DataFrame(index=past.index, columns=["september", "december"], dtype=float)
    for _, train, valid in folds(y, repeats=1):
        model = build(DEBT_COLUMNS, coherent=False)
        model.fit(past.iloc[train][DEBT_COLUMNS], y.iloc[train])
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
