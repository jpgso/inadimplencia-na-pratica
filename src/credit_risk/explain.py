"""Explicações do modelo final, a ficha de pontos e a resposta de H3 (ADR-0003 e ADR-0008).

O XGBoost traz o cálculo exato dos valores SHAP para árvores: a chance de cada cliente vira uma
soma, com uma parcela por variável, na escala de log-chance.
"""

from itertools import combinations

import numpy as np
import pandas as pd
import xgboost
from scipy.stats import spearmanr

from credit_risk import REPORTS_DIR, features, final_model, hypotheses, metrics, write_json
from credit_risk.data import write_table
from credit_risk.models import FREE_SCORECARD, MODELS
from credit_risk.scorecard import Scorecard, chance
from credit_risk.validation import cross_scores, folds, training_rows, tuned

TOP = 10
CARD_SIZE = MODELS["scorecard"].configs[-1]["max_variables"]
POINTS_PATH = REPORTS_DIR / "scorecard_pontos.csv"
SHAP_PATH = final_model.SCORES_PATH.with_name("shap.parquet")


def shap_values(model: xgboost.XGBClassifier, X: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Parcela de cada variável por cliente e o maior erro da soma contra a saída do modelo."""
    booster, data = model.get_booster(), xgboost.DMatrix(X)
    parts = booster.predict(data, pred_contribs=True)  # a última coluna é o ponto de partida
    margin = booster.predict(data, output_margin=True)
    error = float(np.abs(parts.sum(axis=1) - margin).max())
    return pd.DataFrame(parts[:, :-1], index=X.index, columns=X.columns), error


def importance(values: pd.DataFrame) -> pd.Series:
    return values.abs().mean().sort_values(ascending=False)


def stability(rankings: list[pd.Series], top: int = TOP) -> dict[str, float]:
    """Quanto as variáveis mais importantes se repetem de um treino para outro."""
    pairs = list(combinations(rankings, 2))
    overlap = [len(set(a.index[:top]) & set(b.index[:top])) / top for a, b in pairs]
    ranks = [spearmanr(a, b.reindex(a.index)).statistic for a, b in pairs]
    return {
        "mean_overlap": round(float(np.mean(overlap)), 4),
        "min_overlap": round(float(np.min(overlap)), 4),
        "mean_rank_correlation": round(float(np.mean(ranks)), 4),
    }


def explain_folds(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Explica cada cliente com o modelo que não o viu, na primeira repetição."""
    parts, errors = [], []
    for _, train, valid in folds(y, repeats=1):
        model = final_model.build(list(X)).fit(X.iloc[train], y.iloc[train])
        values, error = shap_values(model, X.iloc[valid])
        parts.append(values)
        errors.append(error)
    quality = {
        "additivity_error": float(f"{max(errors):.2g}"),
        "stability": stability([importance(part) for part in parts]),
    }
    return pd.concat(parts).sort_index(), quality


def printed_card(X: pd.DataFrame, y: pd.Series, X_valid: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """A ficha como a pessoa usa: soma de pontos inteiros, sem casas decimais."""
    card = Scorecard(CARD_SIZE).fit(X, y)
    return chance(card.points(X_valid), card.odds_at_zero()), {"variables": card.variables_}


def run(train: pd.DataFrame, n_boot: int = metrics.N_BOOTSTRAP):
    X, y = train[final_model.COLUMNS], train[features.TARGET]
    scores, chosen = cross_scores(
        {
            "final": (final_model.scorer(), X),
            "scorecard": (tuned("scorecard"), X),
            FREE_SCORECARD: (tuned(FREE_SCORECARD, ({"max_variables": None},)), X),
            "printed_card": (printed_card, X),
        },
        y,
    )
    boot = metrics.bootstrap_auc(scores, y, n_boot)
    rivals = ("scorecard", FREE_SCORECARD)
    gains = {name: metrics.difference(boot, "final", name) for name in rivals}
    # A regra vale contra o rival mais forte, mesmo que ele não seja o Scorecard publicado.
    smallest = min(gains.values(), key=lambda d: d.lower)
    values, quality = explain_folds(X, y)
    ranking = importance(values)
    groups = ranking.groupby(features.group).sum() / ranking.sum()
    picked = pd.Series([v for c in chosen["printed_card"] for v in c["variables"]])
    card = Scorecard(CARD_SIZE).fit(X, y)
    result = {
        "models": {
            name: metrics.mean_summary(scores[name], y)
            | {"auc_interval": metrics.interval(boot[name][1:])}
            for name in scores
        },
        "h3": {
            "verdict": hypotheses.h3(
                smallest, quality["additivity_error"], quality["stability"]["mean_overlap"]
            ),
            "gains": {name: metrics.rounded(d) for name, d in gains.items()},
        }
        | quality,
        "importance": {c: round(float(v / ranking.sum()), 4) for c, v in ranking.items()},
        "group_importance": {g: round(float(groups[g]), 4) for g in features.GROUPS},
        "card": {
            "variables": card.variables_,
            "odds_at_zero": round(card.odds_at_zero(), 4),
            # Em quantos dos 15 treinos cada variável foi escolhida.
            "times_chosen": {str(k): int(v) for k, v in picked.value_counts().items()},
        },
    }
    return result, card.points_table(), values


def main() -> None:
    result, points, values = run(training_rows(features.load()))
    points.to_csv(POINTS_PATH, index=False, lineterminator="\n")
    write_table(values, SHAP_PATH)
    write_json(REPORTS_DIR / "explicacoes.json", result)
    print(f"H3: {result['h3']['verdict']}.")


if __name__ == "__main__":
    main()
