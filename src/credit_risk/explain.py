"""Explicações do modelo final com SHAP e a resposta de H3 (ADR-0003 e ADR-0004).

Uso: python -m credit_risk.explain

Tudo é medido na validação cruzada dos 80% de treino: cada cliente é explicado por um modelo que
não o viu. O Scorecard com as mesmas variáveis é o comparador transparente.
"""

import argparse
import sys
from itertools import combinations

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

from credit_risk import REPORTS_DIR, benchmark, cards_model, features, hypotheses
from credit_risk.models import FREE_SCORECARD, scorecard

FINAL_MODEL = "xgboost"  # o candidato escolhido para o painel, sem pesos de classe
TOP = 10
CLIENT_QUANTILES = {"A": 0.10, "B": 0.80, "C": 0.97}
RESULTS_PATH = REPORTS_DIR / "explicacoes.json"
POINTS_PATH = REPORTS_DIR / "scorecard_pontos.csv"
SHAP_PATH = benchmark.SCORES_PATH.with_name("shap.parquet")
SCORES_PATH = benchmark.SCORES_PATH.with_name("h3.parquet")
FINAL_COLUMNS = list(features.FEATURE_SETS["modelo_final"])


def final_scorer(X: pd.DataFrame, y: pd.Series, X_valid: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """O modelo do painel, em uma linha de execução: quem paraleliza são as rodadas."""
    model = cards_model.build(FINAL_MODEL).set_params(model__n_jobs=1).fit(X, y)
    return model.predict_proba(X_valid)[:, 1], {}


def shap_values(model, X: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    """Contribuições em log-chance, valor de base e maior erro da soma contra a saída do modelo."""
    estimator = model.named_steps["model"]
    explainer = shap.TreeExplainer(estimator)
    values = explainer.shap_values(X)
    base = float(np.ravel(explainer.expected_value)[0])
    margin = estimator.predict(X, output_margin=True)
    error = float(np.abs(values.sum(axis=1) + base - margin).max())
    return pd.DataFrame(values, index=X.index, columns=X.columns), base, error


def importance(values: pd.DataFrame) -> pd.Series:
    """Tamanho médio da contribuição de cada variável, da maior para a menor."""
    return values.abs().mean().sort_values(ascending=False)


def stability(rankings: list[pd.Series], top: int = TOP) -> dict[str, float]:
    """Quanto as listas de variáveis mais importantes se repetem de um treino para outro."""
    pairs = list(combinations(rankings, 2))
    overlap = [len(set(a.index[:top]) & set(b.index[:top])) / top for a, b in pairs]
    ranks = [spearmanr(a, b.reindex(a.index)).statistic for a, b in pairs]
    return {
        "mean_overlap": round(float(np.mean(overlap)), 4),
        "min_overlap": round(float(np.min(overlap)), 4),
        "mean_rank_correlation": round(float(np.mean(ranks)), 4),
    }


def pick_clients(score: pd.Series) -> dict[str, int]:
    """O cliente mais perto de cada ponto da distribuição de risco: por regra, não à mão."""
    return {
        name: int((score - score.quantile(q)).abs().sort_index().idxmin())
        for name, q in CLIENT_QUANTILES.items()
    }


def inverted_variables(points: pd.DataFrame) -> list[str]:
    """Variáveis em que faixas mais seguras valem menos pontos: a tabela contradiz os dados.

    Acontece quando variáveis parecidas entram juntas e os coeficientes se compensam. Medida
    acrescentada depois dos resultados; não entra na regra de H3.
    """
    known = points[points["bin"] != "Ausente"]
    return [
        str(name)
        for name, part in known.groupby("variable")
        if len(part) > 1 and np.corrcoef(part["woe"], part["points"])[0, 1] < 0
    ]


def explain_folds(X: pd.DataFrame, y: pd.Series) -> dict:
    """Explica cada cliente com o modelo da parte em que ele ficou de fora (1ª repetição)."""
    values, scores, rankings, errors = [], [], [], []
    for repeat, _, train, valid in benchmark.folds(y):
        if repeat:
            break
        model = cards_model.fit(FINAL_MODEL, X.iloc[train], y.iloc[train])
        part, _, error = shap_values(model, X.iloc[valid])
        values.append(part)
        scores.append(pd.Series(model.predict_proba(X.iloc[valid])[:, 1], index=X.index[valid]))
        rankings.append(importance(part))
        errors.append(error)
    return {
        "values": pd.concat(values).sort_index(),
        "scores": pd.concat(scores).sort_index(),
        "additivity_error": max(errors),
        "stability": stability(rankings),
    }


def client_reasons(values: pd.Series, row: pd.Series, k: int = 5) -> list[dict]:
    top = values.reindex(values.abs().sort_values(ascending=False).index[:k])
    return [
        {"feature": c, "value": round(float(row[c]), 4), "contribution": round(float(v), 4)}
        for c, v in top.items()
    ]


def run(frame: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = benchmark.training_rows(frame)
    X, y = train[FINAL_COLUMNS], train[features.TARGET]
    scores, chosen = benchmark.cross_scores(
        {
            "final": (final_scorer, X),
            "scorecard": (benchmark.tuned_scorer("scorecard"), X),
            FREE_SCORECARD: (benchmark.tuned_scorer(FREE_SCORECARD), X),
        },
        y,
    )
    boot = benchmark.bootstrap_auc(scores, y)
    # O Scorecard mudou depois dos resultados: vale a menor das vantagens (ADR-0006).
    diffs = {n: benchmark.difference(boot, "final", n) for n in ("scorecard", FREE_SCORECARD)}
    diff = min(diffs.values(), key=lambda d: d.lower)
    explained = explain_folds(X, y)
    ranking = importance(explained["values"])
    # A tabela publicada usa a configuração mais escolhida, ajustada no treino todo.
    params = max(scorecard.SPEC.search_space, key=chosen["scorecard"].count)
    points = scorecard.points_table(benchmark.fit_spec("scorecard", params, X, y))
    result = {
        "metrics": {name: benchmark.mean_metrics(scores[name], y) for name in scores},
        "h3": {
            "verdict": hypotheses.h3(
                diff, explained["additivity_error"], explained["stability"]["mean_overlap"]
            ),
            "differences": {n: benchmark.rounded(d) for n, d in diffs.items()},
            "additivity_error": float(f"{explained['additivity_error']:.2g}"),
            "stability": explained["stability"],
        },
        "scorecard_table": {
            "variables": int(points["variable"].nunique()),
            "inverted": inverted_variables(points),
        },
        "importance": {
            c: {"mean_abs": round(float(v), 4), "share": round(float(v / ranking.sum()), 4)}
            for c, v in ranking.items()
        },
        "clients": {
            name: {
                "score": round(float(explained["scores"][client]), 4),
                "defaulted": int(y[client]),
                "reasons": client_reasons(explained["values"].loc[client], X.loc[client]),
            }
            for name, client in pick_clients(explained["scores"]).items()
        },
    }
    return result, points, explained["values"], scores


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    try:
        frame = features.load()
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    result, points, values, scores = run(frame)
    SHAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    values.to_parquet(SHAP_PATH)
    scores.to_parquet(SCORES_PATH)
    points.to_csv(POINTS_PATH, index=False, lineterminator="\n")
    benchmark.write_json(RESULTS_PATH, result)
    print(f"H3: {result['h3']['verdict']}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
