"""Cinco modelos, três conjuntos de variáveis e a resposta de H1 e H2 (ADR-0002 e ADR-0003).

Uso: python -m credit_risk.benchmark

Validação cruzada aninhada, só nos 80% de treino da divisão do projeto: 5 partes, repetidas 3
vezes com sorteios diferentes. Em cada rodada, a configuração do modelo é escolhida por outra
validação, de 3 partes, dentro das linhas de treino. A parte avaliada não escolhe nada.

Os 20% de teste não são lidos aqui: já foram abertos para os modelos do painel (ADR-0002).
"""

import argparse
import json
import sys
import warnings
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, train_test_split

from credit_risk import DATA_DIR, REPORTS_DIR, SEED, features, hypotheses
from credit_risk.evaluate import compute_metrics
from credit_risk.models import FREE_SCORECARD, MODEL_NAMES, TRADITIONAL_MODELS, get_model_spec
from credit_risk.preprocessing import column_kinds

FOLDS, REPEATS, INNER_FOLDS = 5, 3, 3
TEST_SIZE = 0.20
N_BOOTSTRAP = 1_000
MAIN_ML = "xgboost"
SETS = ("cadastral", "cadastral_ultimo_mes", "completo")
METRICS = ("auc", "ks", "gini", "pr_auc", "brier", "accuracy")
SCORES_PATH = DATA_DIR / "predictions" / "benchmark.parquet"
RESULTS_PATH = REPORTS_DIR / "benchmark.json"
Scorer = Callable[[pd.DataFrame, pd.Series, pd.DataFrame], tuple[np.ndarray, dict]]


def training_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Os 80% de treino, com o mesmo sorteio de `cards_model.split_ids` (há um teste disso)."""
    train, _ = train_test_split(
        frame.index, test_size=TEST_SIZE, stratify=frame[features.TARGET], random_state=SEED
    )
    return frame.loc[train.sort_values()]


def folds(y: pd.Series) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """(repetição, parte, linhas de treino, linhas avaliadas)."""
    for repeat in range(REPEATS):
        splitter = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED + repeat)
        for fold, (train, valid) in enumerate(splitter.split(y, y)):
            yield repeat, fold, train, valid


def fit_spec(name: str, params: dict, X: pd.DataFrame, y: pd.Series):
    spec = get_model_spec(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # avisos de convergência e de versão das bibliotecas
        return spec.build(column_kinds(X), params).fit(X, y, **spec.fit_params(y))


def tuned_scorer(name: str) -> Scorer:
    """Escolhe a configuração dentro do treino recebido, reajusta e pontua a parte avaliada."""

    def score(X, y, X_valid):
        space = get_model_spec(name).search_space
        inner = list(StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=SEED).split(X, y))
        means = [
            np.mean(
                [
                    fast_auc(
                        y.to_numpy()[b],
                        fit_spec(name, params, X.iloc[a], y.iloc[a]).predict_proba(X.iloc[b])[:, 1],
                    )
                    for a, b in inner
                ]
            )
            for params in space
        ]
        # No empate (três casas), fica a primeira, que é a mais simples.
        best = max(range(len(space)), key=lambda i: (round(means[i], 3), -i))
        model = fit_spec(name, space[best], X, y)
        return model.predict_proba(X_valid)[:, 1], dict(space[best])

    return score


def cross_scores(
    jobs: dict[str, tuple[Scorer, pd.DataFrame]], y: pd.Series, n_jobs: int = -1
) -> tuple[pd.DataFrame, dict[str, list[dict]]]:
    """Escore de cada cliente fora do treino: uma coluna por modelo, uma linha por repetição."""
    parts = list(folds(y))

    def one(key, repeat, train, valid):
        scorer, X = jobs[key]
        values, params = scorer(X.iloc[train], y.iloc[train], X.iloc[valid])
        return key, repeat, valid, values, params

    done = Parallel(n_jobs=n_jobs)(
        delayed(one)(key, repeat, train, valid) for key in jobs for repeat, _, train, valid in parts
    )
    n = len(y)
    scores = {key: np.full((REPEATS, n), np.nan) for key in jobs}
    chosen: dict[str, list[dict]] = {key: [] for key in jobs}
    for key, repeat, valid, values, params in done:
        scores[key][repeat, valid] = values
        chosen[key].append(params)
    index = pd.MultiIndex.from_product([range(REPEATS), y.index], names=["repeat", features.ID])
    return pd.DataFrame({k: v.ravel() for k, v in scores.items()}, index=index), chosen


def fast_auc(y: np.ndarray, score: np.ndarray) -> float:
    """AUC pelos postos, com o posto médio nos empates."""
    _, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    positives = int(y.sum())
    negatives = len(y) - positives
    return float((ranks[y == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def bootstrap_auc(
    scores: pd.DataFrame, y: pd.Series, n_boot: int = N_BOOTSTRAP, n_jobs: int = -1
) -> pd.DataFrame:
    """AUC de cada modelo em cada sorteio de clientes: a linha 0 é a amostra inteira.

    A AUC é a média das repetições. Os clientes sorteados são os mesmos em todos os modelos, então
    a diferença entre duas colunas é pareada. O sorteio mantém o número de inadimplentes.
    """
    target = y.to_numpy()
    good, bad = np.flatnonzero(target == 0), np.flatnonzero(target == 1)
    values = {key: scores[key].to_numpy().reshape(-1, len(target)) for key in scores}
    seeds = np.random.SeedSequence(SEED).spawn(n_boot)

    def draw(seed) -> list[float]:
        if seed is None:
            rows = np.arange(len(target))
        else:
            rng = np.random.default_rng(seed)
            rows = np.concatenate([rng.choice(good, good.size), rng.choice(bad, bad.size)])
        y_draw = target[rows]
        return [np.mean([fast_auc(y_draw, r[rows]) for r in v]) for v in values.values()]

    table = Parallel(n_jobs=n_jobs, batch_size=25)(delayed(draw)(s) for s in [None, *seeds])
    return pd.DataFrame(table, columns=list(values))


def difference(boot: pd.DataFrame, a: str, b: str) -> hypotheses.Difference:
    diff = boot[a] - boot[b]
    lower, upper = np.percentile(diff[1:], [2.5, 97.5])
    return hypotheses.Difference(float(diff[0]), float(lower), float(upper))


def rounded(diff: hypotheses.Difference) -> dict[str, float]:
    return {
        "diff": round(diff.estimate, 4),
        "lower": round(diff.lower, 4),
        "upper": round(diff.upper, 4),
    }


def mean_metrics(scores: pd.Series, y: pd.Series) -> dict[str, float]:
    per_repeat = [compute_metrics(y, part.to_numpy()) for _, part in scores.groupby(level=0)]
    return {m: round(float(np.mean([r[m] for r in per_repeat])), 4) for m in METRICS}


def key(model: str, feature_set: str) -> str:
    return f"{model}__{feature_set}"


def summarize(scores: pd.DataFrame, chosen: dict, y: pd.Series, boot: pd.DataFrame) -> dict:
    models = {}
    for column in scores:
        lower, upper = np.percentile(boot[column][1:], [2.5, 97.5])
        configs = [json.dumps(c, sort_keys=True) for c in chosen[column]]
        models[column] = mean_metrics(scores[column], y) | {
            "auc_interval": [round(float(lower), 4), round(float(upper), 4)],
            "configs": {c: configs.count(c) for c in sorted(set(configs))},
        }
    full = {m: key(m, "completo") for m in MODEL_NAMES}
    free = key(FREE_SCORECARD, "completo")
    # O Scorecard mudou depois dos resultados: a H1 tem de valer também contra o antigo (ADR-0006).
    main = [difference(boot, full[MAIN_ML], c) for c in (*map(full.get, TRADITIONAL_MODELS), free)]
    h1_all = {
        f"{ml} - {t}": rounded(difference(boot, full[ml], full[t]))
        for ml in MODEL_NAMES
        if ml not in TRADITIONAL_MODELS
        for t in TRADITIONAL_MODELS
    }

    def gains(base: str) -> tuple[list[hypotheses.Difference], dict]:
        diffs = {m: difference(boot, full[m], key(m, base)) for m in MODEL_NAMES}
        return list(diffs.values()), {
            m: rounded(d)
            | {
                "relative_gini": round(
                    hypotheses.relative_gini_gain(boot[full[m]][0], boot[key(m, base)][0]), 4
                )
            }
            for m, d in diffs.items()
        }

    behavior, behavior_table = gains("cadastral")
    history, history_table = gains("cadastral_ultimo_mes")
    return {
        "protocol": {
            "clients": len(y),
            "default_rate": round(float(y.mean()), 4),
            "folds": FOLDS,
            "repeats": REPEATS,
            "inner_folds": INNER_FOLDS,
            "bootstrap": N_BOOTSTRAP,
            "seed": SEED,
            "majority_accuracy": round(float(1 - y.mean()), 4),
        },
        "models": models,
        "h1": {
            "verdict": hypotheses.h1(main),
            "differences": h1_all,
            "against_free_scorecard": rounded(main[-1]),
            "cost_of_sign_rule": rounded(difference(boot, free, full["scorecard"])),
        },
        "h2": {
            "verdict": hypotheses.h2(behavior),
            "behavior_over_registration": behavior_table,
            "history_verdict": hypotheses.h2(history),
            "history_over_last_month": history_table,
        },
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def run(frame: pd.DataFrame, sets: Sequence[str] = SETS, models: Sequence[str] = MODEL_NAMES):
    train = training_rows(frame)
    y = train[features.TARGET]
    jobs = {
        key(m, s): (tuned_scorer(m), train[list(features.FEATURE_SETS[s])])
        for s in sets
        for m in models
    }
    free = key(FREE_SCORECARD, "completo")
    jobs[free] = (tuned_scorer(FREE_SCORECARD), train[list(features.FEATURE_SETS["completo"])])
    scores, chosen = cross_scores(jobs, y)
    return scores, chosen, y


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    try:
        frame = features.load()
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    scores, chosen, y = run(frame)
    SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(SCORES_PATH)
    result = summarize(scores, chosen, y, bootstrap_auc(scores, y))
    write_json(RESULTS_PATH, result)
    print(f"H1: {result['h1']['verdict']}. H2: {result['h2']['verdict']}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
