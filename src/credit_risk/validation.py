"""Validação cruzada aninhada, só nos 80% de treino (ADR-0002).

São 5 partes, repetidas 3 vezes com sorteios diferentes. Em cada rodada, a configuração do modelo é
escolhida por outra validação, de 3 partes, dentro das linhas de treino. A parte avaliada não
escolhe nada, e os 20% de teste não são lidos aqui.
"""

from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, train_test_split

from credit_risk import SEED, features, models
from credit_risk.metrics import auc

FOLDS, REPEATS, INNER_FOLDS = 5, 3, 3
TEST_SIZE = 0.20
Scorer = Callable[[pd.DataFrame, pd.Series, pd.DataFrame], tuple[np.ndarray, dict]]


def split_ids(frame: pd.DataFrame) -> tuple[pd.Index, pd.Index]:
    """Clientes de treino e de teste. O sorteio foi feito uma vez e não muda."""
    train, test = train_test_split(
        frame.index, test_size=TEST_SIZE, stratify=frame[features.TARGET], random_state=SEED
    )
    return train.sort_values(), test.sort_values()


def training_rows(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[split_ids(frame)[0]]


def folds(y: pd.Series, repeats: int = REPEATS) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """(repetição, linhas de treino, linhas avaliadas)."""
    for repeat in range(repeats):
        splitter = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED + repeat)
        for train, valid in splitter.split(y, y):
            yield repeat, train, valid


def tuned(name: str, configs: tuple[dict, ...] | None = None) -> Scorer:
    """Escolhe a configuração dentro do treino recebido, reajusta e pontua a parte avaliada."""
    configs = configs or models.MODELS[name].configs

    def score(X, y, X_valid):
        best = configs[0]
        if len(configs) > 1:
            inner = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=SEED)
            parts = list(inner.split(X, y))

            def mean_auc(config):
                results = []
                for a, b in parts:
                    model = models.fit(name, config, X.iloc[a], y.iloc[a])
                    results.append(auc(y.iloc[b], model.predict_proba(X.iloc[b])[:, 1]))
                return round(np.mean(results), 3)

            # No empate em três casas, `max` fica com a primeira, que é a mais simples.
            best = max(configs, key=mean_auc)
        p = models.fit(name, best, X, y).predict_proba(X_valid)[:, 1]
        return models.undo_weights(p, y.mean()), best

    return score


def cross_scores(
    jobs: dict[str, tuple[Scorer, pd.DataFrame]], y: pd.Series, n_jobs: int = -1
) -> tuple[pd.DataFrame, dict[str, list[dict]]]:
    """Chance de cada cliente, dada por um modelo que não o viu: uma linha por repetição."""
    parts = list(folds(y))

    def one(key, repeat, train, valid):
        scorer, X = jobs[key]
        return key, repeat, valid, *scorer(X.iloc[train], y.iloc[train], X.iloc[valid])

    done = Parallel(n_jobs=n_jobs)(delayed(one)(key, *part) for key in jobs for part in parts)
    scores = {key: np.full((REPEATS, len(y)), np.nan) for key in jobs}
    chosen: dict[str, list[dict]] = {key: [] for key in jobs}
    for key, repeat, valid, values, config in done:
        scores[key][repeat, valid] = values
        chosen[key].append(config)
    index = pd.MultiIndex.from_product([range(REPEATS), y.index], names=["repeat", features.ID])
    return pd.DataFrame({k: v.ravel() for k, v in scores.items()}, index=index), chosen
