"""Métricas e intervalos de confiança, usados por todas as análises."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, brier_score_loss, roc_curve

from credit_risk import SEED
from credit_risk.hypotheses import Difference

N_BOOTSTRAP = 1_000


def auc(y: np.ndarray, score: np.ndarray) -> float:
    """Chance de um inadimplente ter nota maior que um bom pagador; empate conta meio.

    Pelos postos, em vez da curva ROC: os intervalos repetem esta conta milhares de vezes.
    """
    y = np.asarray(y)
    _, inverse, counts = np.unique(np.asarray(score), return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    bad = int(y.sum())
    good = len(y) - bad
    return float((ranks[y == 1].sum() - bad * (bad + 1) / 2) / (bad * good))


def summary(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    fpr, tpr, _ = roc_curve(y, p)
    area = auc(y, p)
    return {
        "auc": area,
        "ks": float(np.max(tpr - fpr)),
        "gini": 2 * area - 1,
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "accuracy": float(np.mean((np.asarray(p) > 0.5) == np.asarray(y))),
    }


def mean_summary(scores: pd.Series, y: pd.Series) -> dict[str, float]:
    parts = [summary(y.to_numpy(), part.to_numpy()) for _, part in scores.groupby(level=0)]
    return {name: round(float(np.mean([p[name] for p in parts])), 4) for name in parts[0]}


def resample(y: np.ndarray, seed) -> np.ndarray:
    """Sorteio de clientes com reposição que mantém o número de inadimplentes."""
    rng = np.random.default_rng(seed)
    good, bad = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    return np.concatenate([rng.choice(good, good.size), rng.choice(bad, bad.size)])


def bootstrap_auc(
    scores: pd.DataFrame, y: pd.Series, n_boot: int = N_BOOTSTRAP, n_jobs: int = -1
) -> pd.DataFrame:
    """AUC de cada modelo em cada sorteio; a linha 0 é a amostra inteira.

    Todos os modelos recebem os mesmos sorteios, então a diferença entre duas colunas é pareada.
    """
    target = y.to_numpy()
    values = {key: scores[key].to_numpy().reshape(-1, len(target)) for key in scores}

    def draw(seed) -> list[float]:
        rows = np.arange(len(target)) if seed is None else resample(target, seed)
        return [np.mean([auc(target[rows], r[rows]) for r in v]) for v in values.values()]

    seeds = [None, *np.random.SeedSequence(SEED).spawn(n_boot)]
    table = Parallel(n_jobs=n_jobs, batch_size=25)(delayed(draw)(s) for s in seeds)
    return pd.DataFrame(table, columns=list(values))


def interval(draws: np.ndarray, places: int = 4) -> list[float]:
    return [round(float(v), places) for v in np.percentile(draws, [2.5, 97.5])]


def difference(boot: pd.DataFrame, a: str, b: str) -> Difference:
    diff = boot[a] - boot[b]
    return Difference(float(diff[0]), *map(float, np.percentile(diff[1:], [2.5, 97.5])))


def rounded(diff: Difference) -> dict[str, float]:
    return {
        "diff": round(diff.estimate, 4),
        "lower": round(diff.lower, 4),
        "upper": round(diff.upper, 4),
    }
