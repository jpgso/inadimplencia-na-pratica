"""Métricas de avaliação e intervalos por bootstrap pareado (ADR-0003).

Métricas principais: AUC-ROC, KS e Gini, todas sobre a ordenação dos escores.
Apoio: PR-AUC (precisão média, mais sensível à classe rara) e Brier (calibração).
A acurácia existe só para comparar com o TCC e sempre vem com `ACCURACY_WARNING`.

O bootstrap é pareado e estratificado: em cada sorteio, todos os modelos e todas as
métricas usam as mesmas linhas, e o número de inadimplentes e adimplentes não muda.
Assim a diferença entre dois modelos não carrega a sorte do sorteio.
"""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from sklearn import metrics as skm

from credit_risk import SEED

METRIC_NAMES: tuple[str, ...] = ("auc", "ks", "gini", "pr_auc", "brier", "accuracy")

ACCURACY_WARNING: str = (
    "Atenção: a base é desbalanceada, com cerca de 8% de inadimplentes. Um modelo que "
    "chuta sempre adimplente acerta cerca de 92% sem aprender nada. A acurácia aparece "
    "aqui só para comparar com os números do TCC; o modelo é julgado por AUC, KS e Gini."
)

N_BOOTSTRAP: int = 2000  # sorteios no teste final
N_BOOTSTRAP_OOF: int = 1000  # sorteios nas previsões fora da parte (validação cruzada)

# Métricas calculadas a partir da curva ROC: a curva é feita uma vez e serve às três.
_ROC_METRICS = frozenset({"auc", "ks", "gini"})


@dataclass(frozen=True)
class Interval:
    """Estimativa pontual (amostra inteira) e limites percentis do bootstrap."""

    estimate: float
    lower: float
    upper: float


@dataclass(frozen=True)
class PairedDifference:
    """Diferença `a - b` de uma métrica entre dois modelos, com os intervalos de cada um."""

    metric: str
    model_a: str
    model_b: str
    a: Interval
    b: Interval
    diff: Interval


@dataclass(frozen=True)
class BootstrapResult:
    """`intervals[modelo][métrica]` e as diferenças pareadas pedidas."""

    intervals: dict[str, dict[str, Interval]]
    differences: list[PairedDifference]


def _as_target(y_true: ArrayLike, require_both: bool = True) -> np.ndarray:
    y = np.asarray(y_true)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("O alvo precisa ser um vetor não vazio.")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("O alvo só pode ter os valores 0 e 1.")
    y = y.astype(int)
    if require_both and (y.min() == y.max()):
        raise ValueError("O alvo precisa ter as duas classes (0 e 1).")
    return y


def _as_score(y_score: ArrayLike, n: int) -> np.ndarray:
    s = np.asarray(y_score, dtype=float)
    if s.ndim != 1 or s.size != n:
        raise ValueError(f"O escore tem tamanho {s.size}, mas o alvo tem {n}.")
    if not np.isfinite(s).all():
        raise ValueError("O escore tem valor nulo ou infinito.")
    return s


def _check_metric_names(names: Sequence[str]) -> None:
    unknown = [n for n in names if n not in METRIC_NAMES]
    if unknown:
        raise ValueError(f"Métrica desconhecida: {unknown}. Use uma de {METRIC_NAMES}.")


def ks_statistic(y_true: ArrayLike, y_score: ArrayLike) -> float:
    """KS: maior distância entre as distribuições acumuladas de escore das duas classes.

    Na curva ROC, é o máximo de TPR - FPR: o corte em que o modelo mais separa
    inadimplentes (TPR) de adimplentes (FPR).
    """
    y = _as_target(y_true)
    fpr, tpr, _ = skm.roc_curve(y, _as_score(y_score, y.size))
    return float(np.max(tpr - fpr))


def gini_from_auc(auc: float) -> float:
    """Gini = 2 * AUC - 1: a AUC reescalada para 0 (aleatório) a 1 (perfeito)."""
    return 2 * auc - 1


def _metrics_unchecked(
    y: np.ndarray, s: np.ndarray, names: Sequence[str], threshold: float
) -> dict[str, float]:
    """Calcula as métricas pedidas sem validar de novo (usado dentro do bootstrap)."""
    out: dict[str, float] = {}
    if _ROC_METRICS.intersection(names):
        fpr, tpr, _ = skm.roc_curve(y, s)
        # Mesma regra do roc_auc_score: área pelos trapézios da curva ROC.
        auc = float(skm.auc(fpr, tpr))
        roc = {"auc": auc, "gini": gini_from_auc(auc), "ks": float(np.max(tpr - fpr))}
    for name in names:
        if name in _ROC_METRICS:
            out[name] = roc[name]
        elif name == "pr_auc":
            out[name] = float(skm.average_precision_score(y, s))
        elif name == "brier":
            out[name] = float(skm.brier_score_loss(y, s))
        else:  # accuracy
            # Mesmo critério do `predict` do scikit-learn: classe 1 se a probabilidade
            # passa do corte (estritamente maior).
            out[name] = float(np.mean((s > threshold).astype(int) == y))
    return out


def metric_value(name: str, y_true: ArrayLike, y_score: ArrayLike, threshold: float = 0.5) -> float:
    """Valor de uma métrica de `METRIC_NAMES`. `threshold` só afeta a acurácia."""
    _check_metric_names([name])
    y = _as_target(y_true)
    return _metrics_unchecked(y, _as_score(y_score, y.size), [name], threshold)[name]


def compute_metrics(
    y_true: ArrayLike, y_score: ArrayLike, threshold: float = 0.5
) -> dict[str, float]:
    """Todas as métricas de `METRIC_NAMES`. PR-AUC é a precisão média."""
    y = _as_target(y_true)
    return _metrics_unchecked(y, _as_score(y_score, y.size), METRIC_NAMES, threshold)


def majority_class_accuracy(y_true: ArrayLike) -> float:
    """Acurácia de chutar sempre a classe mais comum: a linha de base da acurácia."""
    y = _as_target(y_true, require_both=False)
    rate = float(np.mean(y))
    return max(rate, 1 - rate)


def iter_bootstrap_indices(
    y_true: ArrayLike, n_boot: int, seed: int = SEED
) -> Iterator[np.ndarray]:
    """Sorteios com reposição, feitos separadamente entre positivos e negativos.

    Cada sorteio mantém as contagens das duas classes. Os índices saem um sorteio por
    vez, sem montar a matriz inteira na memória.
    """
    y = _as_target(y_true, require_both=False)
    positives = np.flatnonzero(y == 1)
    negatives = np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield np.concatenate(
            [
                rng.choice(positives, size=positives.size, replace=True),
                rng.choice(negatives, size=negatives.size, replace=True),
            ]
        )


def _interval(estimate: float, draws: np.ndarray, alpha: float) -> Interval:
    lower, upper = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return Interval(float(estimate), float(lower), float(upper))


def paired_bootstrap(
    y_true: ArrayLike,
    scores: Mapping[str, ArrayLike],
    pairs: Sequence[tuple[str, str]],
    metrics: Sequence[str] = ("auc", "ks", "gini"),
    n_boot: int = N_BOOTSTRAP,
    seed: int = SEED,
    alpha: float = 0.05,
) -> BootstrapResult:
    """Intervalos de cada modelo e das diferenças `a - b` pelo bootstrap pareado.

    A estimativa pontual é a métrica na amostra inteira; os limites são os percentis
    `alpha/2` e `1 - alpha/2` dos sorteios. Em cada sorteio, todas as métricas de todos
    os modelos usam os mesmos índices: é isso que torna a diferença pareada.
    """
    metrics = list(metrics)
    _check_metric_names(metrics)
    y = _as_target(y_true)
    s_by_model = {name: _as_score(s, y.size) for name, s in scores.items()}
    for a, b in pairs:
        for model in (a, b):
            if model not in s_by_model:
                raise ValueError(f"Modelo desconhecido no par ({a}, {b}): {model}.")

    estimates = {model: _metrics_unchecked(y, s, metrics, 0.5) for model, s in s_by_model.items()}
    draws = {model: {m: np.empty(n_boot) for m in metrics} for model in s_by_model}
    for i, idx in enumerate(iter_bootstrap_indices(y, n_boot, seed)):
        y_draw = y[idx]
        for model, s in s_by_model.items():
            values = _metrics_unchecked(y_draw, s[idx], metrics, 0.5)
            for m in metrics:
                draws[model][m][i] = values[m]

    intervals = {
        model: {m: _interval(estimates[model][m], draws[model][m], alpha) for m in metrics}
        for model in s_by_model
    }
    differences = [
        PairedDifference(
            metric=m,
            model_a=a,
            model_b=b,
            a=intervals[a][m],
            b=intervals[b][m],
            diff=_interval(estimates[a][m] - estimates[b][m], draws[a][m] - draws[b][m], alpha),
        )
        for a, b in pairs
        for m in metrics
    ]
    return BootstrapResult(intervals=intervals, differences=differences)
