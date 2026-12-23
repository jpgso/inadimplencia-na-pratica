"""Os cinco modelos do benchmark. Cada um tem duas configurações: a primeira é a mais simples."""

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    QuantileTransformer,
    StandardScaler,
)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from credit_risk import SEED
from credit_risk.scorecard import Scorecard

TREES = {"n_jobs": 1, "random_state": SEED}  # quem usa os núcleos é a validação cruzada


class Clip(TransformerMixin, BaseEstimator):
    """Corta cada coluna nos percentis 1 e 99 do treino: uma fatura enorme não muda a escala."""

    def fit(self, X, y=None):
        self.low_, self.high_ = np.quantile(X, [0.01, 0.99], axis=0)
        return self

    def transform(self, X):
        return np.clip(X, self.low_, self.high_)


def pipeline(numbers, texts, model) -> Pipeline:
    numeric = make_column_selector(dtype_include="number")
    other = make_column_selector(dtype_exclude="number")
    columns = ColumnTransformer([("numbers", numbers, numeric), ("texts", texts, other)])
    return Pipeline([("prepare", columns), ("model", model)])


def one_hot() -> OneHotEncoder:
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def ordinal() -> OrdinalEncoder:
    return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)


def scorecard(max_variables: int | None) -> Pipeline:
    return Pipeline([("model", Scorecard(max_variables))])


def logistic(C: float) -> Pipeline:
    # Faturas e pagamentos são muito assimétricos: vale a posição de cada um entre os clientes.
    ranks = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=SEED)
    return pipeline(ranks, one_hot(), LogisticRegression(C=C, max_iter=2000))


def random_forest(min_samples_leaf: int) -> Pipeline:
    forest = RandomForestClassifier(
        n_estimators=300, max_samples=0.5, min_samples_leaf=min_samples_leaf, **TREES
    )
    return pipeline("passthrough", ordinal(), forest)


def boosted_trees(columns=None, **params) -> XGBClassifier:
    """XGBoost com passos pequenos. `columns` são as variáveis em que o risco só pode subir."""
    rising = {c: 1 for c in columns} if columns else None
    return XGBClassifier(
        tree_method="hist",
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.5,
        monotone_constraints=rising,
        **TREES,
        **params,
    )


def xgboost(max_depth: int, n_estimators: int) -> Pipeline:
    trees = boosted_trees(max_depth=max_depth, n_estimators=n_estimators, min_child_weight=5)
    return pipeline("passthrough", ordinal(), trees)


def neural_network(layers: tuple[int, ...], alpha: float) -> Pipeline:
    network = MLPClassifier(
        layers, alpha=alpha, batch_size=512, max_iter=100, early_stopping=True,
        n_iter_no_change=5, random_state=SEED,
    )  # fmt: skip
    return pipeline(Pipeline([("clip", Clip()), ("scale", StandardScaler())]), one_hot(), network)


@dataclass(frozen=True)
class Model:
    label: str
    build: Callable[..., Pipeline]
    configs: tuple[dict, ...]


FREE_SCORECARD = "scorecard_livre"  # a primeira versão, que aceitava pontos invertidos (ADR-0006)
TRADITIONAL = ("scorecard", "logistic")
MODELS: dict[str, Model] = {
    "scorecard": Model("Scorecard", scorecard, ({"max_variables": 3}, {"max_variables": 5})),
    "logistic": Model("Regressão Logística", logistic, ({"C": 0.01}, {"C": 1.0})),
    "random_forest": Model(
        "Random Forest", random_forest, ({"min_samples_leaf": 100}, {"min_samples_leaf": 20})
    ),
    "xgboost": Model(
        "XGBoost",
        xgboost,
        ({"max_depth": 3, "n_estimators": 200}, {"max_depth": 4, "n_estimators": 400}),
    ),
    "mlp": Model(
        "Rede neural",
        neural_network,
        ({"layers": (64,), "alpha": 0.01}, {"layers": (128, 64), "alpha": 1.0}),
    ),
}


def fit(name: str, config: dict, X: pd.DataFrame, y: pd.Series) -> Pipeline:
    """Treina com pesos de classe: bons e maus pagadores somam o mesmo peso, sem reamostragem."""
    build = scorecard if name == FREE_SCORECARD else MODELS[name].build
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # avisos de convergência da rede e da logística
        return build(**config).fit(X, y, model__sample_weight=compute_sample_weight("balanced", y))


def undo_weights(p: np.ndarray, rate: float) -> np.ndarray:
    """Devolve à chance prevista a taxa real: com pesos, o modelo aprende como se fosse 50%."""
    weighted = np.asarray(p, dtype=float) * rate / (1 - rate)
    return weighted / (weighted + 1 - p)
