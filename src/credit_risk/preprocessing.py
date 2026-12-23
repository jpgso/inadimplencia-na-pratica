"""Pré-processadores por família de modelo (ADR-0002).

Tudo o que é aprendido dos dados (limites de corte,
mediana, média e desvio, categorias conhecidas) fica aqui, em transformadores do
scikit-learn que vão dentro do `Pipeline` de cada modelo. Assim, na validação cruzada, o
`fit` do `Pipeline` vê só as quatro partes de treino e a parte de validação não influencia
nenhuma estatística.

- Lineares (Regressão Logística e MLP): corte nos percentis 1 e 99, mediana com indicador
  de nulo e padronização; texto vira one-hot, com o nulo como categoria própria.
- Árvores (Random Forest e XGBoost): número passa como está (o nulo continua nulo) e texto
  vira código ordinal (categoria nova vira -1, nulo vira -2).
- Scorecard: o binning do `optbinning` faz o próprio tratamento, fora deste módulo.
"""

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api import types as pd_types
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted, validate_data

MISSING_CATEGORY = "__ausente__"
UNKNOWN_CODE = -1  # categoria que não apareceu no treino
MISSING_CODE = -2  # texto nulo


@dataclass(frozen=True)
class ColumnKinds:
    """Colunas numéricas e de texto, na ordem em que aparecem em X."""

    numeric: tuple[str, ...]
    categorical: tuple[str, ...]


def column_kinds(X: pd.DataFrame) -> ColumnKinds:
    """Separa as colunas pelo tipo, nunca por uma estatística dos dados.

    Texto (`object`, `string`, `category`) é categórica; número é numérica. Qualquer outro
    tipo levanta TypeError: uma data, por exemplo, precisaria de uma decisão própria.
    """
    numeric: list[str] = []
    categorical: list[str] = []
    for column, dtype in X.dtypes.items():
        if isinstance(dtype, pd.CategoricalDtype) or pd_types.is_string_dtype(dtype):
            categorical.append(column)
        elif pd_types.is_numeric_dtype(dtype):
            numeric.append(column)
        else:
            raise TypeError(f"A coluna '{column}' tem tipo sem família definida: {dtype}.")
    return ColumnKinds(numeric=tuple(numeric), categorical=tuple(categorical))


class QuantileClipper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Corta cada coluna entre os quantis `lower` e `upper` aprendidos no `fit`.

    Nulos são ignorados no cálculo e preservados na saída (a imputação vem depois). Uma
    coluna sem nenhum valor no `fit` não é cortada.
    """

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        if not 0 <= self.lower < self.upper <= 1:
            raise ValueError(
                f"Quantis inválidos: lower={self.lower}, upper={self.upper}; "
                "use 0 <= lower < upper <= 1."
            )
        values = validate_data(self, X, dtype=np.float64, ensure_all_finite="allow-nan")
        # Coluna toda nula dá quantil nulo e um aviso do NumPy; o `transform` não a corta.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.lower_bounds_ = np.nanquantile(values, self.lower, axis=0)
            self.upper_bounds_ = np.nanquantile(values, self.upper, axis=0)
        return self

    def transform(self, X):
        check_is_fitted(self)
        values = validate_data(
            self, X, dtype=np.float64, ensure_all_finite="allow-nan", reset=False, copy=True
        )
        lower = np.where(np.isnan(self.lower_bounds_), -np.inf, self.lower_bounds_)
        upper = np.where(np.isnan(self.upper_bounds_), np.inf, self.upper_bounds_)
        return np.clip(values, lower, upper)  # np.clip mantém o nulo como nulo


def make_linear_preprocessor(kinds: ColumnKinds) -> ColumnTransformer:
    """Pré-processador da Regressão Logística e da MLP, sem ajuste."""
    numeric = Pipeline(
        [
            # O corte vem antes da mediana e da escala: uma fatura enorme não pode
            # dominar a média e o desvio da padronização.
            ("clip", QuantileClipper(lower=0.01, upper=0.99)),
            # O indicador devolve a informação "não tinha valor", que a mediana apagaria.
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value=MISSING_CATEGORY)),
            # Categorias com menos de 0,5% do treino viram uma só; categoria nova vai para
            # ela (ou para nenhuma coluna, se o treino não tiver categoria rara).
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=0.005,
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, list(kinds.numeric)),
            ("categorical", categorical, list(kinds.categorical)),
        ],
        remainder="drop",
    )


def make_tree_preprocessor(kinds: ColumnKinds) -> ColumnTransformer:
    """Pré-processador do Random Forest e do XGBoost, sem ajuste.

    A escala não importa para uma árvore e as duas aceitam nulo: o número passa intacto.
    O texto vira código ordinal; a codificação pelo alvo foi descartada por usar o alvo
    para criar a variável (ADR-0002).
    """
    return ColumnTransformer(
        [
            ("numeric", "passthrough", list(kinds.numeric)),
            (
                "categorical",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=UNKNOWN_CODE,
                    encoded_missing_value=MISSING_CODE,
                ),
                list(kinds.categorical),
            ),
        ],
        remainder="drop",
    )
