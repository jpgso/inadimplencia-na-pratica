"""Registro dos cinco modelos do benchmark.

Cada modelo mora em `credit_risk/models/<nome>.py` e expõe `SPEC: ModelSpec`. O registro só
importa o módulo pelo nome: assim os modelos são escritos em paralelo, cada um no seu arquivo,
sem que ninguém precise editar uma lista central.

O `Pipeline` de todo modelo tem os passos `preprocess` (exceto o Scorecard, que faz o próprio
binning) e `model`. O nome fixo permite passar `model__sample_weight` da mesma forma a todos.
"""

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from credit_risk.preprocessing import ColumnKinds

# Quem paraleliza é a validação cruzada, um processo por parte: dentro do modelo, um núcleo.
N_JOBS = 1

MODEL_NAMES: tuple[str, ...] = ("scorecard", "logistic", "random_forest", "xgboost", "mlp")
TRADITIONAL_MODELS: tuple[str, ...] = ("scorecard", "logistic")
FREE_SCORECARD = "scorecard_livre"  # referência sem a regra de sinal (ADR-0006)
ML_MODELS: tuple[str, ...] = ("random_forest", "xgboost", "mlp")


@dataclass(frozen=True)
class ModelSpec:
    """Tudo o que a validação cruzada precisa saber de um modelo.

    `build` recebe os tipos das colunas e uma configuração e devolve um `Pipeline` novo, sem
    ajuste. `search_space` traz as configurações da busca; a primeira é a padrão e a mais
    simples, porque a escolha prefere a mais simples quando as AUC empatam (ADR-0002).
    `fit_params` recebe o alvo da parte de treino e devolve os argumentos do `fit` (os pesos de
    classe, calculados só com esse alvo). `warnings` lê o modelo ajustado e devolve avisos.
    """

    name: str
    label: str
    family: Literal["tradicional", "ml"]
    build: Callable[[ColumnKinds, Mapping[str, Any]], Pipeline]
    search_space: tuple[Mapping[str, Any], ...]
    fit_params: Callable[[pd.Series], dict[str, Any]]
    warnings: Callable[[Pipeline], list[str]] | None = None


def no_fit_params(y: pd.Series) -> dict[str, Any]:
    """Para modelos que recebem o peso de classe no próprio construtor."""
    return {}


def balanced_sample_weight(y: pd.Series) -> dict[str, np.ndarray]:
    """Peso de cada linha inversamente proporcional à frequência da classe dela.

    Calculado com o alvo da parte de treino: com 22% de inadimplentes, cada um pesa cerca de 3,5
    vezes um adimplente, e as duas classes passam a somar o mesmo peso. Não cria nem apaga linhas.
    """
    return {"model__sample_weight": compute_sample_weight("balanced", y)}


def get_model_spec(name: str) -> ModelSpec:
    """Importa `credit_risk.models.<name>` e devolve o `SPEC` dele."""
    if name not in (*MODEL_NAMES, FREE_SCORECARD):
        raise KeyError(f"Modelo desconhecido: '{name}'. Use um de {', '.join(MODEL_NAMES)}.")
    if name == FREE_SCORECARD:
        return importlib.import_module(f"{__name__}.scorecard").FREE_SPEC
    module_name = f"{__name__}.{name}"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name != module_name:
            raise  # falta uma dependência do modelo, não o modelo
        raise KeyError(
            f"O modelo '{name}' ainda não foi implementado (falta {module_name})."
        ) from None
    return module.SPEC
