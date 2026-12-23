"""Random Forest: o primeiro modelo de aprendizado de máquina do benchmark.

Centenas de árvores, cada uma treinada numa amostra diferente das linhas e olhando um
subconjunto das variáveis em cada corte; a probabilidade é a média dos votos. Captura
interações e relações não lineares sem que alguém precise escrevê-las.

Decisões:
- Pré-processamento da família de árvores (número intacto, texto em código ordinal), sempre
  dentro do `Pipeline`. Sem imputação: o scikit-learn 1.4+ aceita nulo no Random Forest e
  escolhe, em cada corte, para que lado o nulo vai. Sem padronização: escala não muda o corte.
- `class_weight="balanced_subsample"`: o peso de cada classe é recalculado na amostra de cada
  árvore, não uma vez para a base toda, e sai sempre do alvo do `fit`, ou seja, da parte de
  treino (ADR-0002). Sem reamostragem.
- `n_estimators=300`: depois de algumas centenas de árvores a média para de mudar; mais
  árvores só custam tempo.
- `max_samples=0.5`: cada árvore vê metade das linhas, o que corta o tempo pela metade sem
  perda relevante numa base deste tamanho e deixa as árvores mais diferentes entre si.
- `min_samples_leaf` de 20 ou 100: folhas com pelo menos esse número de clientes impedem
  que uma árvore decore casos isolados e deixam as probabilidades menos extremas.
- `max_features="sqrt"`: quantas variáveis cada corte pode olhar. Menos variáveis deixam as
  árvores mais diferentes entre si.
- `n_jobs` e `random_state=SEED`: resultado reproduzível.
"""

from collections.abc import Mapping
from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from credit_risk import SEED
from credit_risk.models import N_JOBS, ModelSpec, no_fit_params
from credit_risk.preprocessing import ColumnKinds, make_tree_preprocessor


def build(kinds: ColumnKinds, params: Mapping[str, Any]) -> Pipeline:
    """Pipeline novo, sem ajuste: pré-processador de árvores seguido do Random Forest."""
    return Pipeline(
        [
            ("preprocess", make_tree_preprocessor(kinds)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    max_samples=0.5,
                    class_weight="balanced_subsample",
                    n_jobs=N_JOBS,
                    random_state=SEED,
                    **params,
                ),
            ),
        ]
    )


SPEC = ModelSpec(
    name="random_forest",
    label="Random Forest",
    family="ml",
    build=build,
    search_space=(
        {"min_samples_leaf": 100, "max_features": "sqrt"},
        {"min_samples_leaf": 20, "max_features": "sqrt"},
    ),
    fit_params=no_fit_params,
)
