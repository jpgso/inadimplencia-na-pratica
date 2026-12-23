"""XGBoost: árvores de gradiente, o candidato mais forte do lado de aprendizado de máquina.

Cada árvore nova corrige o erro das anteriores. Em dados tabulares de crédito costuma ser o
modelo a bater, por isso é ele que acompanha a Regressão Logística nas análises de apoio.

Este arquivo se chama `xgboost.py` dentro do pacote `credit_risk.models`. Com import absoluto,
`from xgboost import XGBClassifier` carrega a biblioteca instalada, não este módulo.

Decisões:
- Pré-processamento da família de árvores: o número passa intacto (a escala não muda o corte de
  uma árvore, e o XGBoost aprende para que lado mandar o nulo) e o texto vira código ordinal.
  Nada de imputação nem de codificação pelo alvo (ADR-0002).
- Peso por linha (`sample_weight`), calculado em cada `fit` com o alvo da parte de treino. Um
  `scale_pos_weight` fixo no código teria de ser calculado antes, com dados de fora do `fit`.
- `tree_method="hist"`: agrupa cada variável em faixas antes de procurar cortes; é o método
  rápido para centenas de milhares de linhas, e o resultado praticamente não muda.
- `learning_rate=0.05` com 200 ou 400 árvores: passos pequenos e muitas árvores generalizam
  melhor que passos grandes e poucas árvores.
- `subsample=0.8` e `colsample_bytree=0.5`: cada árvore vê 80% das linhas e metade das colunas,
  o que reduz a correlação entre árvores e o sobreajuste.
- `min_child_weight=5` e `reg_lambda=1.0`: uma folha precisa de peso mínimo para existir, e os
  valores das folhas são encolhidos. Com o peso de classe, uma folha com um único inadimplente
  já pesa mais que um bom pagador, então o limite é baixo de propósito.
- A busca compara árvores rasas (3 níveis, 200) com mais fundas (4 níveis, 400). A primeira
  configuração é a mais simples e a escolhida quando as AUC empatam.
- `random_state=SEED` torna o sorteio de linhas e colunas reproduzível.
"""

from collections.abc import Mapping
from typing import Any

from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from credit_risk import SEED
from credit_risk.models import N_JOBS, ModelSpec, balanced_sample_weight
from credit_risk.preprocessing import ColumnKinds, make_tree_preprocessor


def build(kinds: ColumnKinds, params: Mapping[str, Any]) -> Pipeline:
    """Pipeline novo, sem ajuste: pré-processador das árvores seguido do XGBoost."""
    return Pipeline(
        [
            ("preprocess", make_tree_preprocessor(kinds)),
            (
                "model",
                XGBClassifier(
                    tree_method="hist",
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.5,
                    min_child_weight=5,
                    reg_lambda=1.0,
                    eval_metric="auc",
                    n_jobs=N_JOBS,
                    random_state=SEED,
                    verbosity=0,
                    **params,
                ),
            ),
        ]
    )


SPEC = ModelSpec(
    name="xgboost",
    label="XGBoost",
    family="ml",
    build=build,
    search_space=(
        {"max_depth": 3, "n_estimators": 200},
        {"max_depth": 4, "n_estimators": 400},
    ),
    fit_params=balanced_sample_weight,
)
