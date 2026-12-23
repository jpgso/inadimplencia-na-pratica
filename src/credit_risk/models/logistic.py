"""Regressão Logística: o modelo de referência do benchmark.

É o modelo mais simples que ainda usa todas as variáveis, e serve de régua para os outros
quatro: se um modelo mais complexo não passar dela, a complexidade não se paga.

Decisões:
- Pré-processamento da família linear (corte nos quantis 1% e 99%, mediana com indicador de
  nulo, padronização e one-hot), sempre dentro do `Pipeline`, ajustado só na parte de treino.
  A padronização importa aqui: a penalidade L2 trata todos os coeficientes na mesma escala.
- `class_weight="balanced"`: cada inadimplente pesa cerca de 3,5 vezes um adimplente, calculado
  pelo próprio scikit-learn com o alvo do `fit`, ou seja, só com a parte de treino (ADR-0002).
  Sem reamostragem: nenhuma linha é inventada nem descartada.
- `C` é o inverso da força da regularização. A busca testa 0,01 e 1,0 (ADR-0002); a
  primeira é a padrão e a mais forte, a escolhida quando as AUC empatam.
- `solver="lbfgs"` com `max_iter=2000`: o lbfgs é o padrão para penalidade L2 com
  colunas densas, e 2.000 iterações dão folga para convergir com `C=1,0`.
"""

from collections.abc import Mapping
from typing import Any

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from credit_risk.models import ModelSpec, no_fit_params
from credit_risk.preprocessing import ColumnKinds, make_linear_preprocessor


def build(kinds: ColumnKinds, params: Mapping[str, Any]) -> Pipeline:
    """Pipeline novo, sem ajuste: pré-processador linear seguido da Regressão Logística."""
    return Pipeline(
        [
            ("preprocess", make_linear_preprocessor(kinds)),
            (
                "model",
                LogisticRegression(
                    C=params["C"],
                    class_weight="balanced",
                    solver="lbfgs",
                    max_iter=2000,
                ),
            ),
        ]
    )


SPEC = ModelSpec(
    name="logistic",
    label="Regressão Logística",
    family="tradicional",
    build=build,
    search_space=({"C": 0.01}, {"C": 1.0}),
    fit_params=no_fit_params,
)
