"""Rede neural (MLP): o representante de redes neurais do benchmark.

Entra para testar H1 com uma família de modelos bem diferente das árvores. Em dados tabulares,
a `MLPClassifier` do scikit-learn basta; uma biblioteca de redes profundas não mudaria a
pergunta e pesaria na máquina local.

Decisões:
- Pré-processamento da família linear (corte nos quantis 1% e 99%, mediana com indicador de
  nulo, padronização e one-hot), sempre dentro do `Pipeline`, ajustado só na parte de treino.
  A rede precisa de entradas na mesma escala: o gradiente com colunas em escalas muito
  diferentes oscila e o treino demora ou não converge.
- Pesos de classe por `sample_weight` no `fit` (`balanced_sample_weight`), porque a
  `MLPClassifier` não tem `class_weight`. O peso é calculado com o alvo da parte de treino em
  cada `fit` (ADR-0002). Sem reamostragem.
- Parada antecipada: 10% da parte de treino (sorteados de forma estratificada pela própria
  `MLPClassifier`) decidem quando parar, depois de 5 épocas sem melhora. Essas linhas saem da
  parte de treino, nunca da validação, então não há vazamento. O critério de parada é a
  acurácia nesses 10%, ponderada pelos mesmos pesos; com pesos balanceados ela equivale à
  acurácia balanceada, que não é enganada pelo desbalanceamento como a acurácia simples.
- `max_iter=100` épocas é o teto; com a parada antecipada a rede costuma parar bem antes. Se
  bater no teto, `fit_warnings` avisa no resumo da execução.
- `batch_size=512` e `learning_rate_init=1e-3`: lotes grandes deixam cada época rápida; a
  taxa é a padrão do Adam.
- A busca (ADR-0002) testa uma camada de 64 neurônios e duas camadas (128, 64). A primeira
  configuração é a mais simples e a padrão.
"""

from collections.abc import Mapping
from typing import Any

from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from credit_risk import SEED
from credit_risk.models import ModelSpec, balanced_sample_weight
from credit_risk.preprocessing import ColumnKinds, make_linear_preprocessor


def build(kinds: ColumnKinds, params: Mapping[str, Any]) -> Pipeline:
    """Pipeline novo, sem ajuste: pré-processador linear seguido da MLP.

    `hidden_layer_sizes` vira tupla porque a configuração escolhida volta de um JSON, onde a
    tupla `(64,)` é gravada como a lista `[64]`.
    """
    return Pipeline(
        [
            ("preprocess", make_linear_preprocessor(kinds)),
            (
                "model",
                MLPClassifier(
                    hidden_layer_sizes=tuple(params["hidden_layer_sizes"]),
                    alpha=params["alpha"],
                    activation="relu",
                    solver="adam",
                    batch_size=512,
                    learning_rate_init=1e-3,
                    max_iter=100,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=5,
                    random_state=SEED,
                ),
            ),
        ]
    )


def fit_warnings(pipeline: Pipeline) -> list[str]:
    """Avisa quando a rede parou no limite de épocas, e não pela parada antecipada."""
    model = pipeline.named_steps["model"]
    if model.n_iter_ >= model.max_iter:
        return [
            f"MLP parou no limite de {model.max_iter} épocas sem convergir "
            "(ver ConvergenceWarning no log)."
        ]
    return []


SPEC = ModelSpec(
    name="mlp",
    label="Rede neural (MLP)",
    family="ml",
    build=build,
    search_space=(
        {"hidden_layer_sizes": (64,), "alpha": 0.01},
        {"hidden_layer_sizes": (128, 64), "alpha": 0.01},
    ),
    fit_params=balanced_sample_weight,
    warnings=fit_warnings,
)
