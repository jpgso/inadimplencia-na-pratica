"""Scorecard: o modelo tradicional de crédito, com binning WoE, seleção por IV e pontos por faixa.

Cada variável é cortada em faixas; cada faixa vira o seu WoE (peso da evidência) e uma Regressão
Logística combina os WoE. No fim, os coeficientes viram pontos inteiros por faixa: a nota de
um cliente é a soma dos pontos das faixas em que ele cai, e uma pessoa refaz a conta com a
tabela de `points_table` na mão.

Decisões:
- O binning fica dentro do `Scorecard`, que é o único passo (`model`) do `Pipeline`: as faixas,
  o WoE e o IV são calculados com o alvo. Calculados uma vez na base toda, a validação veria
  faixas desenhadas com o próprio alvo e o Scorecard pareceria melhor do que é. Dentro do
  `Pipeline`, cada parte de treino desenha as próprias faixas.
- Sem pré-processador: o binning já trata extremos (viram a faixa da ponta), nulos (faixa
  própria) e texto (faixas de categorias). Por isso não há passo `preprocess`.
- Faixas: até 20 pré-faixas com ao menos 5% das linhas cada, depois unidas pelo `optbinning`
  enquanto isso não piora o IV. Faixas com 5% ou mais são estáveis o bastante para que o
  WoE de uma não dependa de meia dúzia de clientes.
- Tendência monotônica automática nas numéricas (`monotonic_trend="auto_asc_desc"`): o
  `optbinning` escolhe entre crescente e decrescente, nunca pico ou vale. Uma faixa do meio
  com risco maior que as duas vizinhas costuma ser ruído, e é difícil de explicar a um cliente.
- Seleção por IV (Information Value): entram só as variáveis com IV de ao menos 0,02
  (`IV_MIN`, abaixo disso o poder preditivo é desprezível na régua usual de crédito) e, entre
  elas, as `max_variables` de maior IV. A busca testa 15 e 30.
- Sem pontos invertidos (ADR-0006): variáveis parecidas juntas fazem a regressão compensar uma com
  a outra, e faixas mais seguras passam a valer menos pontos. Dentro do `fit`, sai a variável de
  pior sinal até todas concordarem com os dados. `FREE_SPEC` é a versão sem essa regra, mantida
  só para comparação.
- IV acima de 0,5 (`IV_SUSPICIOUS`) é bom demais para crédito e costuma ser vazamento:
  `fit_warnings` leva a variável para as notas do resumo do treino.
- Nulos usam o WoE observado na própria faixa de ausentes (`metric_missing="empirical"`): em
  crédito a falta de informação costuma dizer algo (quem não informou um dado, por
  exemplo). O padrão do `optbinning` trataria todo nulo como risco médio (WoE zero).
- Categoria nunca vista no treino: WoE zero (risco médio) na probabilidade e, no escore, os
  pontos da linha "Ausente", que é como o `optbinning` a indexa.
- `class_weight="balanced"` na Regressão Logística, calculado no `fit`, só com a parte de
  treino (ADR-0002). O WoE e o IV não mudam com o peso de classe, porque usam a proporção
  dentro de cada classe; o peso muda o intercepto e os coeficientes.
- Pontos na escala `pdo_odds`: 600 pontos na chance 50 para 1 e mais 20 pontos a cada vez que
  a chance dobra (PDO, "points to double the odds"). Com `reverse_scorecard=False` (padrão do
  `optbinning`), os pontos são `-(coeficiente x WoE + intercepto / n) x fator + base / n`:
  como o WoE do `optbinning` é `ln(% de adimplentes / % de inadimplentes)`, faixa de menor
  risco tem WoE maior e ganha mais pontos. Mais pontos significa menor risco, a convenção do
  mercado. Com os pesos de classe, a chance da escala é a do modelo ponderado, não a real: a
  nota ordena os clientes, mas 600 pontos não quer dizer chance real de 50 para 1.
- `rounding=True`: os pontos de cada faixa são arredondados para inteiros no próprio
  `Scorecard`, e o escore dele passa a ser exatamente a soma dos pontos da tabela. A
  probabilidade usada nas métricas continua vindo da Regressão Logística, sem arredondamento.
"""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
from optbinning import BinningProcess, Scorecard
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from credit_risk.models import ModelSpec, no_fit_params
from credit_risk.preprocessing import ColumnKinds

IV_MIN: float = 0.02
IV_SUSPICIOUS: float = 0.5
MISSING_LABEL = "Ausente"


def _regression() -> LogisticRegression:
    return LogisticRegression(class_weight="balanced", max_iter=1000)


def _card(numeric: list[str], categorical: list[str], max_variables: int) -> Scorecard:
    binning_process = BinningProcess(
        variable_names=numeric + categorical,
        categorical_variables=categorical,
        selection_criteria={"iv": {"min": IV_MIN, "strategy": "highest", "top": max_variables}},
        max_n_prebins=20,
        min_prebin_size=0.05,
        binning_fit_params={column: {"monotonic_trend": "auto_asc_desc"} for column in numeric},
        binning_transform_params={
            column: {"metric_missing": "empirical"} for column in numeric + categorical
        },
    )
    return Scorecard(
        binning_process=binning_process,
        estimator=_regression(),
        scaling_method="pdo_odds",
        scaling_method_params={"pdo": 20, "odds": 50, "scorecard_points": 600},
        reverse_scorecard=False,
        rounding=True,
    )


def consistent_variables(woe: pd.DataFrame, y: pd.Series) -> list[str]:
    """Tira, uma a uma, a variável de pior sinal até nenhuma ficar invertida.

    O WoE é maior nas faixas seguras, então o coeficiente para o risco tem de ser negativo.
    """
    kept = list(woe.columns)
    while len(kept) > 1:
        coefficients = _regression().fit(woe[kept], y).coef_[0]
        worst = int(np.argmax(coefficients))
        if coefficients[worst] < 0:
            break
        kept.pop(worst)
    return kept


class ConsistentScorecard(ClassifierMixin, BaseEstimator):
    """Scorecard só com variáveis cujos pontos seguem os dados (ADR-0006)."""

    def __init__(self, numeric=(), categorical=(), max_variables=15):
        self.numeric = numeric
        self.categorical = categorical
        self.max_variables = max_variables

    def fit(self, X: pd.DataFrame, y: pd.Series):
        first = _card(list(self.numeric), list(self.categorical), self.max_variables)
        process = first.binning_process.fit(X, y)
        kept = consistent_variables(process.transform(X, metric="woe"), y)
        self.variables_ = kept
        self.card_ = _card(
            [c for c in self.numeric if c in kept],
            [c for c in self.categorical if c in kept],
            self.max_variables,
        ).fit(X[self._columns()], y)
        self.classes_ = np.array([0, 1])
        return self

    def _columns(self) -> list[str]:
        return [c for c in (*self.numeric, *self.categorical) if c in self.variables_]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.card_.predict_proba(X[self._columns()])

    def score_points(self, X: pd.DataFrame) -> np.ndarray:
        return self.card_.score(X[self._columns()])


def build(kinds: ColumnKinds, params: Mapping[str, Any]) -> Pipeline:
    """Pipeline novo, sem ajuste, com um único passo: o Scorecard com o próprio binning."""
    model = ConsistentScorecard(tuple(kinds.numeric), tuple(kinds.categorical), **params)
    return Pipeline([("model", model)])


def build_free(kinds: ColumnKinds, params: Mapping[str, Any]) -> Pipeline:
    """A primeira versão, que aceita pontos invertidos."""
    card = _card(list(kinds.numeric), list(kinds.categorical), params["max_variables"])
    return Pipeline([("model", card)])


def _fitted_card(pipeline: Pipeline) -> Scorecard:
    model = pipeline.named_steps["model"]
    return getattr(model, "card_", model)


def _bin_label(value: Any) -> str:
    """Texto da faixa: intervalo numérico como está, categorias separadas por vírgula."""
    if isinstance(value, str):
        return MISSING_LABEL if value == "Missing" else value
    return ", ".join(str(category) for category in list(value))


def points_table(pipeline: Pipeline) -> pd.DataFrame:
    """Tabela de pontos: uma linha por faixa das variáveis selecionadas, na ordem das faixas.

    Colunas: `variable`, `bin` (intervalo ou categorias), `count_share` (fração do treino na
    faixa), `event_rate` (taxa de inadimplência na faixa), `woe` e `points` (inteiros). A
    última linha de cada variável é a de ausentes, que também recebe categorias nunca vistas.
    A faixa "Special" do `optbinning` fica de fora: o projeto não declara códigos especiais.
    """
    detailed = _fitted_card(pipeline).table(style="detailed")
    detailed = detailed[detailed["Bin"].map(lambda value: not _is_special(value))]
    return pd.DataFrame(
        {
            "variable": detailed["Variable"].astype(str).to_numpy(),
            "bin": [_bin_label(value) for value in detailed["Bin"]],
            "count_share": detailed["Count (%)"].astype(float).round(4).to_numpy(),
            "event_rate": detailed["Event rate"].astype(float).round(4).to_numpy(),
            "woe": detailed["WoE"].astype(float).round(4).to_numpy(),
            "points": np.rint(detailed["Points"].astype(float)).astype("int64").to_numpy(),
        }
    )


def _is_special(value: Any) -> bool:
    return isinstance(value, str) and value == "Special"


def iv_table(pipeline: Pipeline) -> pd.DataFrame:
    """IV de todas as variáveis candidatas, do maior para o menor, e se cada uma entrou."""
    summary = _fitted_card(pipeline).binning_process_.summary()
    table = pd.DataFrame(
        {
            "variable": summary["name"].astype(str),
            "iv": summary["iv"].astype(float),
            "selected": summary["selected"].astype(bool),
        }
    )
    return table.sort_values("iv", ascending=False, kind="stable").reset_index(drop=True)


def fit_warnings(pipeline: Pipeline) -> list[str]:
    """Uma mensagem por variável selecionada com IV acima de `IV_SUSPICIOUS`."""
    table = iv_table(pipeline)
    suspicious = table[table["selected"] & (table["iv"] > IV_SUSPICIOUS)]
    return [
        f"Scorecard: '{row.variable}' entrou com IV {_decimal(row.iv)}, acima de "
        f"{_decimal(IV_SUSPICIOUS)}; IV tão alto costuma indicar vazamento"
        for row in suspicious.itertuples(index=False)
    ]


def _decimal(value: float) -> str:
    """Número com duas casas e vírgula decimal, como nos relatórios."""
    return f"{value:.2f}".replace(".", ",")


SPEC = ModelSpec(
    name="scorecard",
    label="Scorecard",
    family="tradicional",
    build=build,
    search_space=({"max_variables": 15}, {"max_variables": 30}),
    fit_params=no_fit_params,
    warnings=fit_warnings,
)
FREE_SPEC = replace(SPEC, name="scorecard_livre", build=build_free)
