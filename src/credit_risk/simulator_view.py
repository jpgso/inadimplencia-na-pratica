"""Textos e gráfico da página do simulador (ADR-0005)."""

import altair as alt
import pandas as pd

from credit_risk.panel_style import INK, PREDICTED, REFERENCE, finish
from credit_risk.simulator import Result

DISCLAIMER = (
    "**Demonstração com um modelo treinado em clientes de Taiwan, em 2005.** Não vale para o "
    "Brasil nem para decidir crédito. Nada do que você digita é gravado."
)
FORM_NOTE = (
    "Setembro é o mês mais recente. O pagamento de cada mês é o que o cliente pagou naquele mês. "
    "Valores em dólares taiwaneses (NT$)."
)
CHART_NOTE = (
    "Barras para a direita aumentam o risco; para a esquerda, reduzem. A comparação é com o ponto "
    "de partida do modelo, e a escala é a interna dele (log-chance), não pontos percentuais."
)
LIMITS = (
    "- O modelo não pergunta gênero, idade, escolaridade nem estado civil.\n"
    "- Ele aprendeu com clientes que já tinham cartão. Não serve para quem ainda não é cliente.\n"
    "- Ele aponta associação, não causa: mudar um campo mostra como o modelo reage, não o que "
    "aconteceria com uma pessoa.\n"
    '- Uma combinação rara na base recebe uma estimativa menos confiável. O código "1 mês de '
    'atraso", por exemplo, quase só aparece em setembro.'
)
BAND_TEXT = {
    "alto": "**Risco alto.** Fica entre os {high} de maior risco, que recebem o alerta.",
    "médio": "**Risco médio.** Fica abaixo do alerta, mas acima da metade de menor risco.",
    "baixo": "**Risco baixo.** Fica na metade de menor risco.",
}


def chance(result: Result) -> str:
    return f"{100 * result.probability:.0f}%"


def band_text(result: Result, block: dict) -> str:
    cut = f"{100 * block['high_threshold']:.0f}%"
    text = BAND_TEXT[result.band].format(high="20%")
    return f"{text} O alerta começa em uma chance de {cut}."


def contributions_chart(result: Result) -> alt.LayerChart:
    data = pd.DataFrame(
        {"grupo": list(result.contributions), "valor": list(result.contributions.values())}
    )
    data["efeito"] = data["valor"].map(lambda v: "aumenta" if v > 0 else "reduz")
    bars = (
        alt.Chart(data)
        .mark_bar(size=24, cornerRadius=2)
        .encode(
            x=alt.X("valor:Q", title="Efeito no risco", axis=alt.Axis(format=".1f", tickCount=5)),
            y=alt.Y("grupo:N", title=None, sort=alt.SortField("valor", order="descending")),
            color=alt.Color(
                "efeito:N",
                scale=alt.Scale(domain=["aumenta", "reduz"], range=[PREDICTED, REFERENCE]),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("grupo:N", title="Informação"),
                alt.Tooltip("valor:Q", title="Efeito", format=".2f"),
            ],
        )
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=INK).encode(x="x:Q")
    return finish((bars + zero).properties(height=300))
