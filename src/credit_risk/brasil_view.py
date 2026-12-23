"""Números, textos e gráficos da página do Brasil (ADR-0005).

A página em `app/brasil.py` só desenha o que sai daqui. Tudo vem de `reports/brasil_series.csv` e
`reports/brasil_previsao.json`: séries públicas do Banco Central.
"""

import json
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import altair as alt
import pandas as pd

from credit_risk import bcb, forecast
from credit_risk.panel_style import INK, MUTED, OBSERVED, PREDICTED, REFERENCE, finish

MONTHS = "janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro"
OBSERVED_LABEL = "Observado"
HISTORY_MONTHS = 48

# Boxe do Relatório de Política Monetária de setembro de 2025. Vale para a inadimplência TOTAL
# (famílias e empresas), de janeiro a junho de 2025; não é uma medida só das famílias.
RULE_SOURCE = "https://www.bcb.gov.br/content/ri/relatorioinflacao/202509/rpm202509b6p.pdf"
RULE_EFFECT_PP, RULE_RISE_PP = 0.53, 0.78

SOURCE_NOTE = (
    "Esta página usa só séries públicas do Banco Central. Elas descrevem o país inteiro e não "
    "identificam clientes. O modelo de crédito do simulador não entra aqui."
)
RULE_NOTE = (
    "**Cuidado ao ler a alta de 2025.** Desde janeiro de 2025, uma nova regra contábil faz a "
    "dívida atrasada ficar mais tempo na carteira dos bancos antes de ser baixada. Isso aumenta a "
    "inadimplência medida mesmo que ninguém atrase mais. O Banco Central [estimou]({source}) que a "
    "regra explica {effect} dos {rise} pontos percentuais de alta no primeiro semestre de 2025, "
    "cerca de {share}%. A estimativa é da inadimplência total, de famílias e empresas juntas, e "
    "vai só até junho de 2025. A linha tracejada marca o início da regra."
)


class PanelDataError(RuntimeError):
    """Faltam os arquivos da página, ou eles não combinam entre si."""


@dataclass(frozen=True)
class Card:
    label: str
    value: str
    delta: str
    month: str
    help: str


@dataclass(frozen=True)
class PanelData:
    table: pd.DataFrame
    forecast: dict


def number(value: float, digits: int = 1) -> str:
    """Número com vírgula; o meio arredonda para cima (50,15 vira 50,2), como à mão."""
    step = Decimal(1).scaleb(-digits)
    rounded = Decimal(str(round(value, 9))).quantize(step, rounding=ROUND_HALF_UP)
    rounded = rounded if rounded else abs(rounded)  # sem "-0,0"
    return f"{rounded:f}".replace(".", ",")


def month_label(month: pd.Period | str) -> str:
    month = pd.Period(month, freq="M")
    return f"{MONTHS.split()[month.month - 1]} de {month.year}"


def load(table_path: Path = bcb.SERIES_PATH, forecast_path: Path = forecast.RESULT_PATH):
    """Lê os dois arquivos e recusa uma previsão feita com outra versão das séries."""
    try:
        table = bcb.load_table(table_path)
        result = json.loads(forecast_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise PanelDataError(
            "Faltam os dados da página do Brasil. Rode `uv run just bcb`."
        ) from error
    for name in forecast.FORECAST_SERIES:
        last = table[name].dropna()
        item = result["series"][name]
        if forecast.fingerprint(last) != item["series_sha256"]:
            raise PanelDataError(
                "A previsão foi feita com outra versão das séries. Rode `uv run just bcb`."
            )
    return PanelData(table, result)


def change_12m(table: pd.DataFrame, name: str) -> float:
    values = table[name].dropna()
    return float(values.iloc[-1] - values[values.index[-1] - 12])


def cards(table: pd.DataFrame) -> list[Card]:
    result = []
    for name, item in bcb.SERIES.items():
        values = table[name].dropna()
        change = change_12m(table, name)
        result.append(
            Card(
                item.label,
                f"{number(values.iloc[-1])}%",
                f"{'+' if change >= 0.05 else ''}{number(change)} p.p. em 12 meses",
                f"Último dado: {month_label(values.index[-1])}",
                item.definition,
            )
        )
    return result


def _direction(change: float) -> str:
    if abs(change) < 0.05:
        return "estável"
    return "maior" if change > 0 else "menor"


def headline(table: pd.DataFrame) -> str:
    """A frase de abertura, escrita a partir dos números e não de uma conclusão fixa."""
    debt, late = change_12m(table, "debt"), change_12m(table, "delinquency")
    words = {"maior": "subiu", "menor": "caiu", "estável": "ficou estável"}
    first, second = words[_direction(debt)], words[_direction(late)]
    if first == second:
        return f"Em 12 meses, o endividamento das famílias {first}, e o atraso também."
    return f"Em 12 meses, o endividamento das famílias {first}, e o atraso {second}."


def rule_note() -> str:
    share = round(100 * RULE_EFFECT_PP / RULE_RISE_PP / 5) * 5
    return RULE_NOTE.format(
        source=RULE_SOURCE,
        effect=number(RULE_EFFECT_PP, 2),
        rise=number(RULE_RISE_PP, 2),
        share=share,
    )


def _long(values: pd.Series, label: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "month": values.index.to_timestamp(),
            "month_label": [month_label(m) for m in values.index],
            "value": values.to_numpy(),
            "kind": label,
        }
    )


def _x(domain: tuple | None = None, ticks: int | str = "year") -> alt.X:
    scale = alt.Scale(domain=[str(month) for month in domain]) if domain else alt.Undefined
    axis = alt.Axis(format="%Y", grid=False, tickCount=ticks)
    return alt.X("month:T", title=None, scale=scale, axis=axis)


def _y() -> alt.Y:
    # O eixo não parte do zero: a pergunta é a variação, e o rótulo do eixo mostra a escala.
    return alt.Y(
        "value:Q",
        title=None,
        scale=alt.Scale(zero=False, nice=True),
        axis=alt.Axis(tickCount=5, labelExpr="datum.label + '%'"),
    )


def _rule_line(label: str) -> alt.LayerChart:
    """Marca a regra contábil com o nome escrito: a linha sozinha obrigava a procurar a legenda."""
    data = pd.DataFrame({"month": [forecast.RULE_CHANGE.to_timestamp()], "text": [label]})
    base = alt.Chart(data).encode(x="month:T")
    line = base.mark_rule(strokeDash=[6, 4], color=REFERENCE, strokeWidth=1.5)
    text = base.mark_text(align="right", dx=-6, baseline="top", color=MUTED, fontSize=12)
    return line + text.encode(y=alt.value(0), text="text:N")


def _end_label(month: pd.Timestamp, value: float, **mark) -> alt.Chart:
    """O valor escrito no fim da linha, para ler sem passar o mouse."""
    data = pd.DataFrame({"month": [month], "value": [value], "text": [f"{number(value)}%"]})
    base = {"fontSize": 13, "fontWeight": 600, "color": INK}
    return (
        alt.Chart(data).mark_text(**(base | mark)).encode(x="month:T", y="value:Q", text="text:N")
    )


def _hover(data: pd.DataFrame, color: alt.Color | dict) -> alt.Chart:
    nearest = alt.selection_point(on="pointerover", nearest=True, fields=["month"], empty=False)
    return (
        alt.Chart(data)
        .mark_point(size=70, filled=True)
        .encode(
            x="month:T",
            y="value:Q",
            color=color,
            opacity=alt.condition(nearest, alt.value(1), alt.value(0)),
            tooltip=[
                alt.Tooltip("month_label:N", title="Mês"),
                alt.Tooltip("kind:N", title="Série"),
                alt.Tooltip("value:Q", title="%", format=".2f"),
            ],
        )
        .add_params(nearest)
    )


def history_chart(table: pd.DataFrame, name: str) -> alt.LayerChart:
    """Uma série por gráfico, com escalas próprias em y e o mesmo período em x nos três."""
    data = _long(table[name].dropna(), bcb.SERIES[name].label)
    start = max(table[column].first_valid_index() for column in bcb.SERIES)
    data = data[data["month"] >= start.to_timestamp()]
    months = (start.to_timestamp().date(), table.index[-1].to_timestamp().date())
    line = alt.Chart(data).mark_line(strokeWidth=2, color=OBSERVED).encode(x=_x(months, 4), y=_y())
    layers = line + _rule_line("Regra nova") + _hover(data, alt.value(OBSERVED))
    return finish(layers.properties(height=190))


def forecast_chart(data: PanelData, name: str) -> alt.LayerChart:
    """Observado recente, previsão principal com a faixa e, se for outra, a comparação."""
    item = data.forecast["series"][name]
    observed = data.table[name].dropna().iloc[-HISTORY_MONTHS:]
    months = pd.PeriodIndex(item["months"], freq="M")
    main_label = forecast.MODEL_LABELS[item["main"]]
    other = item["chosen"] if item["main"] == forecast.NAIVE else forecast.NAIVE
    other_label = forecast.MODEL_LABELS[other]
    parts = [_long(observed, OBSERVED_LABEL)]
    for model, label in ((item["main"], main_label), (other, other_label)):
        values = pd.Series(item["forecasts"][model]["value"], index=months)
        # O último mês observado entra na linha prevista para que ela não comece solta.
        values = pd.concat([observed.iloc[-1:], values])
        parts.append(_long(values, label))
    lines = pd.concat(parts, ignore_index=True)
    main = item["forecasts"][item["main"]]
    band = pd.DataFrame({"month": months.to_timestamp(), "low": main["low"], "high": main["high"]})
    names = [OBSERVED_LABEL, main_label, other_label]
    color = alt.Color(
        "kind:N",
        title=None,
        scale=alt.Scale(domain=names, range=[OBSERVED, PREDICTED, REFERENCE]),
        legend=alt.Legend(
            orient="top",
            direction="vertical",
            labelLimit=320,
            symbolType="stroke",
            symbolStrokeWidth=3,
        ),
    )
    dash = alt.StrokeDash(
        "kind:N", scale=alt.Scale(domain=names, range=[[1, 0], [1, 0], [5, 4]]), legend=None
    )
    area = (
        alt.Chart(band)
        .mark_area(color=PREDICTED, opacity=0.18)
        .encode(x=_x(), y=alt.Y("low:Q", title=None), y2="high:Q")
    )
    line = alt.Chart(lines).mark_line(strokeWidth=2).encode(x=_x(), y=_y(), color=color)
    line = line.encode(strokeDash=dash)
    layers = [area, line, _hover(lines, color)]
    if observed.index[0] <= forecast.RULE_CHANGE:
        layers.append(_rule_line("Nova regra contábil"))
    last_month = months[-1].to_timestamp()
    layers.append(_end_label(last_month, main["value"][-1], align="right", dy=-12))
    layers.append(
        _end_label(
            observed.index[-1].to_timestamp(), observed.iloc[-1], align="right", dx=-8, dy=-8
        )
    )
    return finish(alt.layer(*layers).properties(height=340))


def _coverage(data: PanelData, name: str) -> float:
    """Parte dos meses avaliados que caiu na faixa da previsão mostrada."""
    item = data.forecast["series"][name]
    key = "coverage_model" if item["beats_naive"] else "coverage_naive"
    return item["evaluation"][key]


def forecast_cards(data: PanelData, name: str) -> list[tuple[str, str, str]]:
    """A previsão e, com o mesmo destaque, quanto ela merece de confiança."""
    item = data.forecast["series"][name]
    main, scores = item["forecasts"][item["main"]], item["evaluation"]
    last = data.table[name].dropna()
    change = main["value"][-1] - last.iloc[-1]
    target, used = data.forecast["coverage"], _coverage(data, name)
    if used < target - 0.05:
        verdict = "a incerteza real é maior do que a faixa sugere."
    elif used > target + 0.05:
        verdict = "a faixa é mais larga do que precisava."
    else:
        verdict = "a faixa funcionou como esperado."
    error, other = "mae_model", f"Repetir o último valor erra {number(scores['mae_naive'], 2)}."
    if not item["beats_naive"]:
        error, other = "mae_naive", "É o erro de repetir o último valor, a previsão mostrada."
    return [
        (
            f"Previsão para {month_label(item['months'][-1])}",
            f"{number(main['value'][-1])}%",
            f"{'+' if change > 0 else ''}{number(change)} p.p. "
            f"sobre {month_label(last.index[-1])}.",
        ),
        (
            "Faixa da previsão",
            f"{number(main['low'][-1])}% a {number(main['high'][-1])}%",
            f"Largura que teria contido {round(100 * target)}% dos erros passados.",
        ),
        (
            "Meses que caíram na faixa",
            f"{round(100 * used)}%",
            f"A meta era {round(100 * target)}%: {verdict}",
        ),
        ("Erro médio nos testes", f"{number(scores[error], 2)} p.p.", other),
    ]


def forecast_summary(data: PanelData, name: str) -> str:
    """O veredito em texto: se o modelo merece confiança, incluindo quando não ganha."""
    item = data.forecast["series"][name]
    scores, model = item["evaluation"], forecast.MODEL_LABELS[item["chosen"]].lower()
    if not item["beats_naive"]:
        return (
            f"**O modelo não ganhou.** O melhor candidato ({model}) errou em média "
            f"{number(scores['mae_model'], 2)} ponto percentual, contra "
            f"{number(scores['mae_naive'], 2)} de repetir o último valor. Como o ganho mínimo "
            f"exigido é de {round(100 * data.forecast['min_gain'])}%, a previsão mostrada é "
            "repetir o último valor."
        )
    text = f"O modelo ({model}) ganhou da comparação simples, que é repetir o último valor."
    before = next((p for p in scores["by_period"] if p["period"] == "before_rule"), None)
    needed = 1 - data.forecast["min_gain"]
    if before and before["mae_model"] > needed * before["mae_naive"]:
        ratio = before["mae_model"] / before["mae_naive"]
        how = "errava um pouco mais" if ratio > 1.02 else "errava praticamente o mesmo"
        text += (
            " Mas **essa vantagem só aparece a partir de janeiro de 2025**. Antes disso, o modelo "
            f"{how}."
        )
    return text


PERIOD_LABELS = {
    "before_rule": "Meses antes da regra nova",
    "after_rule_origin_before": "Meses após a regra, previstos antes dela",
    "after_rule_origin_after": "Meses após a regra, previstos depois dela",
}


def error_table(data: PanelData, name: str) -> pd.DataFrame:
    scores = data.forecast["series"][name]["evaluation"]
    rows = [
        {
            "Período": "Toda a avaliação",
            "Previsões feitas": scores["origins"],
            "Erro do modelo (p.p.)": number(scores["mae_model"], 2),
            "Erro de repetir o último valor (p.p.)": number(scores["mae_naive"], 2),
        }
    ]
    for part in scores["by_period"]:
        rows.append(
            {
                "Período": PERIOD_LABELS[part["period"]],
                "Previsões feitas": part["origins"],
                "Erro do modelo (p.p.)": number(part["mae_model"], 2),
                "Erro de repetir o último valor (p.p.)": number(part["mae_naive"], 2),
            }
        )
    return pd.DataFrame(rows)


def error_chart(data: PanelData, name: str) -> alt.LayerChart:
    """Erro do modelo e da comparação em cada período: a distância entre os pontos é o ganho."""
    scores, rows = data.forecast["series"][name]["evaluation"], []
    parts = [{"label": "Toda a avaliação"} | scores]
    parts += [{"label": PERIOD_LABELS[p["period"]]} | p for p in scores["by_period"]]
    for part in parts:
        # O rótulo do menor vai à esquerda e o do maior à direita, para não se sobreporem.
        model_first = part["mae_model"] <= part["mae_naive"]
        for kind, key, left in (
            ("Modelo", "mae_model", model_first),
            ("Repetir o último valor", "mae_naive", not model_first),
        ):
            value = {"error": part[key], "text": number(part[key], 2), "left": left}
            rows.append({"period": part["label"], "kind": kind} | value)
    table = pd.DataFrame(rows)
    order = [part["label"] for part in parts]
    axis = alt.Axis(labelLimit=260, labelExpr="split(datum.label, ', ')", grid=False)
    y = alt.Y("period:N", title=None, sort=order, axis=axis)
    x = alt.X("error:Q", title=None, scale=alt.Scale(zero=True, nice=True), axis=None)
    base = alt.Chart(table).encode(y=y)
    link = base.mark_line(color="#c5d0d7", strokeWidth=3).encode(x=x, detail="period:N")
    kinds = ["Modelo", "Repetir o último valor"]
    dots = base.mark_circle(size=130, opacity=1).encode(
        x=x,
        color=alt.Color(
            "kind:N",
            title=None,
            scale=alt.Scale(domain=kinds, range=[PREDICTED, REFERENCE]),
            legend=alt.Legend(orient="top", direction="vertical", labelLimit=260),
        ),
        tooltip=[
            alt.Tooltip("period:N", title="Período"),
            alt.Tooltip("kind:N", title="Previsão"),
            alt.Tooltip("text:N", title="Erro médio (p.p.)"),
        ],
    )
    labels = [
        base.transform_filter(alt.datum.left == left)
        .mark_text(align=align, dx=dx, color=INK, fontSize=12)
        .encode(x=x, text="text:N")
        for left, align, dx in ((True, "right", -10), (False, "left", 10))
    ]
    return finish(alt.layer(link, dots, *labels).properties(height=230))


def method_note(data: PanelData, name: str) -> str:
    scores, used = data.forecast["series"][name]["evaluation"], _coverage(data, name)
    short = used < data.forecast["coverage"] - 0.05
    warning = ", ou seja, a incerteza real é maior do que a faixa sugere" if short else ""
    return (
        f"O modelo foi escolhido com previsões que terminam antes de "
        f"{month_label(data.forecast['evaluation_start'])} e avaliado só depois disso, em "
        f"{scores['origins']} previsões de 12 meses que se sobrepõem. Cada uma usou apenas os "
        f"meses anteriores a ela. Nessa avaliação, uma faixa calculada só com o passado conteve "
        f"{round(100 * used)}% dos meses, para uma meta de "
        f"{round(100 * data.forecast['coverage'])}%{warning}. O Banco Central revisa as séries, "
        "então o erro ao vivo tende a ser um pouco maior. A previsão continua o padrão do "
        "passado e não antecipa crises, mudanças de juros nem novas regras."
    )


def values_table(table: pd.DataFrame) -> pd.DataFrame:
    shown = table.sort_index(ascending=False).rename(
        columns={name: f"{item.label} (%)" for name, item in bcb.SERIES.items()}
    )
    shown.insert(0, "Mês", [str(month) for month in shown.index])
    return shown.reset_index(drop=True)


def sources() -> str:
    links = [f"[{item.label} ({item.code})]({item.source_url})" for item in bcb.SERIES.values()]
    return "Fonte: Banco Central do Brasil, SGS. " + "; ".join(links) + "."
