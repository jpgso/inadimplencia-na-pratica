"""Versão do painel para o GitHub Pages: três páginas estáticas em `docs/` (ADR-0007).

Uso: python -m credit_risk.site [--check]

Textos, números e gráficos saem das mesmas funções do painel em Streamlit. Só a conta das perdas é
refeita no navegador, em `docs/assets/conta.js`, e um teste compara as duas. Com `--check`, nada é
gravado: o comando falha se as páginas não combinam mais com os resultados.
"""

import argparse
import json
import re
import sys
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd

from credit_risk import PROJECT_ROOT, brasil_view, clients_view, losses, panel_style

SITE_DIR = PROJECT_ROOT / "docs"
REPO_URL = "https://github.com/jpgso/inadimplencia-na-pratica"
PAGES = {
    "index.html": "Famílias no Brasil",
    "clientes.html": "Clientes em risco",
    "perdas.html": "Se a previsão se confirmar",
}
CLIENT_FIELDS = {  # nome no arquivo da página: coluna da lista do painel
    "id": "client",
    "limite": "credit_limit",
    "fatura": "balance",
    "uso": "usage",
    "atrasos": "late_months",
    "pagamento": "mean_payment",
    "calote": "defaulted",
    "chance": "default_probability",
    "faixa": "band",
    "situacao": "debt_state",
    "motivos": "reasons",
}


def inline(text: str) -> str:
    """Negrito e links do Markdown usado nos textos do painel; o resto é escapado."""
    html = escape(text, quote=False)
    html = re.sub(r"\[([^\]]+)\]\((https://[^)\s]+)\)", r'<a href="\2">\1</a>', html)
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html)


def paragraphs(text: str, css: str = "") -> str:
    attribute = f' class="{css}"' if css else ""
    return "".join(f"<p{attribute}>{inline(part)}</p>" for part in text.split("\n\n"))


def metric(label: str, value: str, note: str) -> str:
    return (
        f'<div class="numero"><p class="rotulo">{inline(label)}</p>'
        f'<p class="valor">{inline(value)}</p><p class="nota">{inline(note)}</p></div>'
    )


def table(frame: pd.DataFrame, caption: str) -> str:
    head = "".join(f'<th scope="col">{escape(str(c))}</th>' for c in frame.columns)
    rows = "".join(
        "<tr>" + "".join(f"<td>{escape(_cell(v))}</td>" for v in row) + "</tr>"
        for row in frame.itertuples(index=False)
    )
    return (
        f'<div class="rolagem" tabindex="0" role="region" aria-label="{escape(caption)}">'
        f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>"
    )


def _cell(value) -> str:
    if isinstance(value, float):
        return "" if pd.isna(value) else f"{value:.2f}".replace(".", ",")
    return clients_view.integer(value) if isinstance(value, int) else str(value)


def details(summary: str, body: str) -> str:
    return f"<details><summary>{escape(summary)}</summary>{body}</details>"


def spec(chart: alt.Chart | alt.LayerChart) -> dict:
    """O gráfico do painel, ajustado à largura da página."""
    result = chart.to_dict()
    result["width"] = "container"
    result["autosize"] = {"type": "fit", "contains": "padding"}
    config = result.setdefault("config", {})
    # O Streamlit já aplica isto pelo tema dele.
    config["font"] = "Plex, sans-serif"
    config.setdefault("view", {})["stroke"] = None
    config.setdefault("axis", {})["labelPadding"] = 8
    config["legend"] = {"labelFontSize": 13, "labelColor": panel_style.INK, "rowPadding": 4}
    result["background"] = "transparent"
    return result


class Page:
    """Junta o HTML e os gráficos de uma página."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.parts: list[str] = []
        self.charts: dict[str, dict] = {}

    def add(self, *html: str) -> None:
        self.parts.extend(html)

    def chart(self, key: str, chart, description: str) -> str:
        self.charts[key] = spec(chart)
        height = self.charts[key]["height"]
        return (
            f'<div class="grafico" id="{key}" role="img" aria-label="{escape(description)}" '
            f'style="min-height:{height}px"></div>'
        )

    def html(self) -> str:
        title = PAGES[self.name]
        links = "".join(
            f'<a href="{"./" if file == "index.html" else file}"'
            f"{' aria-current="page"' if file == self.name else ''}>{escape(label)}</a>"
            for file, label in PAGES.items()
        )
        charts = json.dumps(self.charts, ensure_ascii=False, separators=(",", ":"))
        charts = charts.replace("</", "<\\/")
        return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} | Inadimplência na prática</title>
<meta name="description" content="Painel de estudo sobre risco de crédito, com dados abertos.">
<link rel="icon" href="data:,">
<link rel="preload" href="assets/ibm-plex-sans-latin-wght-normal.woff2" as="font" crossorigin>
<link rel="stylesheet" href="assets/painel.css">
</head>
<body>
<a class="pular" href="#conteudo">Ir para o conteúdo</a>
<header><div class="faixa">
<p class="marca">Inadimplência na prática</p>
<nav aria-label="Páginas">{links}</nav>
</div></header>
<main id="conteudo">
<div class="chave">{panel_style.COLOR_KEY}</div>
<noscript><p class="aviso">Os gráficos e os controles precisam de JavaScript.</p></noscript>
{"\n".join(self.parts)}
</main>
<footer><p>Projeto de estudo de João Pedro Garcia. O <a href="{REPO_URL}">código, os relatórios e o
simulador de crédito</a> estão no GitHub.</p></footer>
<script type="application/json" id="graficos">{charts}</script>
<script src="assets/vega/vega.min.js"></script>
<script src="assets/vega/vega-lite.min.js"></script>
<script src="assets/vega/vega-embed.min.js"></script>
<script type="module" src="assets/painel.js"></script>
</body>
</html>
"""


def brasil_page(data: brasil_view.PanelData) -> Page:
    view, page = brasil_view, Page("index.html")
    page.add("<h1>A situação das famílias no Brasil</h1>", paragraphs(view.headline(data.table)))
    cards = []
    for name, card in zip(view.bcb.SERIES, view.cards(data.table), strict=True):
        chart = page.chart(f"serie-{name}", view.history_chart(data.table, name), card.label)
        cards.append(
            f'<section class="cartao">{metric(card.label, card.value, card.delta)}'
            f'{chart}<p class="nota">{inline(card.month)}. {inline(card.help)}</p></section>'
        )
    page.add(f'<div class="tres">{"".join(cards)}</div>')
    page.add(
        '<p class="nota">Cada gráfico tem a sua escala, que não começa no zero. O período é o '
        "mesmo nos três.</p>",
        paragraphs(view.rule_note(), "informe"),
        "<h2>Previsão para os próximos 12 meses</h2>",
    )
    names = view.forecast.FORECAST_SERIES
    options = "".join(
        f'<label><input type="radio" name="serie" value="{n}"{" checked" if i == 0 else ""}>'
        f"<span>{escape(view.bcb.SERIES[n].label)}</span></label>"
        for i, n in enumerate(names)
    )
    page.add(
        f'<fieldset class="abas"><legend class="oculto">Série prevista</legend>{options}</fieldset>'
    )
    for name in names:
        label = view.bcb.SERIES[name].label
        numbers = "".join(metric(*item) for item in view.forecast_cards(data, name))
        future = page.chart(
            f"previsao-{name}", view.forecast_chart(data, name), f"{label}: observado e previsto"
        )
        errors = page.chart(
            f"erro-{name}", view.error_chart(data, name), f"{label}: erro médio da previsão"
        )
        _extra_room(page.charts[f"erro-{name}"], "x", scale={"padding": 34})
        method = details(
            "Como a previsão foi feita e testada",
            paragraphs(view.method_note(data, name))
            + table(view.error_table(data, name), f"Erros da previsão: {label}"),
        )
        page.add(
            f'<section class="aba" data-serie="{name}" aria-label="{escape(label)}">'
            f'<div class="quatro">{numbers}</div>{future}'
            f'<h3>Dá para confiar nesta previsão?</h3><div class="dois estreita"><div>'
            f"{paragraphs(view.forecast_summary(data, name))}"
            "<p>O gráfico mostra o erro médio, em pontos percentuais, em meses que a previsão não "
            f"viu. Quanto mais à esquerda, melhor.</p></div>{errors}</div>{method}</section>"
        )
    page.add(
        details(
            "Ver os números em tabela, desde o início de cada série",
            table(view.values_table(data.table), "Séries do Banco Central"),
        ),
        paragraphs(view.SOURCE_NOTE, "nota"),
        paragraphs(view.sources(), "nota"),
    )
    return page


def _extra_room(chart: dict, channel_name: str, **options) -> None:
    """Ajusta a escala ou o eixo em todas as camadas, para textos não saírem nem se cobrirem."""
    for layer in chart["layer"]:
        channel = layer.get("encoding", {}).get(channel_name)
        for name, values in options.items():
            if channel is not None and channel.get(name) is not None:
                channel[name] |= values


def clientes_page(data: clients_view.ClientsData) -> Page:
    view, page = clients_view, Page("clientes.html")
    numbers = "".join(metric(*item) for item in view.overview(data.clients))
    bars = "".join(view.alert_bars(data))
    debt = page.chart(
        "divida",
        view.risk_debt_chart(data.clients),
        "Dívida em risco por faixa de risco e situação de endividamento",
    )
    _extra_room(page.charts["divida"], "x", axis={"labelPadding": 24})
    page.add(
        "<h1>Clientes em risco</h1>",
        paragraphs(view.DISCLAIMER, "aviso"),
        f'<div class="quatro">{numbers}</div>',
        "<h2>Dá para confiar no alerta?</h2>",
        f'<div class="dois larga"><div>{bars}</div><div>',
        paragraphs(view.default_performance(data)),
        "<p>Estes clientes não participaram do treino.</p></div></div>",
        "<h2>Onde está a dívida em risco</h2>",
        paragraphs(view.matrix_summary(data.clients)),
        debt,
        '<p class="nota">A porcentagem e a cor mostram a parte da dívida em risco que está em cada '
        "grupo.</p>",
        details("O que significa cada grupo", paragraphs(view.DEFINITIONS)),
        "<h2>Quem são</h2>",
        _filters(),
        '<p class="nota" id="contagem" role="status"></p>',
        '<div class="rolagem alta" tabindex="0" role="region" aria-label="Lista de clientes">'
        '<table id="lista"><thead><tr>',
        "".join(
            f'<th scope="col">{escape(c)}</th>'
            for k, c in view.LIST_COLUMNS.items()
            if k != "credit_limit"
        ),
        "</tr></thead><tbody></tbody></table></div>",
        '<button type="button" id="mais" hidden>Mostrar mais 50</button>',
        paragraphs(view.PRIVACY_NOTE, "nota"),
        "<h2>O alerta erra igual para todos?</h2>",
        f'<div class="dois estreita"><div>{paragraphs(view.audit_summary(data))}',
        f"{paragraphs(view.AUDIT_NOTE)}</div><div><h3>Bons pagadores marcados como alto risco por "
        "engano</h3>",
        page.chart("grupos", view.audit_chart(data), "Alertas por engano por gênero e idade"),
        "</div></div><h2>Detalhes dos modelos</h2>",
        '<div class="dois"><div><h3>Chance prevista e o que aconteceu, em dez faixas de risco</h3>',
        page.chart("calibracao", view.calibration_chart(data), "Chance prevista contra observada"),
        '<p class="nota">Quanto mais perto da linha tracejada, mais a chance prevista bate com a '
        "realidade.</p></div><div><h3>Modelo de endividamento</h3>",
        f"{paragraphs(view.debt_performance(data))}</div></div>",
        details(
            "Medidas técnicas, com intervalo de 95%",
            table(view.metrics_table(data), "Medidas dos modelos"),
        ),
        details(
            "Tabela completa por gênero e idade",
            table(view.audit_table(data), "Alertas por gênero e idade"),
        ),
        f'<p class="nota">Fonte: {escape(view.cards.CITATION)}</p>',
    )
    return page


def _filters() -> str:
    view = clients_view
    orders = "".join(f'<option value="{k}">{escape(v)}</option>' for k, v in view.ORDERS.items())

    def boxes(name: str, legend: str, options: dict[str, str], checked: tuple = ()) -> str:
        items = "".join(
            f'<label><input type="checkbox" name="{name}" value="{escape(k)}"'
            f"{' checked' if k in checked else ''}> {escape(v)}</label>"
            for k, v in options.items()
        )
        return f"<fieldset><legend>{legend}</legend>{items}</fieldset>"

    return (
        '<form id="filtros" class="filtros">'
        f'<label class="campo">Ordenar por<select name="ordem">{orders}</select></label>'
        + boxes("faixa", "Risco de inadimplência", view.BAND_LABELS, ("alto",))
        + boxes("situacao", "Endividamento", {s: s for s in view.DEBT_STATES})
        + '<label class="campo">Fatura a partir de (NT$)<input type="number" name="minimo" min="0" '
        'step="10000" value="0" inputmode="numeric"></label></form>'
    )


def perdas_page(data: clients_view.ClientsData) -> Page:
    view, page = clients_view, Page("perdas.html")

    def slider(name: str, label: str, low: int, high: int, value: int, unit: str, note: str = ""):
        about = f'<span class="nota">{note}</span>' if note else ""
        return (
            f'<label class="campo"><span class="linha"><span>{label}</span>'
            f'<output id="{name}-valor">{value}{unit}</output></span>'
            f'<input type="range" name="{name}" min="{low}" max="{high}" value="{value}" '
            f'data-unidade="{unit}">{about}</label>'
        )

    controls = (
        '<form id="premissas" class="cartao"><h2>Suas premissas</h2>'
        + slider("juros", "Juros ao ano", 0, 100, 20, "%")
        + slider("meses", "Meses de atraso", 1, 24, 6, "", "Muda só os juros, não a dívida.")
        + slider("recuperado", "Parte recuperada pelo banco", 0, 100, 25, "%")
        + slider(
            "limite",
            "Uso do limite livre antes do atraso",
            0,
            100,
            0,
            "%",
            "Quem entra em dificuldade costuma usar o limite que sobra. Zero considera só a fatura "
            "atual.",
        )
        + paragraphs(view.PREMISES_NOTE, "nota")
        + "</form>"
    )
    losses_chart = page.chart(
        "perdas",
        view.loss_by_band_chart(data.clients, losses.Premises()),
        "Perda prevista e calculada por faixa de risco",
    )
    _bind_domain(page.charts["perdas"])
    page.add(
        "<h1>E se a previsão se confirmar?</h1>",
        paragraphs(view.DISCLAIMER, "aviso"),
        '<fieldset class="abas"><legend class="oculto">Ver as perdas de</legend>'
        '<label><input type="radio" name="escopo" value="carteira" checked>'
        "<span>A carteira toda</span></label>"
        '<label><input type="radio" name="escopo" value="cliente"><span>Um cliente</span></label>'
        "</fieldset>",
        '<div class="dois resposta"><div>',
        '<section id="carteira"><h2 id="titulo-carteira" aria-live="polite"></h2>'
        '<div id="divisao"></div><p class="nota" id="nota-carteira"></p>'
        '<h3>Para as famílias</h3><div class="tres" id="familias"></div></section>',
        '<section id="cliente" hidden><label class="campo">Cliente (do maior para o menor risco)'
        '<select id="escolha"></select></label><h2 id="titulo-cliente" aria-live="polite"></h2>'
        '<div class="dois"><div><h3>Para a família</h3><div id="lado-familia"></div></div>'
        '<div><h3>Para o banco</h3><div id="lado-banco"></div></div></div></section>',
        paragraphs(view.ASSET_NOTE),
        f"</div>{controls}</div>",
        '<section id="conferencia"><h2>A previsão se confirmou?</h2><p id="confere"></p>'
        "<h3>Perda do valor emprestado por faixa de risco, em NT$ milhões</h3>",
        losses_chart,
        '<p class="nota">Os dois lados usam as suas premissas: a base diz quem não pagou, mas não '
        "quanto o banco perdeu.</p></section>",
        f'<p class="nota">Fonte: {escape(view.cards.CITATION)}</p>',
    )
    return page


def _bind_domain(chart: dict) -> None:
    """O fim do eixo vira um parâmetro, que a página muda junto com as premissas."""
    for layer in chart["layer"]:
        scale = layer["encoding"]["x"]["scale"]
        chart["params"] = [{"name": "topo", "value": scale["domain"][1]}]
        scale["domain"] = [0, {"expr": "topo"}]


def clients_file(clients: pd.DataFrame) -> str:
    """A lista do painel em colunas; textos repetidos viram posições numa lista."""
    columns, texts = {}, {}
    for name, column in CLIENT_FIELDS.items():
        values = clients[column]
        if name in ("faixa", "situacao", "motivos"):
            codes, uniques = pd.factorize(values)
            columns[name], texts[name] = codes.tolist(), list(uniques)
        else:
            columns[name] = values.tolist()
    payload = {"textos": texts, "colunas": columns}
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"


def build() -> dict[str, str]:
    """Conteúdo de cada arquivo gerado, pelo caminho dentro de `docs/`."""
    clients = clients_view.load()
    pages = (brasil_page(brasil_view.load()), clientes_page(clients), perdas_page(clients))
    files = {page.name: _stable(page.html()) for page in pages}
    return files | {"dados/clientes.json": clients_file(clients.clients)}


def _stable(html: str) -> str:
    """O Altair numera partes do gráfico na ordem do processo; aqui a conta recomeça na página."""
    seen: dict[str, str] = {}

    def rename(match: re.Match) -> str:
        return seen.setdefault(match[0], f"{match[1]}_{len(seen) + 1}")

    return re.sub(r"\b(view|param)_\d+\b", rename, html)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="só confere; não grava")
    check = parser.parse_args(argv).check
    try:
        files = build()
    except brasil_view.PanelDataError as error:
        print(error, file=sys.stderr)
        return 1
    if check:
        old = outdated(files)
        print("Páginas em dia." if not old else f"Rode `uv run just pagina`: {', '.join(old)}")
        return int(bool(old))
    for name, content in files.items():
        path = SITE_DIR / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
    return 0


def outdated(files: dict[str, str], folder: Path = SITE_DIR) -> list[str]:
    def current(name: str) -> str | None:
        path = folder / name
        return path.read_text(encoding="utf-8") if path.is_file() else None

    return [name for name, content in files.items() if current(name) != content]


if __name__ == "__main__":
    sys.exit(main())
