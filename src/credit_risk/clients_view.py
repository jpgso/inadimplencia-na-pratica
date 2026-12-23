"""Números, textos e gráficos das páginas de clientes e de perdas (ADR-0005).

Lê só `reports/cartoes_clientes.csv` e `reports/cartoes_resultados.json`, que vão no repositório:
as páginas abrem sem treinar nada.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import altair as alt
import pandas as pd
from pandas.io.formats.style import Styler

from credit_risk import cards, cards_model, losses
from credit_risk.brasil_view import PanelDataError, number
from credit_risk.panel_style import (
    INK,
    MONEY_RAMP,
    NEUTRAL,
    OBSERVED,
    OBSERVED_SOFT,
    PREDICTED,
    PREDICTED_SOFT,
    REFERENCE,
    Part,
    finish,
    split_bar,
)

BANDS = ("alto", "médio", "baixo")
BAND_LABELS = {"alto": "Alto", "médio": "Médio", "baixo": "Baixo"}
DEBT_STATES = ("Já endividado", "Pode ficar endividado", "Não endividado")
RATE_SOURCE = "https://www.taipeitimes.com/News/biz/archives/2006/03/14/2003297328"

ORDERS = {"money": "Dívida em risco", "risk": "Chance de não pagar"}

DISCLAIMER = (
    "**Clientes reais e anônimos de um banco de Taiwan, em 2005**, com valores em dólares "
    "taiwaneses (NT$). É uma demonstração para estudo: não vale para o Brasil nem para decidir "
    "crédito."
)
DEFINITIONS = (
    "**Inadimplência** é uma previsão: a chance de o cliente não pagar a fatura do mês seguinte. "
    "**Endividado** é um cálculo: a fatura toma 80% do limite ou mais. **Pode ficar endividado** é "
    "uma previsão: o modelo aponta chance alta de o cliente chegar a esse ponto em três meses. A "
    "base não informa renda, então o endividamento é medido pelo limite do cartão."
)
PRIVACY_NOTE = (
    "A lista não mostra gênero, idade, escolaridade nem estado civil, e os modelos não usam esses "
    "dados. O código de cada cliente foi criado para o painel."
)
ASSET_NOTE = (
    "**Patrimônio.** A base não informa bens, e a dívida de cartão não tem um bem como garantia, "
    "então o painel não estima perda de patrimônio. Na vida real, uma cobrança judicial pode "
    "alcançar bens da família."
)
PREMISES_NOTE = (
    "Juros, meses de atraso e recuperação são **premissas suas**, não dados: a base não traz "
    "nenhum dos três. Os juros começam em 20% ao ano porque esse era o teto legal em Taiwan na "
    f"época ([fonte]({RATE_SOURCE})). Os 25% de recuperação são só um ponto de partida."
)


@dataclass(frozen=True)
class ClientsData:
    clients: pd.DataFrame
    results: dict


def load(
    clients_path: Path = cards_model.CLIENTS_PATH,
    results_path: Path = cards_model.RESULTS_PATH,
    choice_path: Path = cards_model.CHOICE_PATH,
) -> ClientsData:
    try:
        clients = pd.read_csv(clients_path, keep_default_na=False)
        results = json.loads(results_path.read_text(encoding="utf-8"))
        choice = json.loads(choice_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise PanelDataError(
            f"Falta o arquivo {Path(error.filename).name} da página de clientes. "
            "O README diz como gerá-lo."
        ) from error
    if len(clients) != results["test_clients"]:
        raise PanelDataError("A lista de clientes não combina com os resultados do teste.")
    clients["at_risk"] = clients["default_probability"] * clients["balance"]
    clients["debt_state"] = debt_state(clients, choice["tasks"]["debt"]["high_threshold"])
    return ClientsData(clients, results)


def debt_state(clients: pd.DataFrame, threshold: float) -> pd.Series:
    states = pd.Series(DEBT_STATES[2], index=clients.index)
    states[clients["debt_probability"] >= threshold] = DEBT_STATES[1]
    states[clients["usage"] >= cards.INDEBTED_USAGE] = DEBT_STATES[0]
    return states


def money(value: float) -> str:
    if abs(value) >= 1_000_000:
        return f"NT$ {number(value / 1_000_000)} milhões"
    return "NT$ " + f"{value:,.0f}".replace(",", ".")


def integer(value: float) -> str:
    return f"{value:,.0f}".replace(",", ".")


def percent(value: float, digits: int = 0) -> str:
    return f"{number(100 * value, digits)}%"


def filter_clients(
    clients: pd.DataFrame,
    bands: list[str],
    states: list[str],
    min_balance: float = 0,
    order: str = "risk",
) -> pd.DataFrame:
    """Aplica os filtros e ordena pela chance ou pela dívida em risco. Lista vazia = todos."""
    keep = clients["balance"] >= min_balance
    if bands:
        keep &= clients["band"].isin(bands)
    if states:
        keep &= clients["debt_state"].isin(states)
    column = {"risk": "default_probability", "money": "at_risk"}[order]
    return clients[keep].sort_values(column, ascending=False)


def overview(clients: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(rótulo, valor, explicação) dos quatro números do topo."""
    high = clients["band"] == "alto"
    now = clients["debt_state"] == DEBT_STATES[0]
    soon = clients["debt_state"] == DEBT_STATES[1]
    debt_share = clients.loc[high, "balance"].sum() / max(clients["balance"].sum(), 1)
    return [
        (
            "Clientes em alto risco",
            integer(high.sum()),
            f"{percent(high.mean())} da carteira, com {percent(debt_share)} da dívida.",
        ),
        ("Já endividados", integer(now.sum()), "Fatura de 80% do limite ou mais."),
        (
            "Podem ficar endividados",
            integer(soon.sum()),
            "Chance alta de chegar a 80% do limite em três meses.",
        ),
        (
            "Alto risco e endividados",
            integer((high & now).sum()),
            "Os dois problemas ao mesmo tempo.",
        ),
    ]


def risk_debt_chart(clients: pd.DataFrame) -> alt.LayerChart:
    """Onde está a dívida em risco: a cor mostra o dinheiro, e não a quantidade de clientes.

    Colorir pela contagem destacava o grupo mais seguro, que é o maior.
    """
    groups = clients.groupby(["band", "debt_state"])
    table = groups.agg(clients=("client", "size"), at_risk=("at_risk", "sum")).reset_index()
    table["risk"] = table["band"].map(BAND_LABELS)
    table["money"] = table["at_risk"].map(money)
    table["count"] = table["clients"].map(lambda n: f"{integer(n)} clientes")
    table["share"] = table["at_risk"] / max(table["at_risk"].sum(), 1)
    table["share_text"] = table["share"].map(lambda s: "<1%" if 0 < s < 0.01 else percent(s))
    base = alt.Chart(table).encode(
        x=alt.X(
            "debt_state:N",
            title=None,
            sort=list(DEBT_STATES),
            axis=alt.Axis(
                labelAngle=0,
                orient="top",
                labelLineHeight=15,
                labelLimit=200,
                labelOverlap=False,
                labelFlush=False,
                labelAlign="center",
                labelExpr="[split(datum.label, ' endividado')[0], 'endividado']",
            ),
        ),
        y=alt.Y("risk:N", title="Risco", sort=[BAND_LABELS[b] for b in BANDS]),
        tooltip=[
            alt.Tooltip("risk:N", title="Risco"),
            alt.Tooltip("debt_state:N", title="Situação"),
            alt.Tooltip("money:N", title="Dívida em risco"),
            alt.Tooltip("share:Q", title="Parte da dívida em risco", format=".0%"),
            alt.Tooltip("clients:Q", title="Clientes", format=","),
        ],
    )
    cells = base.mark_rect(stroke="white", strokeWidth=3, cornerRadius=5).encode(
        color=alt.Color("at_risk:Q", legend=None, scale=alt.Scale(range=MONEY_RAMP, zero=True))
    )
    share = base.mark_text(fontSize=20, fontWeight=600, dy=-8, color=INK)
    count = base.mark_text(fontSize=12, dy=14, color=INK)
    layers = cells + share.encode(text="share_text:N")
    return finish((layers + count.encode(text="count:N")).properties(height=270))


def matrix_summary(clients: pd.DataFrame) -> str:
    """O grupo que concentra a dívida em risco, dito em uma frase tirada dos números."""
    high = (clients["band"] == "alto") & (clients["debt_state"] == DEBT_STATES[0])
    share = clients.loc[high, "at_risk"].sum() / max(clients["at_risk"].sum(), 1)
    return (
        f"Os clientes de alto risco que já estão endividados são {percent(high.mean())} da "
        f"carteira e concentram {percent(share)} da dívida em risco. **Dívida em risco** é a "
        "fatura multiplicada pela chance de não pagamento."
    )


LIST_COLUMNS = {
    "client": "Cliente",
    "default_probability": "Chance de não pagar",
    "at_risk": "Dívida em risco",
    "balance": "Fatura",
    "usage": "Uso do limite",
    "reasons": "O que mais aumenta o risco",
    "outcome": "O que aconteceu",
    "risk": "Risco",
    "debt_state": "Endividamento",
    "credit_limit": "Limite",
    "late_months": "Meses com atraso (de 6)",
}


def client_table(clients: pd.DataFrame) -> Styler:
    """A lista com números em português, qualquer que seja o idioma do navegador."""
    shown = clients.assign(
        risk=clients["band"].map(BAND_LABELS),
        default_probability=100 * clients["default_probability"],
        outcome=clients["defaulted"].map({1: "Não pagou", 0: "Pagou"}),
    )
    shown = shown[list(LIST_COLUMNS)].rename(columns=LIST_COLUMNS)
    formats = {name: integer for name in ("Dívida em risco", "Fatura", "Limite")}
    return shown.style.format(formats | {"Uso do limite": percent})


def alert_bars(data: ClientsData) -> tuple[str, str]:
    """O acerto do alerta em "de cada 100": primeiro os marcados, depois os que não pagaram."""
    item = data.results["tasks"]["default"]
    precision, recall = item["precision"], item["recall"]
    hit, reached = round(100 * precision), round(100 * recall)
    marked = [
        Part("não pagaram", precision, str(hit), OBSERVED),
        Part("pagaram: alarme falso", 1 - precision, str(100 - hit), OBSERVED_SOFT),
    ]
    missed = [
        Part("tinham recebido o alerta", recall, str(reached), OBSERVED),
        Part("escaparam do alerta", 1 - recall, str(100 - reached), OBSERVED_SOFT),
    ]
    return (
        split_bar(marked, "De cada 100 clientes marcados como alto risco"),
        split_bar(missed, "De cada 100 clientes que não pagaram"),
    )


def default_performance(data: ClientsData) -> str:
    """O acerto do modelo de inadimplência em uma frase que uma pessoa leiga consegue conferir."""
    item = data.results["tasks"]["default"]
    return (
        f"O modelo marcou {integer(item['flagged_clients'])} dos "
        f"{integer(data.results['test_clients'])} clientes como alto risco. Entre eles, "
        f"{percent(item['precision'])} não pagaram, contra {percent(item['positive_rate'])} na "
        f"carteira toda. O alerta ajuda a priorizar, mas {percent(1 - item['recall'])} dos que "
        "não pagaram escaparam do alerta."
    )


def debt_performance(data: ClientsData) -> str:
    """O acerto geral e, separado, o do grupo que a lista chama de "pode ficar endividado"."""
    item = data.results["tasks"]["debt"]
    new = item["new_cases"]
    return (
        f"O modelo usou abril a junho para prever setembro. A AUC foi de "
        f"{number(item['metrics']['auc'], 3)}, contra {number(item['baseline_auc'], 3)} de só "
        f"olhar o uso do limite em junho. Dos {integer(item['flagged_clients'])} clientes "
        f"marcados, {percent(item['precision'])} estavam endividados em setembro, mas a "
        "maioria já estava antes.\n\n"
        "O teste mais difícil é apontar quem **ainda não** estava endividado. Nesse grupo, "
        f"**{percent(new['precision'])} dos {integer(new['flagged_clients'])} marcados ficaram "
        f"endividados**, e o alerta alcançou {percent(new['recall'])} dos casos novos. É esse o "
        'acerto a esperar de "Pode ficar endividado". A previsão da lista olha três meses à frente '
        "de setembro, e a base termina antes disso, então ela não pode ser conferida."
    )


def metrics_table(data: ClientsData) -> pd.DataFrame:
    rows = []
    for task, label in (("default", "Inadimplência"), ("debt", "Endividamento em 3 meses")):
        item = data.results["tasks"][task]
        row = {"Modelo": f"{label} ({cards_model.CANDIDATE_LABELS[item['chosen']]})"}
        for metric, name in (("auc", "AUC"), ("ks", "KS"), ("gini", "Gini")):
            low, high = item["intervals"][metric]
            row[name] = f"{number(item['metrics'][metric], 3)} ({number(low, 3)} a "
            row[name] += f"{number(high, 3)})"
        row["Brier"] = number(item["metrics"]["brier"], 3)
        rows.append(row)
    return pd.DataFrame(rows)


def calibration_chart(data: ClientsData, task: str = "default") -> alt.LayerChart:
    """Previsto contra observado nas dez faixas de risco: pontos na diagonal = bem calibrado."""
    table = pd.DataFrame(data.results["tasks"][task]["calibration"])
    top = float(max(table["predicted"].max(), table["observed"].max())) * 1.05
    scale = alt.Scale(domain=[0, top])
    line = (
        alt.Chart(pd.DataFrame({"predicted": [0, top], "observed": [0, top]}))
        .mark_line(color=REFERENCE, strokeDash=[6, 4])
        .encode(x=alt.X("predicted:Q", scale=scale), y=alt.Y("observed:Q", scale=scale))
    )
    points = (
        alt.Chart(table)
        .mark_circle(size=110, color=OBSERVED, opacity=1)
        .encode(
            x=alt.X(
                "predicted:Q",
                title="Chance prevista",
                axis=alt.Axis(format=".0%", grid=False, tickCount=5),
            ),
            y=alt.Y(
                "observed:Q",
                title="Parte que não pagou",
                axis=alt.Axis(format=".0%", tickCount=5),
            ),
            tooltip=[
                alt.Tooltip("bin:O", title="Faixa de risco"),
                alt.Tooltip("clients:Q", title="Clientes"),
                alt.Tooltip("predicted:Q", title="Previsto", format=".1%"),
                alt.Tooltip("observed:Q", title="Observado", format=".1%"),
            ],
        )
    )
    return finish((line + points).properties(height=300))


AUDIT_LABELS = {"gender": "Gênero", "age": "Idade"}
AGE_ORDER = ("Até 29", "30 a 39", "40 a 49", "50 ou mais")


def audit_table(data: ClientsData) -> pd.DataFrame:
    rows = []
    for attribute, label in AUDIT_LABELS.items():
        groups = data.results["tasks"]["default"]["audit"][attribute]
        if attribute == "age":
            groups = sorted(groups, key=lambda g: AGE_ORDER.index(g["group"]))
        for item in groups:
            rows.append(
                {
                    "Grupo": f"{label}: {item['group']}",
                    "Clientes": item["clients"],
                    "Não pagaram": percent(item["default_rate"], 1),
                    "Marcados como alto risco": percent(item["flagged_rate"], 1),
                    "Marcados entre os que pagaram": percent(item["flagged_among_good"], 1),
                }
            )
    return pd.DataFrame(rows)


def group_label(group: str) -> str:
    """O nome do grupo como se fala: "50 ou mais" vira "50 anos ou mais"."""
    if group in ("Homens", "Mulheres"):
        return group
    return group.replace(" ou mais", " anos ou mais") if "ou mais" in group else f"{group} anos"


def audit_chart(data: ClientsData) -> alt.LayerChart:
    """Bons pagadores marcados por engano em cada grupo: é a diferença que prejudica alguém."""
    rows = []
    for attribute, label in AUDIT_LABELS.items():
        for item in data.results["tasks"]["default"]["audit"][attribute]:
            rows.append(
                {
                    "kind": label,
                    "group": group_label(item["group"]),
                    "wrong": item["flagged_among_good"],
                    "clients": item["clients"],
                }
            )
    order = ["Homens", "Mulheres", *map(group_label, AGE_ORDER)]
    base = alt.Chart(pd.DataFrame(rows)).encode(
        y=alt.Y("group:N", title=None, sort=order),
        x=alt.X("wrong:Q", title=None, axis=None, scale=alt.Scale(domain=[0, 0.18])),
        tooltip=[
            alt.Tooltip("group:N", title="Grupo"),
            alt.Tooltip("wrong:Q", title="Marcados por engano", format=".1%"),
            alt.Tooltip("clients:Q", title="Clientes no grupo", format=","),
        ],
    )
    bars = base.mark_bar(size=16, cornerRadiusEnd=4, color=OBSERVED)
    text = base.mark_text(align="left", dx=6, color=INK, fontSize=12)
    return finish(
        (bars + text.encode(text=alt.Text("wrong:Q", format=".1%"))).properties(height=210)
    )


def audit_summary(data: ClientsData) -> str:
    """As diferenças entre grupos ditas em números, sem depender de abrir a tabela."""
    audit = data.results["tasks"]["default"]["audit"]
    articles = {"Homens": "dos homens", "Mulheres": "das mulheres"}

    def ends(attribute: str) -> tuple[dict, dict]:
        ordered = sorted(audit[attribute], key=lambda g: g["flagged_among_good"])
        return ordered[0], ordered[-1]

    (less, more), (low, high) = ends("gender"), ends("age")
    return (
        "Não. Entre os clientes que **pagaram**, o alerta por engano atinge "
        f"{percent(more['flagged_among_good'], 1)} {articles[more['group']]} e "
        f"{percent(less['flagged_among_good'], 1)} {articles[less['group']]}. Por idade, vai de "
        f"{percent(low['flagged_among_good'], 1)} ({group_label(low['group']).lower()}) a "
        f"{percent(high['flagged_among_good'], 1)} ({group_label(high['group']).lower()})."
    )


AUDIT_NOTE = (
    "Os modelos não recebem gênero nem idade, e mesmo assim o erro difere entre os grupos. Um "
    "banco teria de avaliar essa diferença antes de usar o modelo. No Brasil, a LGPD dá à pessoa o "
    "direito de pedir a revisão de decisões automatizadas."
)


# --- Perdas ------------------------------------------------------------------------------------


def client_label(row: pd.Series) -> str:
    chance = percent(row["default_probability"])
    return f"{row['client']}: {chance} de chance, fatura de {money(row['balance'])}"


def client_losses(client: pd.DataFrame, premises: losses.Premises) -> dict[str, list]:
    """As duas colunas da tela para um cliente: (rótulo, valor, explicação)."""
    row, value = client.iloc[0], losses.simulate(client, premises).iloc[0]
    if row["mean_payment"] > 0:
        months = value["family_total"] / row["mean_payment"]
        effort = (
            f"{number(months)} meses",
            "Tempo para quitar tudo pagando a média dos últimos seis meses, sem juros novos.",
        )
    else:
        effort = ("Sem previsão", "O cliente não fez pagamentos nos últimos seis meses.")
    return {
        "family": [
            ("Dívida que fica em aberto", money(value["exposure"]), "O valor sem pagamento."),
            (
                "Juros do atraso",
                money(value["interest"]),
                f"{percent(premises.annual_rate)} ao ano por {premises.months} meses.",
            ),
            ("Dívida total", money(value["family_total"]), "Dívida mais juros."),
            ("Esforço para quitar", *effort),
            (
                "Crédito que perde",
                money(value["lost_credit"]),
                "Limite livre que o banco tende a bloquear.",
            ),
        ],
        "bank": [
            ("Valor em risco", money(value["exposure"]), "O que o cliente deve ao parar de pagar."),
            (
                "Parte recuperada",
                money(value["recovered"]),
                f"{percent(premises.recovery)} do valor em risco.",
            ),
            ("Perda do valor emprestado", money(value["bank_principal_loss"]), "O que não volta."),
            ("Juros que deixa de receber", money(value["interest"]), "Os mesmos juros da família."),
            ("Perda total", money(value["bank_total_loss"]), "Valor emprestado mais juros."),
        ],
    }


def portfolio_family_losses(clients: pd.DataFrame, premises: losses.Premises) -> list:
    """O lado das famílias na carteira toda; o do banco está na barra de `loss_split`."""
    total = losses.portfolio(clients, premises)
    return [
        (
            "Pessoas que podem não pagar",
            integer(total["expected_defaults"]),
            "Soma das chances de todos os clientes.",
        ),
        (
            "Dívida que ficaria em aberto",
            money(total["expected_family_debt"]),
            "Cada dívida pesada pela chance de não ser paga.",
        ),
        (
            "Juros do atraso",
            money(total["expected_interest"]),
            f"{percent(premises.annual_rate)} ao ano por {premises.months} meses.",
        ),
    ]


def _unbroken(value: float) -> str:
    """Dinheiro com espaço fixo: num título, "NT$" não fica sozinho no fim da linha."""
    return money(value).replace(" ", "\u00a0")


def loss_headline(clients: pd.DataFrame, premises: losses.Premises) -> str:
    """A resposta da página em uma frase, que muda com as premissas."""
    total = losses.portfolio(clients, premises)
    share = percent(total["expected_loss"] / max(total["balance"], 1), 1)
    return f"O banco perderia {_unbroken(total['expected_loss'])}, {share} da dívida da carteira"


def client_headline(client: pd.DataFrame, premises: losses.Premises) -> str:
    row, value = client.iloc[0], losses.simulate(client, premises).iloc[0]
    return (
        f"Se {row['client']} parar de pagar, a família deverá {_unbroken(value['family_total'])} "
        f"e o banco perderá {_unbroken(value['bank_principal_loss'])} do valor emprestado"
    )


def loss_split(clients: pd.DataFrame, premises: losses.Premises) -> str:
    """Para onde vai a dívida da carteira, segundo a previsão: as três partes somam o total."""
    total = losses.portfolio(clients, premises)
    parts = [
        ("seriam perdidos", "expected_loss", PREDICTED),
        ("seriam recuperados pelo banco", "expected_recovered", PREDICTED_SOFT),
        ("seriam pagos em dia", "expected_paid", NEUTRAL),
    ]
    whole = sum(total[key] for _, key, _ in parts)
    title = f"Para onde iriam os {money(whole)} da carteira"
    return split_bar([Part(n, total[key], money(total[key]), c) for n, key, c in parts], title)


def reality_check(clients: pd.DataFrame, premises: losses.Premises) -> str:
    """Compara o previsto com o que ocorreu, usando as mesmas premissas nos dois lados."""
    total = losses.portfolio(clients, premises)
    gap = total["expected_loss"] / total["observed_loss"] - 1 if total["observed_loss"] else 0
    side = "acima" if gap >= 0 else "abaixo"
    return (
        f"O modelo esperava "
        f"{integer(total['expected_defaults'])} clientes sem pagar, e "
        f"{integer(total['observed_defaults'])} não pagaram. Com as mesmas premissas, a perda "
        f"prevista ficou {percent(abs(gap), 1)} {side} da calculada com quem de fato não pagou "
        f"({money(total['expected_loss'])} contra {money(total['observed_loss'])})."
    )


def loss_by_band_chart(clients: pd.DataFrame, premises: losses.Premises) -> alt.LayerChart:
    """Perda prevista e perda calculada com quem de fato não pagou, por faixa de risco."""
    kinds = ("Prevista pelo modelo", "Calculada com quem não pagou")
    rows = []
    for band in BANDS:
        part = clients[clients["band"] == band]
        total = losses.portfolio(part, premises)
        for kind, key in zip(kinds, ("expected_loss", "observed_loss"), strict=True):
            loss = total[key] / 1_000_000
            row = {"band": BAND_LABELS[band], "kind": kind, "loss": loss, "text": number(loss)}
            rows.append(row | {"clients": len(part)})
    table = pd.DataFrame(rows)
    top = max(float(table["loss"].max()) * 1.2, 0.1)  # espaço para o número no fim da barra
    base = alt.Chart(table).encode(
        y=alt.Y("band:N", title="Risco", sort=[BAND_LABELS[b] for b in BANDS]),
        x=alt.X("loss:Q", title=None, axis=None, scale=alt.Scale(domain=[0, top])),
        yOffset=alt.YOffset("kind:N", sort=list(kinds)),
        tooltip=[
            alt.Tooltip("band:N", title="Risco"),
            alt.Tooltip("kind:N", title="Perda"),
            alt.Tooltip("loss:Q", title="NT$ milhões", format=".1f"),
            alt.Tooltip("clients:Q", title="Clientes na faixa", format=","),
        ],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, stroke="white", strokeWidth=2).encode(
        color=alt.Color(
            "kind:N",
            title=None,
            sort=list(kinds),
            scale=alt.Scale(domain=list(kinds), range=[PREDICTED, OBSERVED]),
            legend=alt.Legend(orient="top", direction="vertical", labelLimit=260),
        )
    )
    text = base.mark_text(align="left", dx=6, color=INK, fontSize=12).encode(text="text:N")
    return finish((bars + text).properties(height=240))
