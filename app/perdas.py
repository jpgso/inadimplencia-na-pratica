"""Página de perdas se a previsão se confirmar (ADR-0005). Só desenha a tela."""

import streamlit as st

from credit_risk import clients_view as view
from credit_risk import losses, panel_style

WHOLE, ONE = "A carteira toda", "Um cliente"


def show(place, label: str, value: str, note: str) -> None:
    with place.container(gap=None):
        st.metric(label, value)
        st.caption(note)


st.html(panel_style.CSS)
st.title("E se a previsão se confirmar?")
st.warning(view.DISCLAIMER)
try:
    data = view.load()
except view.PanelDataError as error:
    st.error(str(error))
    st.stop()

scope = st.radio("Ver as perdas de", (WHOLE, ONE), horizontal=True)

# A resposta vem primeiro também no celular, onde as colunas viram uma pilha.
answer, controls = st.columns([5, 2], gap="large")
with controls.container(border=True):
    st.subheader("Suas premissas")
    rate = st.slider("Juros ao ano (%)", 0, 100, 20)
    months = st.slider("Meses de atraso", 1, 24, 6, help="Muda só os juros, não a dívida.")
    recovery = st.slider("Parte recuperada pelo banco (%)", 0, 100, 25)
    draw = st.slider(
        "Uso do limite livre antes do atraso (%)",
        0,
        100,
        0,
        help="Quem entra em dificuldade costuma usar o limite que sobra. Zero considera só a "
        "fatura atual.",
    )
    st.caption(view.PREMISES_NOTE)
premises = losses.Premises(rate / 100, months, recovery / 100, draw / 100)

with answer:
    if scope == WHOLE:
        st.header(view.loss_headline(data.clients, premises))
        st.html(view.loss_split(data.clients, premises))
        st.caption(
            f"A carteira soma as faturas de setembro de 2005. {view.percent(premises.recovery)} do "
            "que não for pago volta para o banco. Os valores são arredondados."
        )
        st.subheader("Para as famílias")
        family = view.portfolio_family_losses(data.clients, premises)
        row = st.container(horizontal=True, gap="small")  # quebra a linha quando falta largura
        for item in family:
            show(row.container(width=250), *item)
    else:
        ranked = view.filter_clients(data.clients, [], [], min_balance=1)
        labels = {row["client"]: view.client_label(row) for _, row in ranked.iterrows()}
        code = st.selectbox("Cliente (do maior para o menor risco)", labels, format_func=labels.get)
        client = ranked[ranked["client"] == code]
        st.header(view.client_headline(client, premises))
        result = view.client_losses(client, premises)
        sides = (("Para a família", "family"), ("Para o banco", "bank"))
        for column, (title, key) in zip(st.columns(2, gap="large"), sides, strict=True):
            column.subheader(title)
            for item in result[key]:
                show(column, *item)
    st.markdown(view.ASSET_NOTE)

if scope == WHOLE:
    st.header("A previsão se confirmou?")
    st.markdown(view.reality_check(data.clients, premises))
    st.markdown("**Perda do valor emprestado por faixa de risco, em NT$ milhões**")
    st.altair_chart(view.loss_by_band_chart(data.clients, premises), width="stretch")
    st.caption(
        "Os dois lados usam as suas premissas: a base diz quem não pagou, mas não quanto o banco "
        "perdeu."
    )
st.caption(f"Fonte: {view.cards.CITATION}")
