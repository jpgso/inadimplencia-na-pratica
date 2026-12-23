"""Página de clientes em risco, na base aberta da UCI (ADR-0005). Só desenha a tela."""

import streamlit as st

from credit_risk import clients_view as view
from credit_risk import panel_style

st.html(panel_style.CSS)
st.title("Clientes em risco")
st.warning(view.DISCLAIMER)
try:
    data = view.load()
except view.PanelDataError as error:
    st.error(str(error))
    st.stop()

for column, (label, value, note) in zip(st.columns(4), view.overview(data.clients), strict=True):
    with column.container(gap=None):
        st.metric(label, value)
        st.caption(note)

st.header("Dá para confiar no alerta?")
left, right = st.columns([3, 2], gap="large")
with left:
    for bar in view.alert_bars(data):
        st.html(bar)
with right:
    st.markdown(view.default_performance(data))
    st.markdown("Estes clientes não participaram do treino. O resultado foi medido uma única vez.")

st.header("Onde está a dívida em risco")
st.markdown(view.matrix_summary(data.clients))
st.altair_chart(view.risk_debt_chart(data.clients), width="stretch")
st.caption("A porcentagem e a cor mostram a parte da dívida em risco que está em cada grupo.")
with st.expander("O que significa cada grupo"):
    st.markdown(view.DEFINITIONS)

st.header("Quem são")
first, second, third, fourth = st.columns(4)
order = first.selectbox("Ordenar por", list(view.ORDERS), format_func=view.ORDERS.get)
bands = second.multiselect(
    "Risco de inadimplência",
    view.BANDS,
    default=["alto"],
    format_func=view.BAND_LABELS.get,
    placeholder="Todos",
)
states = third.multiselect("Endividamento", view.DEBT_STATES, placeholder="Todos")
min_balance = fourth.number_input("Fatura a partir de (NT$)", min_value=0, step=10_000)
chosen = view.filter_clients(data.clients, bands, states, min_balance, order)
if chosen.empty:
    st.info("Nenhum cliente atende a esses filtros. Retire um filtro ou reduza a fatura mínima.")
else:
    st.caption(f"{view.integer(len(chosen))} clientes. Valores em dólares taiwaneses (NT$).")
    st.dataframe(
        view.client_table(chosen),
        hide_index=True,
        width="stretch",
        column_config={
            "Chance de não pagar": st.column_config.ProgressColumn(
                format="%.0f%%", min_value=0, max_value=100, color=panel_style.PREDICTED
            ),
        },
    )
st.caption(view.PRIVACY_NOTE)

st.header("O alerta erra igual para todos?")
left, right = st.columns([2, 3], gap="large")
left.markdown(view.audit_summary(data))
left.markdown(view.AUDIT_NOTE)
right.markdown("**Bons pagadores marcados como alto risco por engano**")
right.altair_chart(view.audit_chart(data), width="stretch")

st.header("Detalhes dos modelos")
left, right = st.columns(2, gap="large")
with left:
    st.markdown("**Chance prevista e o que aconteceu, em dez faixas de risco**")
    st.altair_chart(view.calibration_chart(data), width="stretch")
    st.caption("Quanto mais perto da linha tracejada, mais a chance prevista bate com a realidade.")
with right:
    st.markdown("**Modelo de endividamento**")
    st.markdown(view.debt_performance(data))
with st.expander("Medidas técnicas, com intervalo de 95%"):
    st.dataframe(view.metrics_table(data), hide_index=True, width="stretch")
with st.expander("Tabela completa por gênero e idade"):
    st.dataframe(view.audit_table(data), hide_index=True, width="stretch")
st.caption(f"Fonte: {view.cards.CITATION}")
