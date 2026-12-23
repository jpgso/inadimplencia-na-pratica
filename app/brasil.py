"""Página do Brasil: situação das famílias e previsão de 12 meses (ADR-0005).

Só desenha a tela; números, textos e gráficos vêm de `credit_risk.brasil_view`.
"""

import streamlit as st

from credit_risk import brasil_view as view
from credit_risk import panel_style

st.html(panel_style.CSS)
st.title("A situação das famílias no Brasil")
try:
    data = view.load()
except view.PanelDataError as error:
    st.error(str(error))
    st.stop()

st.markdown(view.headline(data.table))
series = zip(st.columns(3), view.bcb.SERIES, view.cards(data.table), strict=True)
for column, name, card in series:
    with column.container(border=True):
        st.metric(card.label, card.value, card.delta, delta_color="inverse", help=card.help)
        st.altair_chart(view.history_chart(data.table, name), width="stretch")
        st.caption(card.month)
st.caption("Cada gráfico tem a sua escala, que não começa no zero. O período é o mesmo nos três.")
st.info(view.rule_note())

st.header("Previsão para os próximos 12 meses")
names = view.forecast.FORECAST_SERIES
for tab, name in zip(st.tabs([view.bcb.SERIES[n].label for n in names]), names, strict=True):
    with tab:
        forecast_cards = view.forecast_cards(data, name)
        for column, (label, value, note) in zip(st.columns(4), forecast_cards, strict=True):
            with column.container(gap=None):
                st.metric(label, value)
                st.caption(note)
        st.altair_chart(view.forecast_chart(data, name), width="stretch")

        st.subheader("Dá para confiar nesta previsão?")
        text, chart = st.columns([2, 3], gap="large")
        text.markdown(view.forecast_summary(data, name))
        text.markdown(
            "O gráfico mostra o erro médio, em pontos percentuais, em meses que a previsão não "
            "viu. Quanto mais à esquerda, melhor."
        )
        chart.altair_chart(view.error_chart(data, name), width="stretch")
        with st.expander("Como a previsão foi feita e testada"):
            st.write(view.method_note(data, name))
            st.dataframe(view.error_table(data, name), hide_index=True, width="stretch")

with st.expander("Ver os números em tabela, desde o início de cada série"):
    st.dataframe(view.values_table(data.table), hide_index=True, width="stretch")
st.caption(view.SOURCE_NOTE)
st.caption(view.sources())
