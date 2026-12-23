"""Simulador de crédito (ADR-0005). Só desenha a tela; as contas vêm de `credit_risk.simulator`."""

import pandas as pd
import streamlit as st

from credit_risk import cards, panel_style, simulator
from credit_risk import simulator_view as view


@st.cache_resource
def resources():
    return simulator.load(), simulator.thresholds()


st.html(panel_style.CSS)
st.title("Simulador de crédito")
st.warning(view.DISCLAIMER)
booster, block = resources()

name = st.selectbox("Comece de um cliente inventado", list(simulator.PROFILES), index=2)
preset = simulator.PROFILES[name]
form, answer = st.columns([3, 2], gap="large")
with form:
    limit = st.number_input(
        "Limite do cartão (NT$)",
        10_000,
        simulator.MAX_LIMIT,
        int(preset.limit),
        step=10_000,
        key=f"limite {name}",
    )
    table = st.data_editor(
        pd.DataFrame(
            {
                "Situação": preset.status,
                "Fatura": preset.bill,
                "Pagamento": preset.paid,
            },
            index=pd.Index([m.capitalize() for m in cards.MONTH_NAMES.values()], name="Mês"),
        ),
        key=f"meses {name}",
        width="stretch",
        column_config={
            "Situação": st.column_config.SelectboxColumn(
                options=list(simulator.STATUS), required=True
            ),
            "Fatura": st.column_config.NumberColumn(min_value=0, required=True, width=90),
            "Pagamento": st.column_config.NumberColumn(min_value=0, required=True, width=90),
        },
    )
    st.caption(view.FORM_NOTE)

profile = simulator.Profile(
    float(limit),
    tuple(table["Situação"]),
    tuple(table["Fatura"]),
    tuple(table["Pagamento"]),
)
with answer:
    errors = simulator.problems(profile)
    if errors:
        for error in errors:
            st.error(error)
        st.stop()
    result = simulator.score(booster, profile, block)
    st.metric("Chance de não pagar a fatura seguinte", view.chance(result))
    st.markdown(view.band_text(result, block))
    st.markdown("**O que pesou nesta conta**")
    st.altair_chart(view.contributions_chart(result), width="stretch")
    st.caption(view.CHART_NOTE)

st.header("O que este número pode dizer")
st.markdown(view.LIMITS)
st.caption(f"Fonte: {cards.CITATION}")
