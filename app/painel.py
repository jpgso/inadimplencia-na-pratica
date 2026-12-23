"""Entrada do painel completo (ADR-0005). Rodar: `uv run just painel`.

As quatro páginas abrem num clone novo: resultados e modelo do simulador vão no repositório.
"""

import streamlit as st

from credit_risk import panel_style

st.set_page_config(page_title="Painel de risco de crédito (estudo)", layout="wide")
page = st.navigation(
    [
        st.Page(
            "brasil.py", title="Famílias no Brasil", icon=":material/monitoring:", default=True
        ),
        st.Page("clientes.py", title="Clientes em risco", icon=":material/group:"),
        st.Page("perdas.py", title="Se a previsão se confirmar", icon=":material/account_balance:"),
        st.Page(
            "simulador.py",
            title="Simulador de crédito",
            icon=":material/tune:",
        ),
    ]
)
st.sidebar.html(panel_style.COLOR_KEY)
page.run()
