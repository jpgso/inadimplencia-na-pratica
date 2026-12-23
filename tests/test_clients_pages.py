"""Páginas de clientes e de perdas: contas, textos e tela, com os arquivos publicados."""

import re

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from credit_risk import PROJECT_ROOT, cards_model, clients_view, losses


@pytest.fixture
def data():
    return clients_view.load()


def one(**changes) -> pd.DataFrame:
    row = {
        "client": "C1",
        "credit_limit": 1000,
        "balance": 400,
        "mean_payment": 50.0,
        "default_probability": 0.5,
        "defaulted": 1,
    }
    return pd.DataFrame([row | changes])


def test_losses_by_hand():
    value = losses.simulate(one(), losses.Premises(0.20, 12, 0.25, 0.5)).iloc[0]
    assert value["exposure"] == 700  # 400 da fatura + metade dos 600 livres
    assert value["interest"] == pytest.approx(140)
    assert value["bank_principal_loss"] == 525
    assert value["bank_total_loss"] == pytest.approx(665)
    assert value["lost_credit"] == 300


def test_balance_over_the_limit_has_no_free_credit():
    value = losses.simulate(one(balance=1500), losses.Premises(limit_draw=1.0)).iloc[0]
    assert (value["exposure"], value["lost_credit"]) == (1500, 0)


def test_portfolio_weighs_by_probability_and_compares_with_what_happened():
    clients = pd.concat([one(), one(default_probability=0.1, defaulted=0)])
    total = losses.portfolio(clients, losses.Premises(recovery=0.25))
    assert total["expected_loss"] == pytest.approx(0.6 * 300)
    assert total["observed_loss"] == 300


def test_current_debt_does_not_grow_with_the_limit_premise():
    """A dívida de hoje é a soma das faturas; só a perda muda com o limite livre."""
    low, high = (losses.portfolio(one(), losses.Premises(limit_draw=d)) for d in (0.0, 0.5))
    assert low["balance"] == high["balance"] == 400
    assert high["expected_loss"] > low["expected_loss"]


@pytest.mark.parametrize("bad", [{"recovery": 1.2}, {"limit_draw": -0.1}, {"annual_rate": -1}])
def test_impossible_premises_are_refused(bad):
    with pytest.raises(ValueError):
        losses.Premises(**bad)


def test_published_list_has_no_sensitive_data(data):
    columns = " ".join(data.clients.columns)
    assert not re.search(r"sex|gender|\bage\b|education|marriage", columns)
    assert data.clients["client"].is_unique
    assert data.clients["default_probability"].between(0, 1).all()


def test_published_numbers_can_be_recomputed_from_the_list(data):
    """O leitor confere o acerto com o próprio CSV: as duas contas têm de bater."""
    item = data.results["tasks"]["default"]
    high = data.clients[data.clients["band"] == "alto"]
    assert len(high) == item["flagged_clients"]
    assert high["defaulted"].mean() == pytest.approx(item["precision"], abs=1e-4)
    recall = high["defaulted"].sum() / data.clients["defaulted"].sum()
    assert recall == pytest.approx(item["recall"], abs=1e-4)


def test_published_aggregates_have_no_small_groups(data):
    for groups in data.results["tasks"]["default"]["audit"].values():
        assert min(g["clients"] for g in groups) >= cards_model.MIN_GROUP


def test_filters_sort_by_risk(data):
    chosen = clients_view.filter_clients(data.clients, ["alto"], ["Já endividado"], 1000)
    assert set(chosen["band"]) == {"alto"}
    assert chosen["balance"].min() >= 1000
    assert chosen["default_probability"].is_monotonic_decreasing
    assert len(clients_view.filter_clients(data.clients, [], [])) == len(data.clients)


def test_order_by_money_puts_the_largest_debt_at_risk_first(data):
    chosen = clients_view.filter_clients(data.clients, ["alto"], [], order="money")
    assert chosen["at_risk"].is_monotonic_decreasing
    first = chosen.iloc[0]
    assert first["at_risk"] == pytest.approx(first["default_probability"] * first["balance"])


@pytest.mark.parametrize("draw", [0.0, 0.5])
def test_loss_bar_parts_add_up(data, draw):
    """Perdido, recuperado e pago somam a fatura mais o limite que seria usado."""
    premises = losses.Premises(limit_draw=draw)
    total = losses.portfolio(data.clients, premises)
    values = losses.simulate(data.clients, premises)
    drawn = data.clients["default_probability"] * (values["exposure"] - data.clients["balance"])
    parts = total["expected_loss"] + total["expected_recovered"] + total["expected_paid"]
    assert parts == pytest.approx(total["balance"] + drawn.sum())


def test_table_uses_portuguese_numbers(data):
    shown = clients_view.client_table(data.clients[data.clients["balance"] > 1000].head(1))
    assert re.search(r">\d{1,3}(\.\d{3})+<", shown.to_html())


def test_uneven_errors_are_said_in_the_page(data):
    text = clients_view.audit_summary(data)
    assert "12,8% dos homens" in text
    assert "10,3% das mulheres" in text


def test_empty_filter_says_what_to_do():
    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "clientes.py"), default_timeout=60).run()
    at.number_input[0].set_value(100_000_000).run()
    assert not at.exception
    assert "Retire um filtro" in at.info[0].value


def test_performance_text_admits_what_escaped(data):
    assert "escaparam do alerta" in clients_view.default_performance(data)
    text = clients_view.debt_performance(data)
    assert "não pode ser conferida" in text
    new = data.results["tasks"]["debt"]["new_cases"]
    assert f"{clients_view.percent(new['precision'])} dos" in text


def test_client_without_payments_has_no_payoff_time():
    result = clients_view.client_losses(one(mean_payment=0.0), losses.Premises())
    assert ("Esforço para quitar", "Sem previsão") in [item[:2] for item in result["family"]]


def test_missing_file_is_named(tmp_path):
    with pytest.raises(clients_view.PanelDataError, match=r"x\.csv"):
        clients_view.load(tmp_path / "x.csv")


@pytest.mark.parametrize("page", ["clientes.py", "perdas.py"])
def test_pages_open_and_say_the_clients_are_not_brazilian(page):
    at = AppTest.from_file(str(PROJECT_ROOT / "app" / page), default_timeout=60).run()
    assert not at.exception
    assert not at.error
    assert "Taiwan" in at.warning[0].value


def test_losses_page_reacts_to_premises_and_client():
    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "perdas.py"), default_timeout=60).run()
    before = [m.value for m in at.metric]
    at.slider[2].set_value(100).run()
    assert "O banco perderia NT$\u00a00," in at.header[0].value
    at.slider[0].set_value(100).run()
    assert [m.value for m in at.metric] != before
    at.radio[0].set_value("Um cliente").run()
    assert not at.exception
    assert "Dívida total" in [m.label for m in at.metric]
