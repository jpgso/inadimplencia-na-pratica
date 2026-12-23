"""O modelo final, a fila de prioridades, as explicações e a auditoria de viés."""

import numpy as np
import pandas as pd
import pytest

from credit_risk import decision, explain, fairness, features, final_model
from credit_risk.validation import folds


@pytest.fixture
def fitted(gold):
    X, y = gold[final_model.COLUMNS], gold[features.TARGET]
    return final_model.build(final_model.COLUMNS).fit(X, y), X, y


def test_one_more_month_late_updates_the_summary_columns(gold):
    X = gold[final_model.COLUMNS]
    worse = final_model.worsen(X, lag=2)
    status = [f"status_{i}" for i in range(6)]
    assert (worse["status_2"] == X["status_2"].clip(lower=0) + 1).all()
    assert (worse["late_months"] == (worse[status] > 0).sum(axis=1)).all()
    assert (worse["worst_status"] == worse[status].max(axis=1)).all()
    untouched = [c for c in X if c not in ("status_2", "late_months", "worst_status")]
    pd.testing.assert_frame_equal(worse[untouched], X[untouched])


def test_paying_more_updates_the_share_of_the_debt_paid(gold):
    X = gold[final_model.COLUMNS]
    more = final_model.pay_more(X, lag=2)
    assert more["paid_share_2"].to_numpy() == pytest.approx(X["paid_share_2"] + 0.1)
    # A mesma conta do SQL: pagamento médio sobre dívida média, até 1.
    paid = more[[f"paid_share_{i}" for i in range(6)]].mean(axis=1)
    owed = more[[f"usage_{i}" for i in range(6)]].clip(lower=0).mean(axis=1)
    expected = (paid / owed.where(owed > 0)).clip(upper=1).fillna(1)
    assert more["paid_to_owed"].to_numpy() == pytest.approx(expected)
    untouched = [c for c in X if c not in ("paid_share_2", "paid_to_owed")]
    pd.testing.assert_frame_equal(more[untouched], X[untouched])


def test_delays_can_only_raise_the_chance_and_payments_only_lower_it():
    rules = final_model.build(final_model.COLUMNS).get_params()["monotone_constraints"]
    ways = {way: {c for c in rules if rules[c] == way} for way in (1, -1)}
    assert ways[1] == {*(f"status_{i}" for i in range(6)), "late_months", "worst_status"}
    assert ways[-1] == {*(f"paid_share_{i}" for i in range(6)), "paid_to_owed"}


@pytest.mark.parametrize("change", ["delay", "payment"])
def test_the_chance_never_goes_the_wrong_way(fitted, change):
    model, X, y = fitted
    assert set(final_model.contradictions(model, X)[change].values()) == {0}
    # A checagem enxerga o defeito: o modelo sem a trava cai nela.
    free = final_model.build(final_model.COLUMNS, coherent=False).fit(X, y)
    assert max(final_model.contradictions(free, X)[change].values()) > 0


def test_debt_scores_come_from_models_that_did_not_see_the_client(warehouse, monkeypatch):
    past, today = (
        warehouse.table(f"gold.{t}").df().set_index(features.ID).sort_index()
        for t in ("debt_training", "debt_today")
    )
    trained = []

    class Spy:
        def fit(self, X, y):
            trained.append(set(X.index))
            return self

        def predict_proba(self, X):
            assert not set(X.index) & trained[-1]
            return np.column_stack([X["usage_0"], X["usage_0"]])

    monkeypatch.setattr(final_model, "build", lambda columns, coherent: coherent or Spy())
    scores = final_model.debt_scores(past, today)
    assert len(trained) == 5
    pd.testing.assert_series_equal(scores["september"], past["usage_0"], check_names=False)
    pd.testing.assert_series_equal(scores["december"], today["usage_0"], check_names=False)


def test_reach_counts_people_and_money():
    y, bill = pd.Series([1, 0, 1, 0]), pd.Series([100, 50, 300, 0])
    block = decision.reach(pd.Index([2, 1, 3]), y, bill)
    assert block == {
        "clients": 3,
        "defaulters": 1,
        "good_payers": 2,
        "precision": 0.3333,
        "recall": 0.5,
        "money": 0.75,
    }


def test_money_gain_matches_the_two_queues_counted_apart(gold):
    lost = decision.balance(gold) * gold[features.TARGET]
    order = decision.priorities(gold, gold["status_0"].clip(lower=0) / 10)
    first = {n: decision.queue(order[n])[:80] for n in ("expected", "random")}
    expected = (lost[first["expected"]].sum() - lost[first["random"]].sum()) / lost.sum()
    gain = decision.money_gain(order["expected"], order["random"], lost, n_boot=200)
    assert gain["diff"] == pytest.approx(expected, abs=1e-4)
    assert 0 < gain["lower"] < gain["diff"] < gain["upper"]
    same = decision.money_gain(order["bill"], order["bill"], lost, n_boot=20)
    assert same == {"diff": 0, "lower": 0, "upper": 0}


def test_the_simple_rival_uses_the_rate_of_other_clients(gold):
    rate = decision.rate_by_delay(gold)
    _, train, valid = next(folds(gold[features.TARGET], repeats=1))
    client = gold.iloc[valid[0]]
    others = gold.iloc[train]
    same = others["status_0"].clip(0, 3) == np.clip(client["status_0"], 0, 3)
    assert rate.iloc[valid[0]] == pytest.approx(others.loc[same, features.TARGET].mean())


def test_the_money_queue_multiplies_the_chance_by_the_bill(gold):
    chance = pd.Series(np.linspace(0, 1, len(gold)), index=gold.index)
    order = decision.priorities(gold, chance)
    bill = (gold["usage_0"] * gold["credit_limit"]).round().clip(lower=0)
    pd.testing.assert_series_equal(order["expected"], chance * bill, check_names=False)


def test_ties_in_the_delay_rule_go_to_the_larger_bill(gold):
    order = decision.queue(decision.priorities(gold, gold["usage_0"])["rule"])
    ranked = gold.loc[order]
    late = ranked["status_0"].clip(lower=0)
    assert late.is_monotonic_decreasing
    bill = decision.balance(ranked)
    assert all(part.is_monotonic_decreasing for _, part in bill.groupby(late))


def test_the_parts_of_an_explanation_sum_to_the_model_output(fitted):
    model, X, _ = fitted
    values, error = explain.shap_values(model, X)
    assert values.shape == X.shape and error < 1e-4
    assert explain.importance(values).index[0] in final_model.COLUMNS


def test_stability_compares_the_top_of_each_ranking():
    names = [f"v{i}" for i in range(20)]
    first = pd.Series(range(20, 0, -1), index=names)
    same = explain.stability([first, first])
    assert same["mean_overlap"] == same["mean_rank_correlation"] == 1
    reversed_ = pd.Series(range(20, 0, -1), index=names[::-1])
    assert explain.stability([first, reversed_])["min_overlap"] == 0


def test_alerts_mark_the_highest_scores_and_split_ties_by_lottery():
    score = np.array([0.9, 0.1, 0.8, 0.2, 0.3])
    assert fairness.alerts(score, 0.4).tolist() == [True, False, True, False, False]
    assert fairness.alerts(np.zeros(100), 0.2).sum() == 20


def test_audit_matches_the_rates_counted_by_hand():
    # Homens: 1 de 4 bons alertado; mulheres: 2 de 4. Entre os maus, todos alertados nos dois.
    group = pd.Series(["M"] * 6 + ["F"] * 6)
    y = np.array([0, 0, 0, 0, 1, 1] * 2)
    flagged = np.array([1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1], dtype=bool)
    result = fairness.audit(y, flagged[None, :], group, n_boot=200)
    assert result["groups"]["M"]["alert_among_good"] == 0.25
    assert result["groups"]["F"]["alert_among_good"] == 0.5
    assert result["equalized_odds"]["value"] == 0.25
    assert result["parity"]["value"] == pytest.approx(4 / 6 - 3 / 6, abs=1e-4)
    low, high = result["parity"]["interval"]
    assert 0 <= low < high <= 1


def test_mitigation_scores_new_clients_without_knowing_their_group(gold):
    X, y = gold[final_model.COLUMNS], gold[features.TARGET]
    # O grupo só existe para quem está no treino: pedir o de outro cliente daria erro.
    score = fairness.mitigated(gold["sex"].iloc[:300])
    values, _ = score(X.iloc[:300], y.iloc[:300], X.iloc[300:])
    assert values.shape == (100,) and ((values >= 0) & (values <= 1)).all()
