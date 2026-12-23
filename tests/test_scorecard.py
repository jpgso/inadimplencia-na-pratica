"""A ficha de pontos: faixas, sentido dos pontos e a soma feita à mão."""

import numpy as np
import pandas as pd
import pytest

from credit_risk import features
from credit_risk.scorecard import Bins, Scorecard, chance, merge


@pytest.fixture
def card(gold):
    X, y = gold[list(features.FEATURE_SETS["completo"])], gold[features.TARGET]
    return Scorecard(5).fit(X, y), X, y


def test_neighbour_bands_merge_until_the_risk_only_rises():
    good, bad = np.array([90, 70, 80, 40]), np.array([10, 30, 20, 60])
    assert merge(good, bad, rising=True) == [[0], [1, 2], [3]]  # 30% e 20% viram 25%


def test_a_band_with_few_clients_joins_the_neighbour_of_similar_risk():
    good, bad = np.array([900, 9, 700]), np.array([100, 2, 300])  # 10%, 18% e 30%
    assert merge(good, bad, rising=True) == [[0, 1], [2]]


def test_bands_cover_every_value_and_unknown_categories_weigh_nothing(gold):
    y = gold[features.TARGET].to_numpy()
    late = Bins(gold["status_0"], y)
    extremes = late.transform(pd.Series([-1e9, 1e9]))
    assert extremes[0] == late.woe[0] and extremes[1] == late.woe[-1]
    school = Bins(gold["education"], y)
    assert school.transform(pd.Series(["categoria nova"]))[0] == 0


def test_safer_bands_are_worth_more_points(card):
    model, _, _ = card
    table = model.points_table()
    assert (table.groupby("variable")["points"].min() == 0).all()
    for _, bands in table.groupby("variable"):
        by_risk = bands.sort_values("default_rate")["points"].to_numpy()
        assert (np.diff(by_risk) <= 0).all()


def test_whole_points_give_almost_the_same_chance_as_the_model(card):
    model, X, _ = card
    printed = chance(model.points(X), model.odds_at_zero())
    assert np.abs(printed - model.predict_proba(X)[:, 1]).max() < 0.03


def test_twenty_points_double_the_odds():
    low, high = chance(np.array([10, 30]), odds_at_zero=0.5)
    assert (1 - high) / high == pytest.approx(2 * (1 - low) / low)


def test_only_variables_that_keep_every_sign_right_come_in(card):
    model, _, _ = card
    assert 1 <= len(model.variables_) <= 5
    assert (model.regression_.coef_ < 0).all()


def test_a_variable_whose_points_would_come_out_backwards_stays_out():
    # `b` acompanha `a`. Com `a` na conta, mais `b` é mais risco: os pontos dela inverteriam.
    rng = np.random.default_rng(0)
    a = rng.normal(size=4000)
    b = a + rng.normal(scale=0.5, size=4000)
    y = pd.Series((rng.uniform(size=4000) < 1 / (1 + np.exp(2 * a - b))).astype(int))
    X = pd.DataFrame({"a": a, "b": b})
    assert Scorecard(5).fit(X, y).variables_ == ["a"]
    assert (Scorecard(None).fit(X, y).regression_.coef_ > 0).any()


def test_the_free_version_keeps_every_variable_with_enough_information(gold):
    X, y = gold[list(features.FEATURE_SETS["completo"])], gold[features.TARGET]
    model = Scorecard(None).fit(X, y)
    assert model.variables_ == [c for c in X if model.bins_[c].iv >= 0.02]
