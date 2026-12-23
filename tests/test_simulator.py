from dataclasses import replace

import numpy as np
import pytest

from credit_risk import cards, simulator, simulator_view
from credit_risk.simulator import PROFILES


@pytest.fixture(scope="module")
def model():
    return simulator.load(), simulator.thresholds()


def test_fields_reach_the_right_month():
    base = PROFILES["Paga tudo em dia"]
    profile = replace(
        base,
        limit=100.0,
        bill=(10, 20, 30, 40, 50, 60),
        paid=(1, 2, 3, 4, 5, 6),
        status=("2 meses de atraso", *base.status[1:]),
    )
    row = simulator.to_features(profile).iloc[0]
    assert (row["status_0"], row["status_1"]) == (2, -1)
    assert (row["usage_0"], row["usage_5"]) == (0.1, 0.6)
    assert (row["paid_share_0"], row["paid_share_5"]) == (0.01, 0.06)


def test_saved_model_ranks_the_profiles(model):
    p = {name: simulator.score(model[0], profile, model[1]) for name, profile in PROFILES.items()}
    good, tight, late = (p[name].probability for name in PROFILES)
    assert (good, tight, late) == pytest.approx((0.0391, 0.1255, 0.6625), abs=1e-3)
    assert p["Começou a atrasar"].band == "alto"
    assert p["Paga tudo em dia"].band == "baixo"


def test_contributions_add_up_to_the_score(model):
    import xgboost

    profile = PROFILES["Começou a atrasar"]
    result = simulator.score(*[model[0], profile, model[1]])
    X = simulator.to_features(profile)[model[0].feature_names]
    base = model[0].predict(xgboost.DMatrix(X), pred_contribs=True)[0, -1]
    logit = np.log(result.probability / (1 - result.probability))
    assert sum(result.contributions.values()) + base == pytest.approx(logit, abs=1e-4)


def test_model_does_not_ask_for_personal_data(model):
    assert not set(cards.SENSITIVE) & set(model[0].feature_names)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"limit": 0.0}, "limite"),
        ({"bill": (np.nan,) * 6}, "Preencha"),
        ({"paid": (-1.0,) * 6}, "negativos"),
        ({"bill": (1e9,) * 6}, "uma vez e meia"),
        ({"status": (None,) * 6}, "situação"),
    ],
)
def test_bad_input_is_explained(change, message):
    found = simulator.problems(replace(PROFILES["Paga tudo em dia"], **change))
    assert any(message in text for text in found)


def test_presets_are_valid():
    assert all(simulator.problems(p) == [] for p in PROFILES.values())


def test_band_text_uses_the_saved_threshold(model):
    result = simulator.score(model[0], PROFILES["Começou a atrasar"], model[1])
    assert "34%" in simulator_view.band_text(result, model[1])
