"""As regras das três hipóteses, com diferenças inventadas."""

import pytest

from credit_risk import hypotheses
from credit_risk.hypotheses import Difference

BIG, SMALL = Difference(0.02, 0.015, 0.025), Difference(0.005, 0.001, 0.009)
UNSURE, WORSE = Difference(0.02, 0.0, 0.04), Difference(-0.02, -0.03, -0.01)


@pytest.mark.parametrize(
    ("diff", "answer"),
    [
        (BIG, "confirmada"),
        (SMALL, "confirmada com ganho pequeno"),
        (UNSURE, "não confirmada"),
        (WORSE, "contrariada"),
    ],
)
def test_h1_takes_the_worst_answer_among_the_rivals(diff, answer):
    assert hypotheses.h1([BIG, diff]) == answer


def test_h2_needs_a_gain_in_every_model():
    assert hypotheses.h2([BIG, SMALL]) == "confirmada"
    assert hypotheses.h2([BIG, UNSURE]) == "parcialmente confirmada"
    assert hypotheses.h2([UNSURE, WORSE]) == "não confirmada"
    assert hypotheses.relative_gini_gain(0.8, 0.75) == pytest.approx(0.2)


@pytest.mark.parametrize(
    ("diff", "error", "overlap", "answer"),
    [
        (BIG, 1e-6, 0.9, "confirmada"),
        (BIG, 1e-6, 0.5, "parcialmente confirmada"),  # explicação instável
        (SMALL, 1e-6, 0.9, "parcialmente confirmada"),
        (BIG, 1e-3, 0.9, "não confirmada"),  # a soma não reproduz o modelo
        (UNSURE, 1e-6, 0.9, "não confirmada"),
    ],
)
def test_h3_needs_precision_and_a_faithful_stable_explanation(diff, error, overlap, answer):
    assert hypotheses.h3(diff, error, overlap) == answer
