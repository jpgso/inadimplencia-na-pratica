"""Regras que respondem H1, H2 e H3, escritas antes de os modelos serem comparados (ADR-0003).

As funções recebem números prontos: não carregam dados e não escolhem nada.
"""

from dataclasses import dataclass

MIN_GAIN = 0.01  # ganho de AUC que muda alguma decisão de crédito
THESIS_CEILING = 0.15  # o "até 15%" do TCC, lido como ganho relativo de Gini
MIN_OVERLAP = 0.7  # as 10 variáveis mais importantes têm de se repetir entre os treinos
ADDITIVITY_TOL = 1e-4

CONFIRMED = "confirmada"
SMALL = "confirmada com ganho pequeno"
PARTIAL = "parcialmente confirmada"
NOT_CONFIRMED = "não confirmada"
CONTRADICTED = "contrariada"


@dataclass(frozen=True)
class Difference:
    """Diferença de AUC entre dois modelos, com o intervalo de 95%."""

    estimate: float
    lower: float
    upper: float


def classify_gain(diff: Difference) -> str:
    if diff.upper < 0:
        return CONTRADICTED
    if diff.lower <= 0:
        return NOT_CONFIRMED
    return CONFIRMED if diff.estimate >= MIN_GAIN else SMALL


def h1(against_traditional: list[Difference]) -> str:
    """O XGBoost tem de superar os dois modelos tradicionais: vale a pior das respostas."""
    order = (CONTRADICTED, NOT_CONFIRMED, SMALL, CONFIRMED)
    return min((classify_gain(d) for d in against_traditional), key=order.index)


def h2(gains: list[Difference]) -> str:
    """O comportamento ajuda? Olha só a existência do ganho, modelo a modelo."""
    positive = sum(d.lower > 0 for d in gains)
    if positive == len(gains):
        return CONFIRMED
    return PARTIAL if positive else NOT_CONFIRMED


def relative_gini_gain(auc_with: float, auc_without: float) -> float:
    return (2 * auc_with - 1) / (2 * auc_without - 1) - 1


def h3(diff: Difference, additivity_error: float, overlap: float) -> str:
    """O modelo explicado é mais preciso que o Scorecard, com explicação exata e estável?"""
    if additivity_error > ADDITIVITY_TOL:
        return NOT_CONFIRMED
    gain = classify_gain(diff)
    if gain in (CONTRADICTED, NOT_CONFIRMED):
        return gain
    return CONFIRMED if gain == CONFIRMED and overlap >= MIN_OVERLAP else PARTIAL
