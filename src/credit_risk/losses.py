"""Perdas se a previsão se confirmar: a conta da família e a do banco (ADR-0005).

A base não traz juros cobrados nem quanto o banco recuperou. Esses números são premissas que a
pessoa ajusta na tela; nada aqui foi medido. A conta é a usual em risco de crédito: chance de
inadimplência x valor exposto x parte não recuperada.
"""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Premises:
    """As quatro premissas da simulação, todas em fração, menos `months`."""

    annual_rate: float = 0.20
    months: int = 6
    recovery: float = 0.25
    limit_draw: float = 0.0  # parte do limite livre usada antes de parar de pagar

    def __post_init__(self) -> None:
        for name in ("recovery", "limit_draw"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} fica entre 0 e 1.")
        if self.annual_rate < 0 or self.months < 0:
            raise ValueError("Juros e meses não podem ser negativos.")

    @property
    def interest_factor(self) -> float:
        """Juros compostos de `months` meses sobre 1 de dívida."""
        return (1 + self.annual_rate) ** (self.months / 12) - 1


def simulate(clients: pd.DataFrame, premises: Premises) -> pd.DataFrame:
    """Valores por cliente se ele deixar de pagar. Precisa de `credit_limit` e `balance`."""
    free = (clients["credit_limit"] - clients["balance"]).clip(lower=0)
    exposure = clients["balance"] + premises.limit_draw * free
    interest = exposure * premises.interest_factor
    recovered = exposure * premises.recovery
    return pd.DataFrame(
        {
            "exposure": exposure,
            "interest": interest,
            "family_total": exposure + interest,
            "lost_credit": free - premises.limit_draw * free,
            "recovered": recovered,
            "bank_principal_loss": exposure - recovered,
            "bank_total_loss": exposure - recovered + interest,
        }
    )


def portfolio(clients: pd.DataFrame, premises: Premises) -> dict[str, float]:
    """Totais: o previsto (peso da probabilidade) e o que ocorreu com quem de fato não pagou."""
    values = simulate(clients, premises)
    p, defaulted = clients["default_probability"], clients["defaulted"]
    return {
        "clients": len(clients),
        "balance": float(clients["balance"].sum()),
        "expected_defaults": float(p.sum()),
        "observed_defaults": int(defaulted.sum()),
        "expected_loss": float((p * values["bank_principal_loss"]).sum()),
        "observed_loss": float((defaulted * values["bank_principal_loss"]).sum()),
        "expected_interest": float((p * values["interest"]).sum()),
        "expected_family_debt": float((p * values["exposure"]).sum()),
        "expected_recovered": float((p * values["recovered"]).sum()),
        "expected_paid": float(((1 - p) * clients["balance"]).sum()),
    }
