"""Quem procurar primeiro quando só dá para falar com 20% dos clientes (ADR-0008).

Cada critério põe os clientes em fila. A medida é o que os primeiros da fila alcançam: quantos dos
que não pagaram estão ali e quanto do dinheiro que ficou sem pagar.
"""

import numpy as np
import pandas as pd

from credit_risk import REPORTS_DIR, SEED, features, metrics, write_json
from credit_risk.data import read_table
from credit_risk.final_model import SCORES_PATH
from credit_risk.validation import folds, training_rows

ALERT_SHARE = 0.20
LABELS = {
    "random": "Sorteio",
    "bill": "Maior fatura",
    "rule": "Maior atraso em setembro",
    "chance": "Chance do modelo",
    "rule_expected": "Taxa do atraso × fatura",
    "expected": "Chance do modelo × fatura",
}


def balance(frame: pd.DataFrame) -> pd.Series:
    """Fatura de setembro em aberto; quem tem crédito a favor não deve nada."""
    return (frame["usage_0"] * frame["credit_limit"]).clip(lower=0).round()


def rate_by_delay(frame: pd.DataFrame) -> pd.Series:
    """O rival simples: a taxa média de quem tinha o mesmo atraso, medida em outros clientes."""
    y, months_late = frame[features.TARGET], frame["status_0"].clip(0, 3)
    rate = pd.Series(np.nan, index=frame.index)
    for _, train, valid in folds(y, repeats=1):
        table = y.iloc[train].groupby(months_late.iloc[train]).mean()
        rate.iloc[valid] = months_late.iloc[valid].map(table).to_numpy()
    return rate


def priorities(frame: pd.DataFrame, chance: pd.Series) -> pd.DataFrame:
    """Uma coluna por critério: quanto maior o valor, antes o cliente entra na fila."""
    bill = balance(frame)
    lottery = np.random.default_rng(SEED).permutation(len(frame))
    return pd.DataFrame(
        {
            "random": lottery,
            "bill": bill,
            # Entre dois atrasos iguais, vem primeiro quem deve mais.
            "rule": frame["status_0"].clip(lower=0) + bill / (bill.max() + 1),
            "chance": chance,
            "rule_expected": rate_by_delay(frame) * bill,
            "expected": chance * bill,
        },
        index=frame.index,
    )


def queue(priority: pd.Series) -> pd.Index:
    return priority.sort_values(ascending=False, kind="stable").index


def reach(first: pd.Index, y: pd.Series, bill: pd.Series) -> dict[str, float]:
    lost = bill * y
    return {
        "clients": len(first),
        "defaulters": int(y[first].sum()),
        "good_payers": int((1 - y[first]).sum()),
        "precision": round(float(y[first].mean()), 4),
        "recall": round(float(y[first].sum() / y.sum()), 4),
        "money": round(float(lost[first].sum() / lost.sum()), 4),
    }


def money_gain(
    better: pd.Series, simpler: pd.Series, lost: pd.Series, n_boot: int = metrics.N_BOOTSTRAP
) -> dict[str, float]:
    """Dinheiro a mais que uma ordem alcança sobre a outra, com intervalo de 95%.

    Os dois critérios recebem os mesmos sorteios de clientes, e a fila é cortada em cada um deles.
    """
    value, clients = lost.to_numpy(), len(lost)
    orders = [lost.index.get_indexer(queue(priority)) for priority in (better, simpler)]
    rng = np.random.default_rng(SEED)

    def gain(times: np.ndarray) -> float:
        """`times`: quantas vezes cada cliente saiu no sorteio."""
        reached = []
        for rows in orders:
            seen = np.minimum(np.cumsum(times[rows]), round(ALERT_SHARE * clients))
            reached.append(np.diff(seen, prepend=0) @ value[rows])
        return (reached[0] - reached[1]) / (times @ value)

    draws = [
        gain(np.bincount(rng.integers(0, clients, clients), minlength=clients))
        for _ in range(n_boot)
    ]
    lower, upper = metrics.interval(np.array(draws))
    everyone = np.ones(clients, dtype=int)
    return {"diff": round(float(gain(everyone)), 4), "lower": lower, "upper": upper}


def first_scores() -> pd.Series:
    """Chance de cada cliente na primeira repetição da validação cruzada."""
    scores = read_table(SCORES_PATH)
    return scores[scores["repeat"] == 0].set_index(features.ID)["final"].sort_index()


def main() -> None:
    frame = training_rows(features.load())
    y, bill = frame[features.TARGET], balance(frame)
    order = priorities(frame, first_scores())
    places = round(ALERT_SHARE * len(frame))
    result = {
        "alert_share": ALERT_SHARE,
        "unpaid": int((bill * y).sum()),
        "orders": {name: reach(queue(order[name])[:places], y, bill) for name in order},
        "model_over_rule": money_gain(order["expected"], order["rule_expected"], bill * y),
    }
    write_json(REPORTS_DIR / "decisao.json", result)
    for name, block in result["orders"].items():
        print(
            f"{LABELS[name]}: {block['recall']:.1%} dos calotes, {block['money']:.1%} do dinheiro"
        )


if __name__ == "__main__":
    main()
