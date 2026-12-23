"""Grava em `docs/data/` o que as páginas do GitHub Pages leem (ADR-0009).

A página não refaz nenhuma análise: recebe a fila já contada em barras, o modelo treinado para o
simulador e as séries do Banco Central. Clientes aparecem com número novo e sem dados pessoais.
"""

import json
import re

import numpy as np
import pandas as pd

from credit_risk import (
    DATA_DIR,
    SEED,
    SITE_DIR,
    bcb,
    features,
    final_model,
    read_report,
    write_json,
)
from credit_risk.benchmark import SCORES_PATH as BENCHMARK_PATH
from credit_risk.data import read_table
from credit_risk.decision import ALERT_SHARE, balance, first_scores, priorities, queue
from credit_risk.explain import CARD_SIZE, SHAP_PATH
from credit_risk.scorecard import DOUBLE_ODDS, Scorecard
from credit_risk.validation import training_rows

BARS = 120  # cerca de 200 clientes por barra; 20% da carteira são 24 barras inteiras
PAIRS = 30
LISTED = 40
SITE_DATA = SITE_DIR / "data"
FORECAST_FILE = "brasil_previsao"
REFERENCE = re.compile(r'data-ref="([^"]+)"')
SOURCES = {  # a versão e o módulo que gravaram cada relatório citado pela página
    "benchmark": ("main", "benchmark"),
    "brasil_previsao": ("main", "forecast"),
    "brasil_series": ("main", "bcb"),
    "decisao": ("main", "decision"),
    "exploracao": ("main", "explore"),
    "modelo_final": ("main", "final_model"),
    "teste_unico": ("d862af5", "cards_model"),  # o teste foi aberto uma vez, por código já trocado
    "vies": ("main", "fairness"),
}


def bars(order: pd.Index, values: pd.Series) -> list[int]:
    """Soma de `values` em cada barra da fila; as divisas são as mesmas que a página calcula."""
    edges = np.rint(np.linspace(0, len(order), BARS + 1)).astype(int)
    total = np.concatenate([[0], np.cumsum(values[order].to_numpy())])
    return [round(float(v)) for v in np.diff(total[edges])]


def queue_data(frame: pd.DataFrame, priority: pd.DataFrame) -> dict:
    y, bill = frame[features.TARGET], balance(frame)
    benchmark = read_table(BENCHMARK_PATH)
    benchmark = benchmark[benchmark["repeat"] == 0].set_index(features.ID)
    return {
        "clients": len(frame),
        "defaulters": int(y.sum()),
        "unpaid": int((bill * y).sum()),
        "orders": {
            name: {
                "defaulters": bars(queue(priority[name]), y),
                "unpaid": bars(queue(priority[name]), bill * y),
            }
            for name in ("random", "rule", "chance", "expected")
        },
        # As mesmas pessoas em fila, com e sem os seis meses de comportamento (H2).
        "by_information": {
            name: bars(queue(benchmark[f"xgboost__{name}"]), y)
            for name in ("cadastral", "completo")
        },
    }


def losses(frame: pd.DataFrame, chance: pd.Series) -> dict:
    """Totais que a página multiplica pelas premissas: o previsto e o que aconteceu."""
    bill = balance(frame)
    free = (frame["credit_limit"] - bill).clip(lower=0)

    def total(weight: pd.Series) -> dict[str, int]:
        return {
            "clients": round(float(weight.sum())),
            "bill": round(float((weight * bill).sum())),
            "free_limit": round(float((weight * free).sum())),
        }

    return {
        "portfolio": total(pd.Series(1, index=frame.index)),
        "expected": total(chance),
        "observed": total(frame[features.TARGET]),
    }


def statements(clients: pd.Index, frame: pd.DataFrame) -> dict[int, dict]:
    """Os seis meses de cada cliente como estavam no banco, com setembro primeiro."""
    months = read_table(DATA_DIR / "silver" / "months.parquet")
    months = months[months["client_id"].isin(clients)].sort_values(["client_id", "months_ago"])
    return {
        int(client): {
            "limit": int(frame.at[client, "credit_limit"]),
            "months": [
                {"status": int(s), "bill": int(b), "paid": int(p)}
                for s, b, p in part[["status", "bill", "paid"]].itertuples(index=False)
            ],
        }
        for client, part in months.groupby("client_id")
    }


def pairs(frame: pd.DataFrame, chance: pd.Series) -> list[dict]:
    """Pares do jogo: um cliente que pagou e um que não pagou, sorteados sem olhar o modelo."""
    rng = np.random.default_rng(SEED)
    y = frame[features.TARGET]
    good, bad = (rng.choice(y.index[y == target], PAIRS, replace=False) for target in (0, 1))
    seen = statements(pd.Index([*good, *bad]), frame)
    result = []
    for pair, first in zip(zip(good, bad, strict=True), rng.integers(0, 2, PAIRS), strict=True):
        cards = [seen[int(c)] | {"chance": round(float(chance[c]), 4)} for c in pair]
        # Quem não pagou aparece ora à esquerda, ora à direita.
        result.append({"clients": cards if first else cards[::-1], "defaulter": int(first)})
    return result


def worklist(frame: pd.DataFrame, priority: pd.DataFrame, chance: pd.Series) -> dict:
    """Os primeiros da fila em cada critério, com o que mais pesou na chance de cada um."""
    parts = read_table(SHAP_PATH).set_index(features.ID)
    reasons = parts.T.groupby(features.group).sum().T
    debt = read_table(final_model.DEBT_PATH).set_index(features.ID)["december"]
    bill = balance(frame)
    first = {name: queue(priority[name])[:LISTED] for name in ("chance", "expected")}
    clients = first["chance"].union(first["expected"])
    number = {client: i + 1 for i, client in enumerate(clients)}
    return {
        "orders": {name: [number[c] for c in order] for name, order in first.items()},
        "clients": {
            number[c]: {
                "limit": int(frame.at[c, "credit_limit"]),
                "bill": int(bill[c]),
                "late_months": int(frame.at[c, "late_months"]),
                "chance": round(float(chance[c]), 3),
                "debt": round(float(debt[c]), 3),
                "reasons": list(reasons.loc[c].nlargest(2).index),
                "defaulted": int(frame.at[c, features.TARGET]),
            }
            for c in clients
        },
    }


def trees(model) -> dict:
    """O XGBoost em três listas: variável de cada nó (-1 é folha), corte ou valor, e peso."""
    dump = json.loads(model.get_booster().save_raw("json"))["learner"]
    feature, value, cover = [], [], []
    for tree in dump["gradient_booster"]["model"]["trees"]:
        left, right = tree["left_children"], tree["right_children"]
        stack = [0]
        while stack:
            node = stack.pop()
            leaf = left[node] == -1
            feature.append(-1 if leaf else tree["split_indices"][node])
            # O menor texto que volta ao mesmo float32: o corte não pode mudar de lado.
            value.append(float(str(np.float32(tree["split_conditions"][node]))))
            cover.append(float(f"{tree['sum_hessian'][node]:.6g}"))
            if not leaf:
                stack += [right[node], left[node]]
    base = json.loads(dump["learner_model_param"]["base_score"])
    base = base[0] if isinstance(base, list) else base
    return {
        "columns": dump["feature_names"],
        "base": float(np.log(base / (1 - base))),
        "feature": feature,
        "value": value,
        "cover": cover,
    }


def similar_clients(chance: pd.Series, y: pd.Series, points: int = 120, size: int = 1000) -> list:
    """Para cada nível de chance, quantos não pagaram entre os clientes de chance mais parecida."""
    levels = np.quantile(chance, (np.arange(points) + 0.5) / points)
    return [
        {
            "chance": round(float(level), 4),
            "defaulted": round(float(y[(chance - level).abs().nsmallest(size).index].mean()), 3),
        }
        for level in levels
    ]


def points_card(X: pd.DataFrame, y: pd.Series) -> dict:
    card = Scorecard(CARD_SIZE).fit(X, y)
    table = card.points_table()
    return {
        "odds_at_zero": round(card.odds_at_zero(), 6),
        "double": DOUBLE_ODDS,
        "variables": [
            {
                "name": name,
                "bands": [
                    {"up_to": None if pd.isna(up_to) else float(up_to), "points": int(points)}
                    for up_to, points in part[["up_to", "points"]].itertuples(index=False)
                ],
            }
            for name, part in table.groupby("variable", sort=False)
        ],
    }


def model_data(frame: pd.DataFrame, chance: pd.Series) -> dict:
    X, y = frame[final_model.COLUMNS], frame[features.TARGET]
    model = final_model.build(final_model.COLUMNS).fit(X, y)
    return {
        "trees": trees(model),
        "groups": [
            {"name": key, "columns": [c for c in X if features.group(c) == key]}
            for key in features.GROUPS
        ],
        "alert_from": round(float(chance.nlargest(round(ALERT_SHARE * len(X))).min()), 4),
        "similar": similar_clients(chance, y),
        "card": points_card(X, y),
    }


def brazil_data() -> dict:
    table, forecast = bcb.load_table(), read_report(FORECAST_FILE)
    return {
        "first_month": str(table.index[0]),
        "series": {n: [None if pd.isna(v) else float(v) for v in table[n]] for n in table},
        "forecast": {
            name: {key: item[key] for key in ("months", "value", "low", "high")}
            for name, item in forecast.items()
        },
    }


def look_up(reference: str):
    """O valor de `relatorio.campo.subcampo`; em listas, o campo é a posição.

    Das séries do Banco Central, vale o último mês publicado.
    """
    report, *path = reference.split(".")
    if report == "brasil_series":
        return float(bcb.load_table()[path[0]].dropna().iloc[-1])
    value = read_report(report)
    for key in path:
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def receipt(reference: str) -> dict:
    """O que a página mostra quando alguém clica em um número: valor, intervalo e origem."""
    report, *path = reference.split(".")
    parent = look_up(".".join([report, *path[:-1]])) if path[:-1] else None
    interval = None
    if isinstance(parent, dict):
        interval = parent.get(f"{path[-1]}_interval")
        if path[-1] == "diff":
            interval = [parent["lower"], parent["upper"]]
    version, module = SOURCES[report]
    return {
        "value": look_up(reference),
        "interval": interval,
        "file": f"reports/{report}.{'csv' if report == 'brasil_series' else 'json'}",
        "code": f"src/credit_risk/{module}.py",
        "version": version,
    }


def receipts() -> dict:
    text = "".join(page.read_text(encoding="utf-8") for page in sorted(SITE_DIR.glob("*.html")))
    return {reference: receipt(reference) for reference in sorted(set(REFERENCE.findall(text)))}


def main() -> None:
    frame = training_rows(features.load())
    chance = first_scores()
    priority = priorities(frame, chance)
    files = {
        "queue": queue_data(frame, priority) | {"losses": losses(frame, chance)},
        "pairs": pairs(frame, chance),
        "worklist": worklist(frame, priority, chance),
        "model": model_data(frame, chance),
        "brazil": brazil_data(),
        "receipts": receipts(),
    }
    for name, payload in files.items():
        write_json(SITE_DATA / f"{name}.json", payload, indent=None)
        print(f"{name}.json: {(SITE_DATA / f'{name}.json').stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
