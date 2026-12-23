"""Os textos têm de repetir os números gravados e apontar para arquivos que existem."""

import json
import re

import pandas as pd
import pytest

from credit_risk import PROJECT_ROOT, REPORTS_DIR
from credit_risk.explain import inverted_variables
from credit_risk.fairness import SCENARIO_LABELS
from credit_risk.figures import MODEL_LABELS, decimal
from credit_risk.models import MODEL_NAMES

PAGES = [PROJECT_ROOT / "README.md", *REPORTS_DIR.glob("*.md"), *PROJECT_ROOT.glob("docs/adr/*.md")]


def load(name):
    return json.loads((REPORTS_DIR / f"{name}.json").read_text(encoding="utf-8"))


def three(value):
    # Os JSON têm quatro casas: 0,7605 pode vir de 0,76051, então o 5 final sobe.
    return decimal(3)(value + 1e-9, None)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_local_links_exist(page):
    links = re.findall(r"\]\((?!https?://)([^)#]+)", page.read_text(encoding="utf-8"))
    assert [x for x in links if not (page.parent / x).exists()] == []


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_benchmark_table_repeats_the_results(model):
    entry = load("benchmark")["models"][f"{model}__completo"]
    low, high = entry["auc_interval"]
    row = (
        f"| {MODEL_LABELS[model]} | {three(entry['auc'])} ({three(low)} a {three(high)}) | "
        f"{three(entry['ks'])} | {three(entry['gini'])} | {three(entry['pr_auc'])} |"
    )
    assert row in (REPORTS_DIR / "hipoteses.md").read_text(encoding="utf-8")


def test_bias_tables_repeat_the_results():
    text = (REPORTS_DIR / "explicacoes-e-vies.md").read_text(encoding="utf-8")
    data = load("vies")
    pct = lambda v: f"{100 * v:.1f}%".replace(".", ",")  # noqa: E731
    final = data["scenarios"]["final"]
    for g in (*final["gender"]["groups"], *final["age"]["groups"]):
        clients = f"{g['clients']:,}".replace(",", ".")
        cells = (g["default_rate"], g["alert_among_good"], g["alert_among_bad"])
        assert f"| {clients} | " + " | ".join(map(pct, cells)) + " |" in text
    for block in data["scenarios"].values():
        gaps = [f"{100 * block[a]['equalized_odds']['value']:.1f}" for a in ("gender", "age")]
        row = f"| {three(block['auc'])} | {' | '.join(gaps)} | {100 * block['precision']:.0f}% |"
        assert row.replace(".", ",") in text


def test_same_volume_table_repeats_the_results():
    text = (REPORTS_DIR / "explicacoes-e-vies.md").read_text(encoding="utf-8")
    data = load("vies")["same_volume"]
    for name, label in {"final": "Modelo final", "mitigado": SCENARIO_LABELS["mitigado"]}.items():
        cells = []
        for attribute in ("gender", "age"):
            odds = data[name][attribute]["equalized_odds"]
            low, high = (f"{100 * v + 1e-9:.1f}" for v in odds["interval"])
            cells.append(f"{100 * odds['value'] + 1e-9:.1f} ({low} a {high})")
        row = f"| {label} | {' | '.join(cells)} | {100 * data[name]['precision']:.1f}% |"
        assert row.replace(".", ",") in text


def test_readme_verdicts_match():
    text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    bench, explained = load("benchmark"), load("explicacoes")
    assert bench["h1"]["verdict"] == bench["h2"]["verdict"] == "confirmada"
    assert explained["h3"]["verdict"] == "confirmada"
    rows = [line.split("|")[2].strip() for line in text.splitlines() if line.startswith("| ")]
    assert rows[2].startswith("Confirmada") and rows[4].startswith("Confirmada")
    assert rows[3].startswith("Confirmado o ganho")
    test_auc = load("cartoes_resultados")["tasks"]["default"]["metrics"]["auc"]
    assert f"a AUC foi {three(test_auc)}" in text


def test_published_scorecard_has_no_inverted_points():
    points = pd.read_csv(REPORTS_DIR / "scorecard_pontos.csv")
    table = load("explicacoes")["scorecard_table"]
    assert inverted_variables(points) == table["inverted"] == []
    assert points["variable"].nunique() == table["variables"] == 17


def test_hypotheses_hold_against_both_scorecards():
    text = (REPORTS_DIR / "hipoteses.md").read_text(encoding="utf-8")
    bench = load("benchmark")["h1"]
    for diff in (bench["differences"]["xgboost - scorecard"], bench["against_free_scorecard"]):
        assert diff["diff"] >= 0.01 and diff["lower"] > 0
        assert f"({three(diff['lower'])} a {three(diff['upper'])})" in text
