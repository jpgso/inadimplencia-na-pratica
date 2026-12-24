"""As páginas do GitHub Pages: textos, números, segurança e as contas feitas no navegador."""

import json
import os
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from formats import FORMATS

from credit_risk import (
    ROOT,
    SITE_DIR,
    bcb,
    features,
    final_model,
    models,
    panel,
    read_report,
    validation,
)
from credit_risk.explain import CARD_SIZE, shap_values
from credit_risk.scorecard import Scorecard

PAGES = sorted(SITE_DIR.glob("*.html"))
VOID = {"meta", "link", "input", "br", "img", "col"}


class Page(HTMLParser):
    """Guarda as etiquetas, os textos e os números que apontam para um resultado."""

    def __init__(self, path: Path):
        super().__init__()
        self.path, self.tags, self.numbers, self.text = path, [], [], ""
        self.inline_scripts = ""
        self._open: list[tuple[str, dict | None]] = []
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.tags.append((tag, attrs))
        number = None
        if "data-ref" in attrs:
            number = {"ref": attrs["data-ref"], "as": attrs["data-as"], "text": ""}
            self.numbers.append(number)
        if tag not in VOID:
            self._open.append((tag, number))

    def handle_endtag(self, tag):
        assert self._open.pop()[0] == tag, (
            f"{tag} fechada fora de ordem na linha {self.getpos()[0]}"
        )

    def handle_data(self, data):
        self.text += data
        if self._open and self._open[-1][0] in ("script", "style"):
            self.inline_scripts += data
        for _, number in self._open:
            if number:
                number["text"] += data

    def values(self, attribute: str) -> list[str]:
        return [attrs[attribute] for _, attrs in self.tags if attribute in attrs]


@pytest.fixture(params=PAGES, ids=lambda path: path.name)
def page(request) -> Page:
    return Page(request.param)


def test_every_number_in_the_text_comes_from_a_report(page):
    wrong = {
        n["ref"]: (n["text"], expected)
        for n in page.numbers
        if n["text"] != (expected := FORMATS[n["as"]](panel.look_up(n["ref"])))
    }
    assert page.numbers and not wrong


# Frases que dependem dos resultados e não trazem o número: se ele mudar, o teste aponta a frase.
BENCHMARK, FINAL = read_report("benchmark"), read_report("modelo_final")
ORDERS = read_report("decisao")["orders"]
MONEY = {name: block["money"] for name, block in ORDERS.items()}
FORECAST, BIAS = read_report("brasil_previsao"), read_report("vies")
SERIES = bcb.load_table()
GROUPS = [
    (block, BIAS["mean_chance"][attribute][name])
    for attribute in ("gender", "age")
    for name, block in BIAS["scenarios"]["final"][attribute]["groups"].items()
]
ERRORS = {
    name: block["alert_among_good"]
    for attribute in ("gender", "age")
    for name, block in BIAS["scenarios"]["final"][attribute]["groups"].items()
}
CLAIMS = {
    "Cinco tipos de modelo": len(models.MODELS) == 5,
    "quatro de cada cinco clientes": validation.FOLDS == 5,
    "A fatura pesou mais que o modelo": (
        MONEY["rule_expected"] - MONEY["rule"] > MONEY["expected"] - MONEY["rule_expected"]
    ),
    "Nenhuma ordem vence nas duas contas": (
        max(ORDERS, key=lambda name: ORDERS[name]["recall"]) != max(MONEY, key=MONEY.get)
    ),
    "O XGBoost ganha dos dois, até da versão do Scorecard com 24 variáveis": (
        BENCHMARK["h1"]["verdict"] == "confirmada"
        and all(gain["lower"] > 0 for gain in BENCHMARK["h1"]["gains"].values())
    ),
    "A vantagem é pequena: dois pares em cada 100": all(
        round(100 * gain["diff"]) == 2 for gain in BENCHMARK["h1"]["gains"].values()
    ),
    "Ganho confirmado, 15% sem resposta": (
        BENCHMARK["h2"]["behavior_over_registration"]["verdict"] == "confirmada"
    ),
    "Confirmada, depois de uma correção": read_report("explicacoes")["h3"]["verdict"]
    == "confirmada",
    "Depois da correção, nenhum": not any(
        share
        for months in FINAL["models"]["final"]["contradictions"].values()
        for share in months.values()
    ),
    "As 250 árvores do modelo": final_model.PARAMS["n_estimators"] == 250,
    "É pouco para justificar usá-los": (
        BIAS["scenarios"]["com_todos"]["auc_minus_final"]["upper"] < 0.005
    ),
    "o alerta erra mais com homens, jovens e pessoas de 50 anos ou mais": (
        ERRORS["Homens"] > ERRORS["Mulheres"]
        and min(ERRORS["Até 29"], ERRORS["50 ou mais"]) > max(ERRORS["30 a 39"], ERRORS["40 a 49"])
    ),
    "A chance prevista fica perto do que aconteceu em todos os grupos": all(
        abs(block["default_rate"] - chance) < 0.015 for block, chance in GROUPS
    ),
    "O atraso das famílias é o maior desde 2011": (
        SERIES["delinquency"].dropna().iloc[-1] == SERIES["delinquency"].max()
        and str(SERIES["delinquency"].first_valid_index()) == "2011-03"
    ),
    "Para outubro de 2027": FORECAST["delinquency"]["months"][-1] == "2027-10",
    "em setembro de 2027": FORECAST["debt"]["months"][-1] == "2027-09",
    "A previsão quase empata com repetir o último mês": all(
        item["evaluation"]["advantage"]["interval"][0]
        < 0
        < item["evaluation"]["advantage"]["points"]
        for item in FORECAST.values()
    ),
    "antes da regra de 2025 ela não aparecia": all(
        error["model"] > error["naive"] - 0.005
        for error in (item["evaluation"]["error_before_rule"] for item in FORECAST.values())
    ),
}


@pytest.mark.parametrize("claim", CLAIMS)
def test_claims_without_a_number_still_hold(claim):
    text = " ".join(" ".join(Page(path).text for path in PAGES).split())
    assert claim in text and CLAIMS[claim]


def test_nothing_runs_or_loads_from_outside_the_site(page):
    policy = next(a["content"] for _, a in page.tags if a.get("http-equiv"))
    rules = dict(rule.strip().split(" ", 1) for rule in policy.split(";"))
    assert rules.pop("default-src") == "'none'"
    assert {rules[f"{kind}-src"] for kind in ("script", "style", "font", "img", "connect")} == {
        "'self'"
    }
    assert not page.inline_scripts.strip()
    assert not [a for _, a in page.tags if "style" in a or any(name.startswith("on") for name in a)]
    loaded = [a[name] for _, a in page.tags for name in ("src", "poster") if name in a]
    loaded += [a["href"] for tag, a in page.tags if tag == "link" and a["rel"] != "canonical"]
    assert all((SITE_DIR / path).is_file() for path in loaded)


def test_scripts_never_write_html():
    code = "".join(path.read_text(encoding="utf-8") for path in SITE_DIR.glob("js/*.js"))
    for risky in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert risky not in code


def test_links_inside_the_site_lead_somewhere(page):
    ids = page.values("id")
    assert len(ids) == len(set(ids))
    for tag, attrs in page.tags:
        href = attrs.get("href", "") if tag == "a" else ""
        if href.startswith("#"):
            assert href[1:] in ids
        elif href and not href.startswith("https://"):
            assert (SITE_DIR / href).exists()
    for attribute in ("aria-labelledby", "for", "form"):
        assert set(page.values(attribute)) <= set(ids)


def test_the_published_data_is_up_to_date():
    for name, payload in (("receipts", panel.receipts()), ("brazil", panel.brazil_data())):
        saved = json.loads((panel.SITE_DATA / f"{name}.json").read_text(encoding="utf-8"))
        assert saved == json.loads(json.dumps(payload)), f"rode `uv run just pagina`: {name}.json"


def test_the_queue_on_the_page_repeats_the_report():
    saved = json.loads((panel.SITE_DATA / "queue.json").read_text(encoding="utf-8"))
    first = panel.BARS // 5  # 20% da carteira
    for name, bars in saved["orders"].items():
        block = read_report("decisao")["orders"][name]
        assert sum(bars["defaulters"][:first]) == block["defaulters"]
        assert sum(bars["unpaid"][:first]) / saved["unpaid"] == pytest.approx(
            block["money"], abs=1e-4
        )


def test_receipts_lead_to_files_that_exist():
    for receipt in panel.receipts().values():
        assert (ROOT / receipt["file"]).is_file()
        assert receipt["version"] != "main" or (ROOT / receipt["code"]).is_file()


# No GitHub Actions o Node.js tem de existir: sem ele, o teste falha em vez de ser pulado.
@pytest.mark.skipif(not (shutil.which("node") or os.getenv("CI")), reason="precisa do Node.js")
def test_the_browser_gets_the_same_answers_as_python(warehouse, gold):
    X, y = gold[final_model.COLUMNS], gold[features.TARGET]
    model = final_model.build(final_model.COLUMNS).fit(X, y)
    months = warehouse.sql("SELECT * FROM silver.months ORDER BY client_id, months_ago").df()
    clients = [
        {
            "limit": gold.at[client, "credit_limit"],
            "months": part[["status", "bill", "paid"]].to_dict("records"),
        }
        for client, part in list(months.groupby("client_id"))[:60]
    ]
    case = {
        "trees": panel.trees(model),
        "groups": [
            {"name": g, "columns": [c for c in X if features.group(c) == g]}
            for g in features.GROUPS
        ],
        "card": panel.points_card(X, y),
        "clients": clients,
        "group": {"clients": 10, "bill": 1000.0, "free_limit": 400.0},
        "premises": {"rate": 0.21, "months": 6, "recovery": 0.25, "draw": 0.5},
    }
    done = subprocess.run(
        ["node", str(Path(__file__).with_name("page_math.mjs"))],
        input=json.dumps(case), capture_output=True, text=True, check=True, encoding="utf-8",
    )  # fmt: skip
    result = json.loads(done.stdout)
    answers, X = result["answers"], X.head(60)

    rows = pd.DataFrame([a["row"] for a in answers], index=X.index)[X.columns]
    np.testing.assert_allclose(rows, X, atol=1e-12)
    chance = np.array([a["chance"] for a in answers])
    np.testing.assert_allclose(chance, model.predict_proba(X)[:, 1], atol=1e-5)
    parts = pd.DataFrame([a["parts"] for a in answers], index=X.index)[X.columns]
    np.testing.assert_allclose(parts, shap_values(model, X)[0], atol=1e-4)
    # O extrato termina na chance do modelo.
    closing = [a["statement"]["closing"] for a in answers]
    np.testing.assert_allclose(closing, chance, atol=1e-9)

    points = Scorecard(CARD_SIZE).fit(gold[final_model.COLUMNS], y).points(X)
    assert [a["card"]["total"] for a in answers] == points.tolist()

    # 1.000 de fatura mais metade dos 400 livres; 21% ao ano são 10% em seis meses.
    assert result["losses"] == pytest.approx(
        {
            "clients": 10,
            "exposure": 1200,
            "interest": 120,
            "recovered": 300,
            "lost": 900,
            "credit": 200,
        }
    )
