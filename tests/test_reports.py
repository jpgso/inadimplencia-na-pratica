"""As tabelas e os números do README e do relatório repetem o que está nos resultados."""

import re

import pytest
from formats import FORMATS

from credit_risk import ROOT, read_report
from credit_risk.decision import LABELS
from credit_risk.models import MODELS
from credit_risk.panel import look_up

dec3, pct1 = FORMATS["dec3"], FORMATS["pct1"]
TEXTS = {
    name: " ".join((ROOT / name).read_text(encoding="utf-8").split())
    for name in ("README.md", "reports/README.md")
}


def models():
    results = read_report("benchmark")["models"]
    for name, model in MODELS.items():
        full = results[f"{name}__completo"]
        low, high = full["auc_interval"]
        yield (
            model.label,
            f"{dec3(full['auc'])} ({dec3(low)} a {dec3(high)})",
            *(dec3(full[key]) for key in ("ks", "brier")),
            pct1(full["accuracy"]),
            *(dec3(results[f"{name}__{s}"]["auc"]) for s in ("cadastral", "cadastral_ultimo_mes")),
        )


def coherence():
    for name, label in (("free", "Sem a trava"), ("final", "Modelo final")):
        block = read_report("modelo_final")["models"][name]
        wrong = block["contradictions"]
        shares = map(FORMATS["pct"], (wrong["delay"]["agosto"], wrong["payment"]["junho"]))
        yield label, dec3(block["auc"]), dec3(block["brier"]), *shares


def queues():
    for name, block in read_report("decisao")["orders"].items():
        yield LABELS[name], *(pct1(block[key]) for key in ("precision", "recall", "money"))


def groups():
    report = read_report("vies")
    for attribute in ("gender", "age"):
        for name, block in report["scenarios"]["final"][attribute]["groups"].items():
            yield (
                "Até 29 anos" if name == "Até 29" else name,
                FORMATS["int"](block["clients"]),
                pct1(block["default_rate"]),
                pct1(report["mean_chance"][attribute][name]),
                pct1(block["alert_among_good"]),
                pct1(block["alert_among_bad"]),
            )


@pytest.mark.parametrize("table", [models, coherence, queues, groups])
def test_tables_repeat_the_results(table):
    missing = [row for cells in table() if (row := f"| {' | '.join(cells)} |") not in REPORT]
    assert not missing


REPORT = TEXTS["reports/README.md"]
FINAL_GAP = "vies.scenarios.final.{}.equalized_odds"
SAME = "vies.same_volume.{}.{}.equalized_odds.value|points"
BACKTEST = "brasil_previsao.{}.evaluation.{}|dec2"
TWO_MONTHS_LATE = "exploracao.two_months_late_by_usage.{}.default_rate|pct"
QUOTES = {
    "README.md": [
        "AUC de {benchmark.models.xgboost__completo.auc|dec3} contra "
        "{benchmark.models.scorecard__completo.auc|dec3} dos dois",
        "alcança {decisao.orders.rule.money|pct} do dinheiro",
        "alcança {decisao.orders.rule_expected.money|pct}. Com o XGBoost, são "
        "{decisao.orders.expected.money|pct}",
        "todos pagam já acerta {benchmark.simple_rule.accuracy_nobody_defaults|pct1}",
        "acerta {benchmark.simple_rule.accuracy_two_months_late|pct1}, e o XGBoost, "
        "{benchmark.models.xgboost__completo.accuracy|pct1}",
    ],
    "reports/README.md": [
        "aconteceu com {exploracao.default_rate|pct1} deles",
        "Escolaridade ({exploracao.quality.undocumented_education|int} clientes) e estado civil "
        "({exploracao.quality.undocumented_marriage|int})",
        "em {exploracao.quality.undocumented_status_share|pct} dos registros",
        "em {exploracao.quality.one_month_late_september|int} clientes em setembro e em "
        "{exploracao.quality.one_month_late_before|int} registros antes",
        "tem AUC de {exploracao.single_auc.late_months|dec3}",
        "fica {benchmark.h1.gains.logistic.diff|dec3} de AUC acima dos dois",
        "são {benchmark.h1.gains.scorecard_livre.diff|dec3} "
        "({benchmark.h1.gains.scorecard_livre.lower|dec3} a "
        "{benchmark.h1.gains.scorecard_livre.upper|dec3})",
        "todos pagam acerta {benchmark.simple_rule.accuracy_nobody_defaults|pct1}",
        "acerta {benchmark.simple_rule.accuracy_two_months_late|pct1}",
        "supera o Scorecard em {explicacoes.h3.gains.scorecard.diff|dec3} e o de 24 variáveis em "
        "{explicacoes.h3.gains.scorecard_livre.diff|dec3} "
        "({explicacoes.h3.gains.scorecard_livre.lower|dec3} a "
        "{explicacoes.h3.gains.scorecard_livre.upper|dec3})",
        f"não pagaram {{{TWO_MONTHS_LATE.format('30% a 80%')}}} dos que usavam de 30% a 80% do "
        f"limite e {{{TWO_MONTHS_LATE.format('Mais de 80%')}}} dos que usavam mais",
        "se repetem em {explicacoes.h3.stability.mean_overlap|pct}",
        "A AUC é de {modelo_final.debt.everyone.auc|dec3}, mas repetir o uso de junho já dá "
        "{modelo_final.debt.everyone.auc_repeating_june|dec3}. Entre os "
        "{modelo_final.debt.not_yet_in_debt.clients|int} clientes ainda abaixo desse nível, são "
        "{modelo_final.debt.not_yet_in_debt.auc|dec3} contra "
        "{modelo_final.debt.not_yet_in_debt.auc_repeating_june|dec3}",
        "acrescenta {decisao.model_over_rule.diff|points} pontos a ela "
        "({decisao.model_over_rule.lower|points} a {decisao.model_over_rule.upper|points})",
        *(
            f"é de {{{gap}.value|points}} {unit}({{{gap}.interval.0|points}} a "
            f"{{{gap}.interval.1|points}})"
            for gap, unit in (
                (FINAL_GAP.format("gender"), "pontos "),
                (FINAL_GAP.format("age"), ""),
            )
        ),
        "a AUC mudaria em {vies.scenarios.com_todos.auc_minus_final.diff|dec4} "
        "({vies.scenarios.com_todos.auc_minus_final.lower|dec4} a "
        "{vies.scenarios.com_todos.auc_minus_final.upper|dec4}), e a diferença entre os gêneros "
        "subiria para {vies.scenarios.com_todos.gender.equalized_odds.value|points}",
        "adivinham o gênero com AUC de {vies.recoverable.gender_auc|dec3}",
        f"de {{{SAME.format('final', 'gender')}}} para "
        f"{{{SAME.format('mitigado', 'gender')}}} e a das idades de "
        f"{{{SAME.format('final', 'age')}}} para {{{SAME.format('mitigado', 'age')}}}",
        "vai de {vies.same_volume.final.precision|pct1} para "
        "{vies.same_volume.mitigado.precision|pct1}",
        f"em média {{{BACKTEST.format('delinquency', 'error.model')}}} ponto na inadimplência e "
        f"{{{BACKTEST.format('debt', 'error.model')}}} no endividamento",
        f"errou {{{BACKTEST.format('delinquency', 'error.naive')}}} e "
        f"{{{BACKTEST.format('debt', 'error.naive')}}}",
        *(
            f"{{{BACKTEST.format(name, 'error_before_rule.model')}}} contra "
            f"{{{BACKTEST.format(name, 'error_before_rule.naive')}}}"
            for name in ("delinquency", "debt")
        ),
        "Os {teste_unico.test_clients|int} clientes de teste",
        "A AUC foi de {teste_unico.tasks.default.metrics.auc|dec3} "
        "({teste_unico.tasks.default.intervals.auc.0|dec3} a "
        "{teste_unico.tasks.default.intervals.auc.1|dec3}), o Brier de "
        "{teste_unico.tasks.default.metrics.brier|dec3}, e "
        "{teste_unico.tasks.default.precision|pct} dos alertados",
    ],
}


@pytest.mark.parametrize(
    ("name", "quote"), [(name, quote) for name, quotes in QUOTES.items() for quote in quotes]
)
def test_numbers_in_the_text_repeat_the_results(name, quote):
    def value(field: re.Match) -> str:
        reference, as_ = field[1].split("|")
        return FORMATS[as_](look_up(reference))

    assert re.sub(r"\{(.+?)\}", value, quote) in TEXTS[name]
