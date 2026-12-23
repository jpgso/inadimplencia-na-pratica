"""A página do GitHub mostra os mesmos números do painel, até na conta em JavaScript."""

import json
import re
import shutil
import subprocess
import sys

import pytest

from credit_risk import brasil_view, clients_view, losses, site

CASES = [(20, 6, 25, 0), (0, 1, 0, 100), (100, 24, 100, 50), (37, 13, 61, 7), (15, 12, 50, 33)]
SCRIPT = """
import {{ readFileSync }} from 'node:fs';
const c = await import('{module}');
const todos = c.abrir(JSON.parse(readFileSync('{data}', 'utf8')));
const casos = {cases}.map(([j, m, r, l]) => ({{
  juros: j / 100, meses: m, recuperado: r / 100, limite: l / 100,
}}));
const poucos = todos.filter((_, i) => i % 200 === 0);
console.log(JSON.stringify(casos.map((p) => ({{
  carteira: c.textosCarteira(todos, p),
  clientes: poucos.map((x) => c.textosCliente(x, p)),
  faixas: c.linhasPorFaixa(todos, p).map((l) => l.text),
}}))));
"""


@pytest.fixture(scope="module")
def clients():
    return clients_view.load().clients


@pytest.fixture(scope="module")
def browser():
    if shutil.which("node") is None:
        pytest.skip("o Node.js não está instalado")
    script = SCRIPT.format(
        module=(site.SITE_DIR / "assets" / "conta.js").as_uri(),
        data=(site.SITE_DIR / "dados" / "clientes.json").as_posix(),
        cases=json.dumps(CASES),
    )
    run = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        check=True,
        encoding="utf-8",
    )
    return json.loads(run.stdout)


def as_lists(items):
    return [list(item) for item in items]


@pytest.mark.parametrize("index", range(len(CASES)))
def test_browser_repeats_the_python_numbers(index, browser, clients):
    rate, months, recovery, draw = CASES[index]
    premises = losses.Premises(rate / 100, months, recovery / 100, draw / 100)
    shown = browser[index]
    whole = shown["carteira"]
    assert whole["titulo"] == clients_view.loss_headline(clients, premises)
    assert whole["confere"] == clients_view.reality_check(clients, premises)
    assert whole["familias"] == as_lists(clients_view.portfolio_family_losses(clients, premises))
    split = clients_view.loss_split(clients, premises)
    assert whole["divisao"]["titulo"] in split
    for label, _, value in whole["divisao"]["partes"]:
        assert f"<strong>{value}</strong> {label}" in split
    chart = clients_view.loss_by_band_chart(clients, premises).to_dict()
    assert shown["faixas"] == [row["text"] for row in next(iter(chart["datasets"].values()))]
    for i, one in enumerate(shown["clientes"]):
        client = clients.iloc[[200 * i]]
        expected = clients_view.client_losses(client, premises)
        assert one["titulo"] == clients_view.client_headline(client, premises)
        assert one["familia"] == as_lists(expected["family"])
        assert one["banco"] == as_lists(expected["bank"])


def test_published_pages_match_the_results():
    command = [sys.executable, "-m", "credit_risk.site", "--check"]
    run = subprocess.run(command, capture_output=True, encoding="utf-8")
    assert run.returncode == 0, run.stdout + run.stderr


def test_outdated_page_is_noticed(tmp_path):
    (tmp_path / "a.html").write_text("velho", encoding="utf-8")
    assert site.outdated({"a.html": "novo", "b.html": "x"}, tmp_path) == ["a.html", "b.html"]


def test_pages_only_load_files_from_the_repository():
    for name in site.PAGES:
        html = (site.SITE_DIR / name).read_text(encoding="utf-8")
        loaded = re.findall(r'<(?:script|link|img)[^>]+(?:src|href)="([^"]+)"', html)
        local = [x for x in loaded if not x.startswith("data:")]
        assert local and all((site.SITE_DIR / x).is_file() for x in local)


def test_client_file_has_no_personal_data():
    payload = json.loads((site.SITE_DIR / "dados" / "clientes.json").read_text(encoding="utf-8"))
    assert set(payload["colunas"]) == set(site.CLIENT_FIELDS)
    assert not {"sex", "age", "education", "marriage"} & set(site.CLIENT_FIELDS.values())


def test_text_is_escaped_before_links_and_bold():
    html = site.inline("**a<b** e [x](https://e.org/?a=1&b=2)")
    assert html == '<strong>a&lt;b</strong> e <a href="https://e.org/?a=1&amp;b=2">x</a>'


def test_panel_and_page_share_the_source_note():
    html = (site.SITE_DIR / "index.html").read_text(encoding="utf-8")
    assert brasil_view.SOURCE_NOTE in html
