# Uso: uv run just <receita>

set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

# Lista as receitas
default:
    @just --list

# Cria o ambiente e instala as dependências
setup:
    uv sync

# Abre o painel no navegador (http://localhost:8501)
painel:
    uv run streamlit run app/painel.py --browser.gatherUsageStats false

# Gera a versão do painel para o GitHub Pages, em docs/
pagina:
    uv run python -m credit_risk.site

# Abre a página gerada em http://localhost:8000
ver-pagina:
    uv run python -m http.server 8000 --directory docs

# Roda os testes
test:
    uv run pytest

# Verifica estilo e formatação
lint:
    uv run ruff check .
    uv run ruff format --check .

# Baixa a base da UCI e monta as camadas bronze, silver e gold
dados:
    uv run python -m credit_risk.pipeline

# Confere a qualidade da base e mede cada variável sozinha
exploracao:
    uv run python -m credit_risk.explore

# Compara os cinco modelos e responde H1 e H2
benchmark:
    uv run python -m credit_risk.benchmark

# Explica o modelo final e responde H3
explicacoes:
    uv run python -m credit_risk.explain

# Mede as diferenças por gênero e idade
vies:
    uv run python -m credit_risk.fairness

# Refaz as figuras dos relatórios
figuras:
    uv run python -m credit_risk.figures

# Grava o modelo que o simulador usa
simulador:
    uv run python -m credit_risk.simulator

# Refaz dados, resultados das hipóteses e figuras (não reabre o teste do painel)
tudo: dados exploracao benchmark explicacoes vies simulador figuras

# Atualiza as séries do Banco Central e a previsão de 12 meses
bcb:
    uv run python -m credit_risk.bcb
    uv run python -m credit_risk.forecast

# Escolha dos modelos do painel na validação cruzada (grava configs/modelo_cartoes.json)
modelos-painel:
    uv run python -m credit_risk.cards_model --stage cv
