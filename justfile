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

# Compara os cinco modelos e responde H1 e H2
benchmark:
    uv run python -m credit_risk.benchmark

# Atualiza as séries do Banco Central e a previsão de 12 meses
bcb:
    uv run python -m credit_risk.bcb
    uv run python -m credit_risk.forecast

# Escolha dos modelos do painel na validação cruzada (grava configs/modelo_cartoes.json)
modelos-painel:
    uv run python -m credit_risk.cards_model --stage cv
