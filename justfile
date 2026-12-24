# Uso: uv run just <receita>

set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

# Lista as receitas
default:
    @just --list

# Cria o ambiente e instala as dependências
setup:
    uv sync

# Roda os testes
test:
    uv run pytest

# Verifica estilo e formatação
lint:
    uv run ruff check .
    uv run ruff format --check .

# Abre a página em http://localhost:8000
ver-pagina:
    uv run python -m http.server 8000 --bind 127.0.0.1 --directory docs

# Refaz dados, modelos, resultados e página, na ordem (as séries do Brasil ficam em `bcb`)
tudo: dados exploracao benchmark modelo decisao explicacoes vies pagina

# Baixa a base da UCI, confere o hash e monta as três camadas
dados:
    uv run python -m credit_risk.data

# Confere a qualidade da base e mede cada variável sozinha
exploracao:
    uv run python -m credit_risk.explore

# Compara os cinco modelos e responde H1 e H2
benchmark:
    uv run python -m credit_risk.benchmark

# Avalia o modelo final e a previsão de endividamento
modelo:
    uv run python -m credit_risk.final_model

# Mede o que cada ordem da fila alcança
decisao:
    uv run python -m credit_risk.decision

# Explica o modelo final, monta a ficha de pontos e responde H3
explicacoes:
    uv run python -m credit_risk.explain

# Mede as diferenças por gênero e idade
vies:
    uv run python -m credit_risk.fairness

# Atualiza as séries do Banco Central e a previsão de 12 meses
bcb:
    uv run python -m credit_risk.bcb
    uv run python -m credit_risk.forecast

# Grava os dados que a página lê, em docs/data
pagina:
    uv run python -m credit_risk.panel

# Refaz os cartões de compartilhamento, o GIF e o vídeo com os dados da página (precisa do Node.js)
midia:
    uv run video/imagens.py
    npm --prefix video ci
    npm --prefix video run fila
    npm --prefix video run capa
