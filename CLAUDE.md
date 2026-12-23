# Inadimplência na prática

Projeto de portfólio que testa com dados abertos as hipóteses do TCC do autor. Decisões em `docs/adr/`.

## Regras

- Texto, telas e comentários em português; nomes de código em inglês.
- Só dados abertos: base da UCI (CC BY 4.0) e séries do Banco Central. Citar as fontes.
- O teste de 20% já foi aberto para os modelos do painel. Não reabrir nem usar para escolher (ADR-0002).
- Conjuntos de variáveis só em `features.py`; regras das hipóteses só em `hypotheses.py`.
- Pré-processamento dentro do `Pipeline`, ajustado só no treino. Pesos de classe, sem reamostragem.
- Acurácia só com o aviso de que a base é desbalanceada.
- Nada sobre o Brasil a partir da base de Taiwan.
- O modelo final não usa gênero, idade, escolaridade nem estado civil (ADR-0004).
- `docs/*.html` e `docs/dados/` são gerados: rode `uv run just pagina` depois de mudar resultados ou textos do painel. A conta
  das perdas existe em `losses.py` e em `docs/assets/conta.js`: mude as duas (ADR-0007).

## Comandos

`uv run just setup`, `test`, `lint`, `painel`; `uv run just tudo` refaz os resultados. `uv run just` lista todos.
