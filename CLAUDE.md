# Inadimplência na prática

Projeto de portfólio que testa com dados abertos as hipóteses do TCC do autor. Decisões em `docs/adr/`.

## Regras

- Texto, telas e comentários em português; nomes de código em inglês.
- Só dados abertos: base da UCI (CC BY 4.0) e séries do Banco Central. Citar as fontes.
- O teste de 20% já foi aberto para a versão anterior dos modelos. Não reabrir nem usar para escolher (ADR-0002).
- Conjuntos de variáveis só em `features.py`; regras das hipóteses só em `hypotheses.py`.
- Pré-processamento dentro do `Pipeline`, ajustado só no treino. Pesos de classe, sem reamostragem.
- Acurácia só com o aviso de que a base é desbalanceada.
- Nada sobre o Brasil a partir da base de Taiwan.
- O modelo final não usa gênero, idade, escolaridade nem estado civil. A chance nunca cai quando um atraso piora nem sobe
  quando um pagamento aumenta (ADR-0004 e ADR-0008).
- `docs/data/` é gerado por `uv run just pagina`. O HTML não é gerado: cada número traz `data-ref` com o campo de `reports/`, e
  os testes apontam o que ficou velho. As contas do navegador têm de bater com as do Python (ADR-0009).
- No desenho, vermelho é quem não pagou, azul é quem pagou e tinta escura é o resto (ADR-0010). Se `reports/` mudar, rode também
  `uv run just midia`: o vídeo, o GIF e os cartões trazem números desenhados, que os testes não leem.

## Comandos

`uv run just setup`, `test`, `lint`, `ver-pagina`; `uv run just tudo` refaz os resultados. `uv run just` lista todos.
