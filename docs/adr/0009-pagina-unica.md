# ADR-0009: painel só no GitHub Pages, com o modelo no navegador

**Status:** aceito em 2026-12-23. **Decisor:** autor (painel no GitHub Pages, com desenho novo), Claude (como). Substitui os ADRs 0005 e
0007. O ADR-0010 troca os itens 4 e 5.

## Contexto

O painel existia em Streamlit e em página estática, com a conta das perdas escrita nas duas. O simulador só abria com Python instalado, e a
página servia 837 KB de bibliotecas de gráfico.

## Decisão

1. O painel é a pasta `docs/`: HTML, CSS e JavaScript sem biblioteca nem etapa de montagem. A política de segurança (CSP) só aceita
   arquivos do próprio site.
2. `panel.py` exporta o XGBoost em listas, e `docs/js/model.js` calcula a chance e os valores de Shapley de cada cliente. Um teste compara as
   contas do navegador com as do Python.
3. Todo número do texto aponta para um campo de `reports/` (`data-ref`). Um clique mostra a origem, e um teste falha se o texto e o
   resultado divergirem.
4. O desenho usa a linguagem do boleto: duas tintas, código de barras e marca-texto. Preto é dívida ou quem não pagou, hachurado é pagamento e
   rosa é quem recebeu o alerta.
5. A página abre com a ficha do projeto: o que é, para que serve, como os modelos são analisados e o que o painel mostra. O autor pediu
   essa explicação depois de publicar. O menu das partes foi para dentro da ficha, para não repetir os mesmos links.
6. A página do Brasil usa só séries do Banco Central. O método de previsão é escolhido com erros anteriores a 2023, avaliado depois disso
   contra repetir o último mês e só vira a previsão principal se errar pelo menos 5% menos.

## Consequências

- O modelo inteiro fica público em `docs/data/model.json`. Em um banco, isso o entregaria a quem quisesse burlá-lo, e a conta teria de
  ficar no servidor.
- Os clientes da lista e do jogo são da base pública, com número novo e sem gênero, idade, escolaridade ou estado civil.
- O simulador mostra associação. Ele não diz o que aconteceria com alguém que mudasse de comportamento.
