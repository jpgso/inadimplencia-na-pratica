# Fase 2: qual modelo prevê melhor e o que mais ajuda

Números de `reports/benchmark.json` (`uv run just benchmark`). As regras foram gravadas antes, no
[ADR-0003](../docs/adr/0003-regras-das-hipoteses.md), que também conta o que já se sabia.

## Como foi medido

Cinco modelos, três conjuntos de variáveis e 23.972 clientes, sempre com validação cruzada: cada cliente recebe a nota de um
modelo que não o viu. São 5 partes, sorteadas 3 vezes, e a configuração de cada modelo é escolhida só com as linhas de treino
([ADR-0002](../docs/adr/0002-validacao-sem-reabrir-o-teste.md)). O teste de 20% não entra aqui.

## Resultado com todas as variáveis

| Modelo | AUC (intervalo de 95%) | KS | Gini | PR-AUC |
| --- | --- | --- | --- | --- |
| XGBoost | 0,787 (0,780 a 0,794) | 0,432 | 0,574 | 0,558 |
| Random Forest | 0,787 (0,779 a 0,793) | 0,434 | 0,573 | 0,556 |
| Rede neural | 0,777 (0,769 a 0,784) | 0,423 | 0,554 | 0,541 |
| Scorecard | 0,769 (0,761 a 0,776) | 0,417 | 0,538 | 0,531 |
| Regressão Logística | 0,761 (0,753 a 0,768) | 0,413 | 0,521 | 0,503 |

Acurácia do XGBoost: 75,5%, abaixo dos 77,9% de quem chuta "todos pagam". Isso não é defeito: os pesos de classe fazem o
modelo alertar mais gente de propósito. É a melhor razão para não julgar crédito por acurácia. Pelo mesmo motivo, o Brier
destes cinco modelos não mede calibração e fica só no JSON.

## H1: machine learning supera Scorecard e Regressão Logística? Confirmada

O XGBoost fica 0,018 de AUC acima do Scorecard (0,015 a 0,022) e 0,027 acima da Regressão Logística (0,023 a 0,030). As duas
diferenças passam do mínimo de 0,01 combinado antes.

**O Scorecard mudou depois dos resultados.** A primeira versão tinha pontos invertidos em 6 variáveis, e a atual não aceita isso
([ADR-0006](../docs/adr/0006-scorecard-sem-pontos-invertidos.md)). A correção custou 0,002 de AUC. Como um rival mais fraco facilita
a hipótese, ela só vale se passar também contra a versão antiga, que tinha 0,771: a diferença é 0,016 (0,013 a 0,019), e passa.

O que diminui o entusiasmo:

- A Random Forest empata na prática. O ganho é dos modelos de árvores, não de um algoritmo.
- A rede neural supera o Scorecard em só 0,008.
- O ganho sobre o Scorecard é pequeno perto do que o histórico traz, como mostra a H2.

## H2: variáveis comportamentais aumentam a precisão? Confirmada, sem julgar os 15%

![AUC por modelo e conjunto de variáveis](figures/auc_por_conjunto.png)

Só com o cadastro, os cinco modelos ficam entre 0,617 e 0,627. Com seis meses de comportamento, vão de 0,761 a 0,787. O Gini
mais que dobra em todos: ganho de 110% a 132%.

**Isso não quer dizer que o TCC subestimou o efeito.** O "até 15%" supõe um banco que já conhece renda, emprego e histórico
em birôs. Aqui o cadastro só tem limite, gênero, escolaridade, estado civil e idade. Com um ponto de partida tão fraco,
qualquer histórico parece enorme.

A pergunta mais justa é quanto os cinco meses anteriores acrescentam a quem já vê o último. A resposta também é positiva nos
cinco modelos: de 0,017 a 0,044 de AUC, ou 6% a 20% de Gini. No XGBoost, 7%.

## Limites

- A Regressão Logística daqui usa as variáveis quase como vieram. A do painel, com outra transformação, chega a 0,764. A H1 não
  mudaria.
- O intervalo mede a sorte de quais clientes aparecem, não a de treinar em outra base.
- Cada modelo teve só duas configurações. Uma busca maior poderia mudar diferenças pequenas, como a da rede neural.
- Clientes de Taiwan, em 2005, que já tinham cartão. Nada aqui vale para o Brasil nem para quem pede o primeiro crédito.
