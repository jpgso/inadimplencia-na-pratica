# ADR-0003: regras que respondem H1, H2 e H3

**Status:** aceito em 2026-12-23, antes do benchmark. **Decisores:** autor (limiares, em versão anterior), Claude.

As regras estão em `src/credit_risk/hypotheses.py`, gravadas em um commit anterior aos resultados.

## O que já se sabia

Esta não é uma pré-inscrição cega. Os modelos do painel já tinham mostrado, nesta base, o XGBoost à frente da Regressão
Logística. Um ensaio de viabilidade no treino, feito para decidir a troca de base, indicou a mesma direção em H1 e H3 e um
ganho muito grande em H2. Os limiares abaixo são anteriores a esses números e não mudaram por causa deles.

## H1: "modelos de machine learning superam Scorecard e Regressão Logística"

O XGBoost representa o machine learning, porque já era o escolhido no painel. Ele é comparado aos dois modelos tradicionais,
com todas as variáveis, e vale a pior das duas respostas:

| Diferença de AUC | Resposta |
| --- | --- |
| Intervalo acima de zero e ganho de 0,01 ou mais | confirmada |
| Intervalo acima de zero e ganho menor que 0,01 | confirmada com ganho pequeno |
| Intervalo contém zero | não confirmada |
| Intervalo abaixo de zero | contrariada |

Random Forest e rede neural aparecem como comparação exploratória.

## H2: "variáveis comportamentais aumentam a precisão em até 15%"

- **Existe ganho?** Confirmada se o intervalo ficar acima de zero nos cinco modelos; parcialmente, em alguns.
- **De que tamanho?** O ganho relativo de Gini é publicado, mas não serve para julgar os 15% do TCC. Sem comportamento,
  sobram limite, gênero, escolaridade, estado civil e idade. Um banco real teria renda, emprego e birôs.
- **Pergunta de apoio:** seis meses de histórico acrescentam algo a quem já vê o último mês? Ela não depende do cadastro
  pobre e usa a mesma regra de existência.

## H3: "modelos híbridos com XAI equilibram precisão e transparência"

Compara o modelo final do painel (ADR-0004), explicado com SHAP, a um Scorecard com as mesmas variáveis. É confirmada se o
ganho seguir a regra de H1 e a explicação for:

- **exata:** a soma das contribuições reproduz a saída do modelo, com erro de até 0,0001;
- **estável:** as dez variáveis mais importantes se repetem em média em 70% ou mais entre os cinco treinos da primeira
  repetição. Com 24 variáveis, duas listas sorteadas ao acaso já teriam 42% em comum.

Se só faltar estabilidade ou o ganho for menor que 0,01, a resposta é "parcialmente confirmada". A regra não mede se uma
pessoa entende a explicação.
