# ADR-0008: modelo coerente, Scorecard de cinco variáveis e fila por dinheiro

**Status:** aceito em 2026-12-23, depois de conhecidos os resultados anteriores. **Decisor:** Claude, em uma revisão pedida pelo autor.
Complementa os ADRs 0004 e 0006.

## Contexto

A revisão do projeto achou três problemas:

1. O modelo final se contradizia. A chance caía para metade dos atrasados em agosto se o atraso piorasse, e subia para 45% dos que
   deviam em junho se eles pagassem mais.
2. O Scorecard tinha 17 variáveis. Ele existe para uma pessoa conferir, e ninguém soma 17 linhas à mão.
3. O alerta de 20% só era medido em inadimplentes, sem dinheiro e sem comparação com uma regra simples.

## Decisão

1. No XGBoost final, a chance só pode subir com cada variável de atraso e só pode cair com cada variável de pagamento
   (`monotone_constraints`, com a lista em `features.DIRECTION`). A previsão de endividamento fica sem trava, que só a piorava.
2. O Scorecard inclui uma variável por vez, a que mais ajuda, até cinco. Só entra a que mantém todos os sinais certos. A versão livre, com 24
   variáveis, continua medida, e H1 e H3 precisam valer contra as duas.
3. As chances dos cinco modelos são corrigidas pelo peso de classe antes do Brier e da acurácia. A ordem dos clientes não muda.
4. Cada ordem da fila é medida pelos inadimplentes e pelo dinheiro que os 20% primeiros alcançam, ao lado de sorteio, maior fatura, maior
   atraso e taxa média do atraso vezes a fatura.

## Por que a fatura e o limite ficaram livres

Mais dívida deveria significar mais risco, mas a base não confirma. Entre os clientes com dois meses de atraso, não pagaram 75% dos que
usavam de 30% a 80% do limite e 66% dos que usavam mais. Entre os que estavam em dia, quem quase não usava o cartão atrasou mais do que
quem usava um pouco.

Travar também a fatura custaria 0,005 de AUC, medidos na mesma validação, e faria o modelo errar em 3 pontos a chance de 4.170 clientes em
dia que quase não usavam o cartão. O preço de deixar livre: subir a fatura de setembro em 10% do limite ainda baixa a chance de 67% dos
clientes.

Dobrar o limite baixa a chance de 64% dos clientes e sobe a de 36%, em parte porque o mesmo pagamento vira uma fatia menor do limite.
A página avisa sobre os dois. Em um banco, a escolha seria da política de crédito.

## Consequências

- As duas travas custaram 0,0007 de AUC, uma diferença que pode ser zero (−0,0003 a 0,0018).
- O Scorecard perdeu 0,004 de AUC em relação ao de 17 variáveis e cabe em uma folha.
- A comparação com regras simples diminuiu o mérito do modelo: quase todo o ganho em dinheiro vem de multiplicar pela fatura.
