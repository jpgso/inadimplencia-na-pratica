# ADR-0008: modelo coerente, Scorecard de cinco variáveis e fila por dinheiro

**Status:** aceito em 2026-12-23, depois de conhecidos os resultados anteriores. **Decisor:** Claude, em uma revisão pedida pelo autor.
Complementa os ADRs 0004 e 0006.

## Contexto

A revisão do projeto achou três problemas:

1. O modelo final dava chance menor a alguns clientes quando o atraso piorava: metade dos que já estavam atrasados em agosto.
2. O Scorecard tinha 17 variáveis. Ele existe para uma pessoa conferir, e ninguém soma 17 linhas à mão.
3. O alerta de 20% só era medido em inadimplentes, sem dinheiro e sem comparação com uma regra simples.

## Decisão

1. No XGBoost final, a chance só pode subir com cada variável de atraso (`monotone_constraints`). A lista está em
   `features.measures_delay`. Uso, pagamentos e limite continuam livres.
2. O Scorecard inclui uma variável por vez, a que mais ajuda, até cinco. Só entra a que mantém todos os sinais certos. A versão livre, com 24
   variáveis, continua medida, e H1 e H3 precisam valer contra as duas.
3. As chances dos cinco modelos são corrigidas pelo peso de classe antes do Brier e da acurácia. A ordem dos clientes não muda.
4. Cada ordem da fila é medida pelos inadimplentes e pelo dinheiro que os 20% primeiros alcançam, ao lado de sorteio, maior fatura, maior
   atraso e taxa média do atraso vezes a fatura.

## Consequências

- A trava custou 0,0006 de AUC (0,0000 a 0,0013).
- O Scorecard perdeu 0,004 de AUC em relação ao de 17 variáveis e cabe em uma folha.
- A comparação com regras simples diminuiu o mérito do modelo: quase todo o ganho em dinheiro vem de multiplicar pela fatura.
