# Resultados

Tabelas completas e ressalvas do que a [página](https://jpgso.github.io/inadimplencia-na-pratica/) mostra. Fora a seção do teste, tudo vem
de validação cruzada com 23.972 clientes: cada um recebe a chance de um modelo que não o viu. Os intervalos são de 95%.

## A base

São 30 mil clientes de cartão de um banco de Taiwan, com situação, fatura e pagamento de abril a setembro de 2005. O alvo é não ter
pago a fatura de outubro, o que aconteceu com 22,1% deles ([`exploracao.json`](exploracao.json)).

- Saíram 35 linhas repetidas, para o mesmo cliente não cair no treino e no teste.
- Escolaridade (345 clientes) e estado civil (54) têm códigos sem explicação no dicionário. Viraram "outros".
- A situação usa -2 e 0 em 67% dos registros, também sem explicação. Ler como "sem uso" e "pagou parte" combina com as faturas, mas
  é uma suposição, e a maior fragilidade da base.
- "Um mês de atraso" aparece em 3.667 clientes em setembro e em 34 registros antes disso. Ou o código mudou, ou setembro foi
  registrado antes de fechar.
- A variável mais forte sozinha, meses com atraso, tem AUC de 0,728. O alarme de vazamento dispara em 0,95.

## H1 e H2: cinco modelos

As regras foram gravadas antes dos resultados, no [ADR-0003](../docs/adr/0003-regras-das-hipoteses.md)
([`benchmark.json`](benchmark.json)).

| Modelo | AUC | KS | Brier | Acurácia | AUC só com cadastro | AUC com cadastro e setembro |
| --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 0,787 (0,780 a 0,794) | 0,432 | 0,133 | 82,1% | 0,627 | 0,769 |
| Random Forest | 0,787 (0,779 a 0,793) | 0,435 | 0,134 | 82,0% | 0,623 | 0,770 |
| Rede neural | 0,779 (0,771 a 0,786) | 0,426 | 0,136 | 81,9% | 0,624 | 0,753 |
| Regressão Logística | 0,765 (0,757 a 0,773) | 0,419 | 0,142 | 80,1% | 0,627 | 0,712 |
| Scorecard | 0,765 (0,757 a 0,772) | 0,411 | 0,138 | 81,9% | 0,624 | 0,750 |

**H1, machine learning supera os métodos tradicionais: confirmada.** O XGBoost fica 0,022 de AUC acima dos dois. Contra um Scorecard de
24 variáveis, mais forte e mais difícil de ler, são 0,016 (0,013 a 0,020). A Random Forest empata com ele, então o ganho é dos modelos
de árvores em geral.

**A acurácia engana.** Dizer que todos pagam acerta 77,9%. A regra "dois meses de atraso em setembro" acerta 82,0%, quase o mesmo que o
XGBoost.

**H2, o comportamento aumenta a precisão: confirmada, sem julgar os 15%.** Os seis meses somam de 0,139 a 0,164 de AUC. O cadastro daqui
não tem renda, emprego nem birô; com eles, o ganho seria menor. A pergunta mais justa é o que os cinco meses anteriores acrescentam a quem já vê
setembro: de 0,015 a 0,053, e 0,018 no XGBoost.

## H3: modelo final e explicações

É um XGBoost sem gênero, idade, escolaridade e estado civil, em que a chance não cai quando um atraso piora nem
sobe quando um pagamento aumenta ([ADR-0008](../docs/adr/0008-modelo-coerente-e-fila.md), [`modelo_final.json`](modelo_final.json),
[`explicacoes.json`](explicacoes.json)).

| | AUC | Brier | Atrasados em agosto: a chance cai se o atraso piora | Devedores em junho: a chance sobe se pagam mais |
| --- | --- | --- | --- | --- |
| Sem a trava | 0,787 | 0,133 | 50% | 45% |
| Modelo final | 0,787 | 0,134 | 0% | 0% |

A fatura e o limite ficaram livres e podem mexer para os dois lados. Entre os clientes com dois meses de atraso, não pagaram 75% dos que
usavam de 30% a 80% do limite e 66% dos que usavam mais, então uma fatura maior muitas vezes baixa a chance.

**Confirmada pela regra.** O modelo final supera o Scorecard em 0,021 e o de 24 variáveis em 0,016 (0,012 a 0,019). As parcelas somam a
saída do modelo com erro de 0,000004, e as dez variáveis mais importantes se repetem em 90% entre os cinco treinos. Nenhuma pessoa testou se
as explicações se entendem. A configuração do XGBoost foi escolhida nestes mesmos clientes, o que pode inflar um pouco a vantagem.

**Endividamento.** Outro modelo estima quem usará 80% ou mais do limite três meses depois. A AUC é de 0,933, mas repetir o uso de junho já
dá 0,881. Entre os 19.579 clientes ainda abaixo desse nível, são 0,887 contra 0,778.

## Quem procurar primeiro

O que se alcança falando com 20% dos clientes ([`decisao.json`](decisao.json)):

| Ordem da fila | Não pagaram, entre os alertados | Inadimplentes alcançados | Dinheiro alcançado |
| --- | --- | --- | --- |
| Sorteio | 22,5% | 20,3% | 20,0% |
| Maior fatura | 19,6% | 17,7% | 63,7% |
| Maior atraso em setembro | 54,2% | 49,0% | 55,4% |
| Chance do modelo | 57,6% | 52,1% | 54,7% |
| Taxa do atraso × fatura | 34,1% | 30,8% | 74,6% |
| Chance do modelo × fatura | 39,6% | 35,8% | 77,4% |

A quinta linha usa só quatro taxas, uma por atraso. Em dinheiro, o modelo acrescenta 2,8 pontos a ela (1,5 a 3,8).

## Viés

O alerta vai para os 20% de maior chance ([`vies.json`](vies.json)).

| Grupo | Clientes | Não pagaram | Chance prevista | Alerta errado | Alerta certo |
| --- | --- | --- | --- | --- | --- |
| Mulheres | 14.430 | 20,8% | 21,3% | 10,1% | 50,0% |
| Homens | 9.542 | 24,1% | 23,4% | 12,2% | 54,7% |
| Até 29 anos | 7.676 | 23,2% | 23,7% | 12,3% | 55,1% |
| 30 a 39 | 9.018 | 20,1% | 20,4% | 9,7% | 48,5% |
| 40 a 49 | 5.158 | 22,8% | 21,8% | 10,0% | 51,9% |
| 50 ou mais | 2.120 | 25,1% | 24,4% | 13,7% | 53,9% |

O alerta errado é medido entre quem pagou, e o certo, entre quem não pagou.

- A maior diferença entre os gêneros é de 4,7 pontos (2,3 a 7,3). Entre as idades é de 6,6 (4,4 a 10,6), acima dos 5 que o
  [ADR-0004](../docs/adr/0004-modelo-final-e-vies.md) marcou para discussão.
- Com os quatro dados pessoais, a AUC mudaria em 0,0013 (0,0001 a 0,0024), e a diferença entre os gêneros subiria para 6,4.
- Sem eles, as outras variáveis ainda adivinham o gênero com AUC de 0,605.
- Treinar para aproximar os erros, com o mesmo número de alertas, baixa a diferença entre os gêneros de 3,8 para 2,0 e a das idades de 6,3
  para 4,4. O acerto vai de 51,1% para 49,7%. O método empata milhares de clientes na mesma nota, então não serve para ordenar a fila.

## Famílias no Brasil

De 2023 em diante, a previsão de 12 meses errou em média 0,34 ponto na inadimplência e 0,48 no endividamento. Repetir o último mês
errou 0,41 e 0,55 ([`brasil_previsao.json`](brasil_previsao.json)). As duas vantagens podem ser zero. Antes de janeiro de 2025,
quando uma regra contábil mudou a série, elas não existiam: 0,19 contra 0,19, e 0,46 contra 0,43.

## O teste, aberto uma vez

Os 5.993 clientes de teste foram abertos para a versão anterior dos modelos, no commit `d862af5` ([`teste_unico.json`](teste_unico.json)). A
AUC foi de 0,777 (0,762 a 0,792), o Brier de 0,135, e 56% dos alertados não pagaram. Uma segunda leitura detalhou o endividamento, sem
escolher nada. A versão atual não tem resultado de teste: abri-lo de novo faria dele parte da escolha.

Os intervalos deste relatório cobrem a sorte de quais clientes aparecem, não a de treinar em outra base. Como o alvo é de um mês só, também
não dá para saber quanto os modelos perderiam em uma época diferente.
