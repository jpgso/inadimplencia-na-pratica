# Painel de risco: o que ele mostra e quanto confiar

Os números vêm de `reports/brasil_previsao.json` e `reports/cartoes_resultados.json`. As decisões estão no
[ADR-0005](../docs/adr/0005-painel-e-simulador.md). Para abrir: `uv run just painel`.

## 1. Famílias no Brasil

Séries públicas do Banco Central, consultadas em 22/12/2026:
[inadimplência das pessoas físicas (21084)](https://dadosabertos.bcb.gov.br/dataset/21084-inadimplencia-da-carteira-de-credito---pessoas-fisicas---total),
[endividamento das famílias (29037)](https://dadosabertos.bcb.gov.br/dataset/29037-endividamento-das-familias-com-o-sistema-financeiro-nacional-em-relacao-a-renda-acumulada-dos)
e [renda comprometida (29034)](https://dadosabertos.bcb.gov.br/dataset/29034-comprometimento-de-renda-das-familias-com-o-servico-da-divida-com-o-sistema-financeiro-nacion).

Em outubro de 2026, a inadimplência das famílias era de 6,1%. Em setembro, o endividamento era de 50,0% da renda anual, e
29,0% da renda ia para dívidas. As três subiram em 12 meses.

Parte da alta da inadimplência é contábil. Desde janeiro de 2025, a dívida atrasada fica mais tempo na carteira dos bancos.
O Banco Central [estimou](https://www.bcb.gov.br/content/ri/relatorioinflacao/202509/rpm202509b6p.pdf) que isso explica
0,53 dos 0,78 ponto percentual de alta da inadimplência total no primeiro semestre de 2025. Não há número para as famílias.

**Previsão de 12 meses.** Erro médio em meses que o modelo não viu, em pontos percentuais:

| Série | Previsão | Faixa | Erro do modelo | Repetir o último valor |
|-------|----------|-------|----------------|------------------------|
| Inadimplência, outubro de 2027 | 6,6% | 5,9% a 7,3% | 0,34 | 0,41 |
| Endividamento, setembro de 2027 | 50,2% | 47,8% a 52,5% | 0,48 | 0,55 |

Três ressalvas:

- A vantagem só aparece a partir de janeiro de 2025. Antes, o modelo empatava na inadimplência (0,19 nos dois) e errava um
  pouco mais no endividamento (0,46 contra 0,43).
- A faixa da inadimplência é otimista. Calculada só com o passado, ela conteve 62% dos meses, para uma meta de 80%.
- São cerca de 35 previsões que se sobrepõem, não 35 provas independentes.

## 2. Clientes em risco

A base é a [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (Yeh,
2009; CC BY 4.0): clientes de cartão de um banco de Taiwan, em 2005. Depois de tirar 35 repetidos, 23.972 clientes foram
para o treino e 5.993 para o teste, aberto uma única vez para medir os modelos.
Uma segunda leitura, sem escolher nada, detalhou o endividamento entre quem ainda não estava endividado.

| Modelo | AUC (intervalo de 95%) | KS | Gini | Brier |
|--------|------------------------|----|------|-------|
| Inadimplência no mês seguinte | 0,777 (0,762 a 0,792) | 0,420 | 0,554 | 0,135 |
| Endividamento em três meses | 0,935 (0,928 a 0,941) | 0,713 | 0,869 | 0,087 |

- **Inadimplência.** Dos 1.189 clientes marcados como alto risco, 56% não pagaram, contra 22% na carteira toda. O alerta
  alcança 50% dos que não pagaram; a outra metade escapa. A chance prevista acompanha o que ocorreu nas dez faixas de risco.
- **Endividamento.** A AUC alta é esperada, porque quem usa muito limite costuma continuar usando. Só olhar o uso em junho
  já dá 0,893. Entre quem ainda não estava endividado, o modelo tem 0,891, contra 0,804.
  Nesse grupo, 67% dos 255 marcados ficaram endividados, e o alerta alcançou só 24% dos casos novos. É esse o acerto a
  esperar da categoria "Pode ficar endividado", não os 85% de todos os marcados.

**Onde está o dinheiro.** O painel ordena os clientes pela dívida em risco, que é a fatura multiplicada pela chance de não
pagamento. Os 409 clientes de alto risco que já estão endividados são 7% da carteira e concentram 33% dessa dívida.

**Tratamento dos grupos.** Os modelos não usam gênero, idade, escolaridade nem estado civil. Ainda assim, entre os que
pagaram, o alerta errado atinge 12,8% dos homens e 10,3% das mulheres. Por idade, vai de 9,7% (30 a 39 anos) a 13,8% (até
29 anos). Um banco teria de avaliar essas diferenças antes de usar o modelo.

## 3. Perdas se a previsão se confirmar

Com as premissas iniciais (juros de 20% ao ano, seis meses de atraso e 25% recuperados), a perda esperada é de NT$ 46,2
milhões, 15% da carteira. O modelo esperava 1.323 clientes sem pagar, e 1.326 não pagaram. Em dinheiro, a previsão ficou
8,2% abaixo da perda calculada com quem de fato não pagou (NT$ 50,3 milhões). Numa reamostragem
dos clientes, o intervalo de 95% dessa diferença vai de cerca de 15% abaixo a quase zero, então o sinal de que o modelo
subestima as dívidas maiores é fraco.

Isso confere a parte da chance, não a das premissas. A base não traz juros, recuperação nem perda real.

## 4. Simulador

A quarta página pontua um cliente inventado com o mesmo modelo de inadimplência. Ela mostra a chance, a faixa de risco e
quanto pesou cada grupo de informações. As contribuições somam exatamente a saída do modelo; o que elas explicam é o
modelo, não a vida do cliente.

## Limites

- Os clientes são de Taiwan, em 2005. Nada das seções 2 e 3 vale para o Brasil.
- A base não tem renda nem bens. O endividamento é medido pelo limite do cartão, e o patrimônio não é estimado.
- A previsão de endividamento da lista usa julho a setembro, mas o modelo aprendeu com abril a junho. O código "um mês de
  atraso" quase não existe nos meses do aprendizado, então a chance de quem tem esse código em setembro é menos confiável.
- A auditoria por gênero e idade cobre só o modelo de inadimplência.
- "Não pagou" é o calote do mês seguinte, e parte dessas pessoas pode ter pago depois.
- O painel é uma demonstração de estudo. Uma decisão de crédito real exigiria dados atuais e revisão humana.
