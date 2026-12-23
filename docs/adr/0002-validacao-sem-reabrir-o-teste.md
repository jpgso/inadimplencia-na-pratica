# ADR-0002: validação cruzada aninhada, sem reabrir o teste

**Status:** aceito em 2026-12-23, antes do benchmark. **Decisor:** Claude.

## Contexto

A divisão do projeto separa 20% dos clientes para teste. Esse teste já foi aberto uma vez, para medir os dois modelos do
painel. Usá-lo de novo para comparar cinco modelos o transformaria em parte da escolha.

## Decisão

1. O benchmark, as explicações e a auditoria de viés usam só os 80% de treino, 23.972 clientes.
2. A comparação é por validação cruzada aninhada: 5 partes, repetidas 3 vezes. A configuração de cada modelo sai de outra
   validação, de 3 partes, feita só com as linhas de treino da rodada. A parte avaliada não escolhe nada.
3. Cada modelo tem duas configurações candidatas, uma simples e uma mais flexível. No empate em três casas, fica a simples.
4. A AUC é a média das 3 repetições. O intervalo de 95% vem de 1.000 sorteios de clientes, iguais para todos os modelos.
5. Todo pré-processamento fica dentro do `Pipeline`. Os cinco modelos usam pesos de classe, sem reamostragem.

## Consequências

- Depois de aberto, o teste foi lido mais uma vez, para detalhar o modelo de endividamento entre quem ainda não estava
  endividado. O ajuste era o mesmo, e nada foi escolhido com esse número.
- O intervalo cobre a variação de quais clientes aparecem, não a de treinar em outra amostra.
- Os números do benchmark são de validação cruzada. O único resultado de teste do projeto é o dos modelos do painel.
