# ADR-0004: modelo final sem dados pessoais sensíveis e auditoria de viés

**Status:** aceito em 2026-12-23, antes da auditoria. **Decisor:** Claude, com base no modelo do painel aprovado pelo autor.
Complementado pelo [ADR-0008](0008-modelo-coerente-e-fila.md).

## Decisão

1. O modelo final é o XGBoost do painel, sem pesos de classe, porque a probabilidade vira dinheiro na página de perdas. Ele
   não usa gênero, idade, escolaridade nem estado civil.
2. A regra de decisão é uma só: os 20% de maior risco recebem o alerta. O corte de cada cenário sai dos seus próprios
   escores na validação cruzada, então todos alertam a mesma quantidade de clientes.
3. Os grupos são gênero (feminino e masculino, como no cadastro) e idade (até 29, 30 a 39, 40 a 49, 50 ou mais).
4. As medidas principais, por atributo, são a diferença entre o maior e o menor grupo em:
   - parte dos clientes que recebe o alerta (paridade);
   - alerta errado, entre os que pagaram, e alerta certo, entre os que não pagaram. A maior das duas é a diferença de
     chances iguais.
5. O intervalo de 95% vem de 1.000 sorteios que mantêm o tamanho de cada grupo e o número de inadimplentes dele.
6. Uma diferença de 0,05 ou mais é marcada como relevante para discussão. Não é, sozinha, prova de discriminação.

## Cenários

| Cenário | O que muda |
| --- | --- |
| `final` | Sem os quatro dados pessoais |
| `com_genero` | Acrescenta o gênero |
| `com_idade` | Acrescenta a idade |
| `com_todos` | Acrescenta os quatro |
| `mitigado` | Sem os quatro, treinado para aproximar os erros entre os oito grupos de gênero e idade |

O relatório mede também quanto do gênero e da idade dá para adivinhar com as outras variáveis: tirar a coluna não apaga a
informação.

## LGPD

O art. 20 da [Lei 13.709/2018](https://planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/L13709compilado.htm) dá ao titular o
direito de pedir revisão de decisões automatizadas, inclusive as de crédito, e informações sobre os critérios usados. É o
motivo prático para explicar cada decisão. A base é estrangeira e anônima, então a lei entra só como contexto.

## Acrescentado depois dos resultados

A revisão mostrou que o cenário `mitigado` dá notas grossas: milhares de clientes empatam no corte dos 20%, e um sorteio decidia
quem recebia o alerta. A regra dos 20% ficou como estava, mas o relatório tira as conclusões de outra comparação, em
`same_volume`: o mitigado alerta todos os empatados, e o modelo final alerta a mesma quantidade. A contagem de variáveis
invertidas do Scorecard também veio depois, e levou ao ADR-0006.
