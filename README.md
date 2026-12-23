# Inadimplência na prática

Dá para prever quem não vai pagar a próxima fatura, explicar o motivo e tratar as pessoas de forma parecida? Este projeto testa,
com dados abertos, três hipóteses do meu TCC sobre risco de crédito.

![Clientes em risco, no painel](docs/imagens/painel-clientes.png)

## O que os dados responderam

| Hipótese do TCC | Resposta | O que sustenta |
| --- | --- | --- |
| Machine learning supera Scorecard e Regressão Logística | Confirmada | O XGBoost tem AUC de 0,787, contra 0,769 e 0,761. O ganho é consistente, mas pequeno |
| Variáveis de comportamento aumentam a precisão em até 15% | Confirmado o ganho; o "15%" não pôde ser testado | A AUC sobe de 0,627 para 0,787, mas o cadastro desta base é pobre demais para uma comparação justa |
| Um modelo complexo com explicações equilibra precisão e transparência | Confirmada, por uma regra técnica | A explicação reproduz o modelo e se repete entre treinos. Não foi testada com pessoas |

AUC é a chance de o modelo dar nota de risco maior a quem não pagou do que a quem pagou: 0,5 é sorteio e 1 é perfeito.

**No teste, com 5.993 clientes que o modelo nunca viu**, a AUC foi 0,777. Entre os clientes marcados como alto risco, 56% não
pagaram, contra 22% da carteira. Metade dos que não pagaram escapou do alerta.

## Relatórios

1. [O que há na base](reports/exploracao.md): qualidade, alvo e vazamento.
2. [Qual modelo prevê melhor](reports/hipoteses.md): cinco modelos, H1 e H2.
3. [Explicações e viés](reports/explicacoes-e-vies.md): H3, diferenças por gênero e idade, LGPD.
4. [Painel](reports/painel.md): famílias no Brasil, clientes em risco, perdas e simulador.

## Rodar

O painel tem duas versões com os mesmos números: a página estática em `docs/`, feita para o GitHub Pages
(`uv run just ver-pagina` abre no seu computador), e o
app em Streamlit, que também traz o simulador.

É preciso ter o [uv](https://docs.astral.sh/uv/). Não precisa de conta, senha nem download manual.

```
uv run just setup    # instala tudo
uv run just painel   # abre o painel; os resultados e o modelo já vêm no repositório
uv run just tudo     # baixa a base e refaz as fases 1 a 4, em cerca de 20 minutos
uv run just test
```

![Simulador de crédito](docs/imagens/painel-simulador.png)

## Como foi feito

- **Dados** em três camadas com DuckDB e SQL: o arquivo original, a versão limpa e 28 variáveis por cliente.
- **Regras antes dos resultados.** Os critérios de cada hipótese estão em um commit anterior ao benchmark. Não foi às cegas: o
  [ADR-0003](docs/adr/0003-regras-das-hipoteses.md) conta o que já se sabia.
- **Validação cruzada aninhada** em 80% dos clientes. O teste de 20% foi aberto só para os modelos do painel e não escolheu nada.
- **Sem gênero, idade, escolaridade e estado civil** no modelo final. A auditoria mede o que sobra de diferença.

As decisões, com os motivos, estão em [`docs/adr`](docs/adr).

## Limites

- Os clientes são de um banco de Taiwan, em 2005. Nada nos modelos vale para o Brasil. A página do Brasil usa só séries do Banco
  Central.
- Todos já tinham cartão, e a base não traz renda, bens nem birôs.
- Entre bons pagadores, o alerta errado é mais comum em homens e nas pontas de idade. O grupo de idade mais atingido muda
  entre a validação e o teste.
- É um estudo. Não serve para decidir crédito de ninguém.

## Licença e fontes

O código usa a licença [MIT](LICENSE). Os dados, a fonte e as bibliotecas de gráfico mantêm as licenças de origem.

- Yeh, I. (2009). *Default of Credit Card Clients*. UCI Machine Learning Repository.
  [doi.org/10.24432/C55S3H](https://doi.org/10.24432/C55S3H). Licença [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Os dados foram adaptados.
- Banco Central do Brasil, [Portal de Dados Abertos](https://dadosabertos.bcb.gov.br/): séries 21084, 29037 e 29034.
