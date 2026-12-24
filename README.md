# Inadimplência na prática

[![Testes](https://github.com/jpgso/inadimplencia-na-pratica/actions/workflows/testes.yml/badge.svg)](https://github.com/jpgso/inadimplencia-na-pratica/actions/workflows/testes.yml)

[![Pontos vermelhos, os clientes que não pagaram, saem do sorteio e vão para o começo da fila montada pelo modelo](docs/img/fila.gif)](https://jpgso.github.io/inadimplencia-na-pratica/)

Três hipóteses do meu TCC sobre risco de crédito, testadas com dados abertos. Na
**[página do projeto](https://jpgso.github.io/inadimplencia-na-pratica/)** você muda a ordem da fila de cobrança, tenta descobrir
quem não pagou antes do modelo, simula um cliente e vê a dívida das famílias brasileiras mês a mês.

## O que os dados responderam

| Hipótese do TCC | Resposta |
| --- | --- |
| Machine learning supera Scorecard e Regressão Logística | Confirmada, com vantagem pequena: AUC de 0,787 contra 0,765 dos dois |
| Variáveis de comportamento aumentam a precisão em até 15% | O ganho existe. Os 15% não puderam ser testados, porque o cadastro desta base é pobre |
| Modelos complexos com explicação equilibram precisão e transparência | Confirmada, depois de corrigir um modelo que dava chance menor a clientes mais atrasados |

Dois resultados que as hipóteses não previam:

- **A fatura pesa mais que o modelo.** Falando com 20% dos clientes, começar pelo maior atraso alcança 55% do dinheiro que ficaria
  sem pagar. A taxa média de cada atraso vezes a fatura, sem modelo nenhum, alcança 75%. Com o XGBoost, são 77%.
- **A acurácia não separa os modelos.** A base é desbalanceada, e dizer que todos pagam já acerta 77,9%. A regra "dois meses de
  atraso" acerta 82,0%, e o XGBoost, 82,1%.

As tabelas completas e as ressalvas estão em [reports](reports/README.md), e os motivos de cada escolha, em [docs/adr](docs/adr).

## Rodar

É preciso ter o [uv](https://docs.astral.sh/uv/). A base é baixada sem conta nem senha.

```
uv run just setup
uv run just test
uv run just tudo        # baixa a base e refaz os modelos e a página, em cerca de 10 minutos com 4 núcleos
uv run just bcb         # atualiza as séries do Banco Central e a previsão
uv run just ver-pagina  # http://localhost:8000
uv run just midia       # refaz o vídeo, o GIF e os cartões; precisa do Node.js
```

## O que olhar no código

- [`scorecard.py`](src/credit_risk/scorecard.py): faixas, WoE e pontos sem biblioteca pronta, com a soma que cabe em uma folha.
- [`validation.py`](src/credit_risk/validation.py): validação cruzada aninhada, em que a parte avaliada não escolhe nada.
- [`final_model.py`](src/credit_risk/final_model.py): a trava de coerência e o teste que mostra o defeito sem ela.
- [`model.js`](docs/js/model.js): o XGBoost e os valores de Shapley no navegador, conferidos contra o Python.
- [`test_page.py`](tests/test_page.py): falha se um número da página divergir do resultado.

## Como usei IA

O código, os testes e os textos foram feitos com o Claude, e os commits registram isso. As hipóteses vêm do meu TCC. Decidi usar uma base
aberta, os limiares que confirmam ou derrubam cada hipótese, o que o painel mostraria, corrigir o Scorecard e publicar no GitHub. As
outras decisões foram propostas pelo Claude, e cada ADR diz de quem foi.

## Limites

Os clientes são de um banco de Taiwan, em 2005, e já tinham cartão. O alvo é de um mês só, então nenhum modelo foi testado em outra época, o
que um banco exigiria. Nada nos modelos vale para o Brasil: a página do Brasil usa só séries do Banco Central. É um estudo e não serve
para decidir o crédito de ninguém.

## Licença e fontes

Código com licença [MIT](LICENSE). Os dados e as fontes tipográficas mantêm as licenças de origem. O vídeo usa o
[Remotion](https://www.remotion.dev/docs/license), gratuito para pessoas e empresas de até três funcionários.

- Yeh, I. (2009). [Default of Credit Card Clients](https://doi.org/10.24432/C55S3H). UCI Machine Learning Repository,
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Os dados foram adaptados.
- Banco Central do Brasil, [Portal de Dados Abertos](https://dadosabertos.bcb.gov.br/): séries 21084, 29037 e 29034.
