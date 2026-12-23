# Fase 3: dá para explicar o modelo, e ele trata os grupos de forma parecida?

Números de `reports/explicacoes.json` e `reports/vies.json` (`uv run just explicacoes` e `uv run just vies`). Tudo vem da
validação cruzada nos 80% de treino. As decisões estão no
[ADR-0004](../docs/adr/0004-modelo-final-e-vies.md).

O modelo final é um XGBoost sem gênero, idade, escolaridade e estado civil. Tirar os quatro custou 0,001 de AUC.

## O que pesa na previsão

![Variáveis com maior peso](figures/importancia.png)

O SHAP divide cada previsão entre as variáveis. A situação de setembro, os meses com atraso, o pior atraso e o limite somam
53% do efeito médio. O resto se espalha em 20 variáveis pequenas.

Três clientes, escolhidos por regra (os mais perto dos pontos de 10%, 80% e 97% da distribuição de risco):

| Cliente | Chance | Pagou? | O que mais pesou |
| --- | --- | --- | --- |
| A | 6% | Sim | Limite alto e nenhum atraso reduziram o risco |
| B | 34% | Não | Um atraso de dois meses aumentou o risco; setembro em dia reduziu |
| C | 76% | Não | Dois meses de atraso em setembro e atraso nos seis meses |

## H3: modelo complexo com explicação equilibra precisão e transparência? Confirmada, pela regra

- **Precisão:** AUC de 0,787, contra 0,769 do Scorecard que parte das mesmas 24 variáveis. A diferença é 0,018 (0,015 a
  0,022). Contra a primeira versão do Scorecard, mais precisa e menos clara, é 0,016 (0,013 a 0,020).
- **Explicação exata:** a soma das contribuições reproduz a saída do modelo, com erro de 0,000004.
- **Explicação estável:** as dez variáveis mais importantes se repetem em 96% entre os cinco treinos.

A regra verifica se a explicação é fiel ao modelo. Ela não testa se um cliente ou um analista a entenderia.

As duas medidas têm ressalvas. Os cinco treinos dividem 75% das linhas e a mesma semente, o que favorece a repetição. E o modelo
final foi escolhido entre quatro candidatos nesses mesmos clientes, enquanto o Scorecard passou por validação aninhada. O
segundo colocado ficou a 0,0004 de AUC, então a vantagem é mínima.

**O Scorecard também não é transparente de graça.** A primeira versão usava as 24 variáveis, e em 6 delas os pontos saíam ao
contrário: quem nunca atrasou ganhava 4 pontos, e quem atrasou quatro meses ou mais ganhava 59. Isso acontece quando variáveis
parecidas entram juntas e uma compensa a outra. Agora sai toda variável cujo sinal contradiz os dados
([ADR-0006](../docs/adr/0006-scorecard-sem-pontos-invertidos.md)). Sobraram 17, nenhuma invertida, com 0,002 a menos de AUC. Por
exemplo, quem estava em dia em setembro ganha 38 pontos, e quem tinha dois meses de atraso ou mais perde 7.

A tabela está em [`scorecard_pontos.csv`](scorecard_pontos.csv). Dezessete variáveis ainda são muitas para um analista conferir à
mão, e várias mudam a nota em só 2 ou 3 pontos.

## O alerta atinge os grupos de forma parecida?

O alerta vai para os 20% de maior risco. Entre eles, 57% não pagaram.

| Grupo | Clientes | Não pagaram | Alerta errado (entre quem pagou) | Alerta certo (entre quem não pagou) |
| --- | --- | --- | --- | --- |
| Mulheres | 14.430 | 20,8% | 10,1% | 50,0% |
| Homens | 9.542 | 24,1% | 12,3% | 54,2% |
| Até 29 anos | 7.676 | 23,2% | 12,3% | 55,1% |
| 30 a 39 | 9.018 | 20,1% | 9,7% | 48,4% |
| 40 a 49 | 5.158 | 22,8% | 10,2% | 51,2% |
| 50 ou mais | 2.120 | 25,1% | 13,7% | 53,7% |

A maior diferença de erro é de 4,2 pontos entre os gêneros (2,1 a 6,8) e 6,7 entre as idades (4,4 a 10,6). A da idade passa do
limite de 5 pontos marcado para discussão. Na parte de clientes que recebe o alerta, certo ou errado, a diferença é de 4,0
pontos entre os gêneros e 6,3 entre as idades. Parte disso acompanha a inadimplência de cada grupo, mas um bom pagador homem
ainda recebe alerta errado com mais frequência que uma boa pagadora.

## Dá para melhorar?

![Diferença entre grupos em cada cenário](figures/vies_por_cenario.png)

| Cenário | AUC | Diferença entre gêneros | Diferença entre idades | Alertados que não pagaram |
| --- | --- | --- | --- | --- |
| Modelo final | 0,787 | 4,2 | 6,7 | 57% |
| Com gênero | 0,787 | 6,0 | 6,7 | 57% |
| Com idade | 0,787 | 4,6 | 9,1 | 57% |
| Com os quatro | 0,789 | 6,1 | 8,5 | 57% |
| Treinado para aproximar os erros* | 0,731 | 1,3 | 5,9 | 49% |

\* Não compare esta linha com as outras. Este método dá notas grossas: milhares de clientes empatam no corte dos 20%, e todos os
alertas saíram de um sorteio entre eles. A comparação justa alerta todos os empatados, 27% dos clientes, e a mesma quantidade no
modelo final:

| Com 27% de alertas | Diferença entre gêneros | Diferença entre idades | Alertados que não pagaram |
| --- | --- | --- | --- |
| Modelo final | 3,6 (2,4 a 6,1) | 6,3 (4,2 a 10,0) | 49,8% |
| Treinado para aproximar os erros | 2,3 (1,2 a 4,8) | 5,3 (3,5 a 9,1) | 49,2% |

- **Deixar os dados pessoais de fora é a escolha certa aqui.** Incluí-los quase não melhora a previsão. O gênero ainda aumenta a
  diferença entre homens e mulheres. Com a idade o sinal é o mesmo, mas menos seguro.
- **Treinar para aproximar os erros custou pouco e ajudou pouco.** As diferenças caem cerca de um ponto, dentro da margem de erro.
  O modelo final não usa o método por outro motivo: com tantos empates, ele não serve para ordenar clientes nem para calcular
  perdas.
- **Tirar a coluna não apaga a informação.** Com as outras variáveis, adivinhar o gênero fica só um pouco melhor que um sorteio
  (AUC de 0,605), e a idade quase não aparece (R² de 0,03).

Os intervalos entre as idades são largos, e a medida pega sempre o maior e o menor grupo. Mesmo sem viés ela daria algo acima
de zero. Trate os valores como sinal, não como medida exata.

## LGPD

No Brasil, o art. 20 da [Lei 13.709/2018](https://planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/L13709compilado.htm) permite
pedir a revisão de decisões tomadas só por máquina, inclusive as de crédito, e informações claras sobre os critérios. Uma
explicação por cliente ajuda a cumprir isso. A base é estrangeira e anônima, então a lei entra só como contexto. Este texto não
é parecer jurídico.
