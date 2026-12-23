# Fase 1: o que há na base

Números de `reports/exploracao.json` (`uv run just exploracao`). O que olha quem pagou ou não usa só os 80% de treino.

A base é a [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (Yeh,
2009; CC BY 4.0): 30 mil clientes de cartão de um banco de Taiwan. Há seis meses de situação, fatura e pagamento, de abril a
setembro de 2005. O alvo é não ter pago em outubro.

## Qualidade

| Conferência | Resultado | O que foi feito |
| --- | --- | --- |
| Linhas repetidas, iguais em tudo menos no código | 35 | Removidas, para a mesma linha não cair no treino e no teste |
| Valores ausentes | 0 | Nada |
| Escolaridade com código sem significado (0, 5 e 6) | 345 clientes | Viram "outros" |
| Estado civil com código sem significado (0) | 54 clientes | Viram "outros" |
| Situação mensal com código fora do dicionário (-2 e 0) | 67% dos registros | Mantidos como números |

A última linha é a mais séria. O dicionário só explica o "pagou em dia" e os meses de atraso. A leitura usual, "sem uso" para
-2 e "pagou parte" para 0, faz sentido com as faturas, mas não é oficial. O código "1 mês de atraso" aparece em 3.667 clientes
em setembro e em 28 em agosto: a forma de registrar mudou, ou setembro foi registrado antes de fechar.

## O alvo

No treino, 22,1% dos 23.972 clientes não pagaram. Quem chutasse "todos pagam" acertaria 77,9%. Por isso a acurácia engana e a
comparação usa AUC, KS e Gini.

![Inadimplência por meses com atraso](figures/atraso_e_inadimplencia.png)

O número de meses com atraso separa bem os extremos: 12% de quem nunca atrasou deixou de pagar, contra 70% de quem atrasou nos
seis meses. O uso do limite separa pouco: 17% entre quem usa até 30% e 26% acima de 80%.

## Vazamento

Nenhuma variável vem de outubro. A mais forte sozinha, meses com atraso, tem AUC de 0,728. O limite de alarme é 0,95, e há um
teste automático para ele. A idade tem AUC de 0,500, mas não é inútil: o risco é maior nas duas pontas,
e a AUC de uma variável só enxerga relações que sobem ou descem sempre.
