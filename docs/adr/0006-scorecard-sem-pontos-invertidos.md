# ADR-0006: Scorecard sem pontos invertidos

**Status:** aceito em 2026-12-23, antes de medir o novo Scorecard. **Decisor:** autor (corrigir), Claude (como).
O modo de escolher as variáveis mudou no [ADR-0008](0008-modelo-coerente-e-fila.md).

## Contexto

O primeiro Scorecard usava 24 variáveis, e em 6 delas os pontos saíam ao contrário: quem nunca atrasou ganhava 4 pontos, e quem
atrasou quatro meses ou mais ganhava 59. Variáveis parecidas entravam juntas, e a regressão compensava uma com a outra. Um banco
não usaria essa tabela, e ela não servia de exemplo de modelo transparente.

## Decisão

1. Depois das faixas e do corte por IV, o Scorecard ajusta a regressão e olha o sinal de cada variável. Se faixas mais seguras
   valem menos pontos, sai a variável com o pior sinal. O ajuste se repete até não sobrar nenhuma.
2. Isso acontece dentro do `fit`, só com as linhas de treino de cada rodada. As duas configurações candidatas não mudam.
3. A tabela publicada usa a configuração mais escolhida na validação cruzada.
4. A mudança veio depois de conhecer os resultados, e um rival mais fraco facilitaria a H1 e a H3. Por isso a versão antiga
   continua medida, e as duas hipóteses só são confirmadas se a regra do ADR-0003 valer contra as duas versões.

## Consequências

- A AUC do Scorecard pode cair. A queda é o preço da tabela legível, e aparece no relatório.
- O sinal correto não garante que a tabela seja boa para uso real. Faltam a análise de especialistas e dados atuais.
