# ADR-0010: no vermelho e no azul, um ponto para cada cliente

**Status:** proposto em 2026-12-24. **Decisor:** o autor pediu para repensar o painel, com liberdade para mudar tudo; o desenho foi
proposto pelo Claude. Troca os itens 4 e 5 do ADR-0009.

## Contexto

O desenho de boleto tinha problemas de leitura:

- No celular, a primeira tela só tinha texto, e o primeiro gráfico ficava duas telas abaixo.
- Cada barra do código de barras reunia 200 clientes, e era preciso ler a legenda para saber disso.
- O resultado principal, comparar pessoas alcançadas com dinheiro alcançado, ficava em faixas hachuradas difíceis de comparar.
- O rosa marcava coisas diferentes em cada parte.
- A escala dos modelos ia de 50 a 100 e espremia os intervalos, que são a parte importante.

## Decisão

1. Duas cores com um significado só, tirado da expressão "estar no vermelho": vermelho é quem não pagou, azul é quem pagou. O que está fora
   do alerta fica desbotado. As duas cores continuam distintas para quem tem daltonismo.
2. A página abre com a multidão: um ponto para cada um dos 23.972 clientes, que se reorganizam quando a ordem da fila muda.
3. A ficha do projeto vem logo depois da multidão, com um menu fixo das partes e um vídeo de 20 segundos.
4. As ordens da fila são comparadas em um plano, com pessoas em um eixo e dinheiro no outro. A tabela continua disponível.
5. A escala dos modelos vai de 65 a 82, com os limites escritos.
6. O vídeo, o GIF e os cartões são desenhados a partir dos dados da página (`uv run just midia`).

## Consequências

- A quantidade de pontos vermelhos em cada trecho da fila é a do resultado. O lugar de cada ponto dentro do trecho e o caminho que ele faz
  são só desenho.
- Os números dentro do vídeo e das imagens não passam pelos testes. Se `reports/` mudar, é preciso refazer a mídia.
- O vídeo depende do Remotion e do Node.js. A página não depende de nenhum dos dois.
