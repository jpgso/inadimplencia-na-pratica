# ADR-0005: painel de quatro páginas, com simulador

**Status:** aceito em 2026-12-23. **Decisor:** autor (conteúdo das três primeiras páginas), Claude (simulador e aparência).

## Contexto

Quem visita o portfólio quer ver o que o modelo faz e quanto confiar nele, sem baixar dados nem treinar nada.

## Decisão

1. O painel é um app Streamlit que lê só arquivos do repositório: resultados em `reports/` e o modelo em `models/`.
2. As páginas são: famílias no Brasil (só séries do Banco Central), clientes em risco, perdas se a previsão se confirmar e
   simulador. A página do Brasil não usa a base de Taiwan.
3. A lista de clientes traz só gente do teste, com código novo e sem gênero, idade, escolaridade ou estado civil.
4. O simulador usa o mesmo XGBoost das páginas de clientes. O usuário parte de um cliente inventado, muda limite, situação,
   faturas e pagamentos, e vê a chance, a faixa e o peso de cada grupo de informações. Nada é gravado.
5. As cores têm um significado só em todas as páginas: laranja é previsão, azul é o que aconteceu, cinza é comparação.
6. As perdas dependem de juros, prazo e recuperação, que a base não traz. São premissas que o usuário pode mudar.

## Consequências

- Modelo, limiares e textos precisam mudar juntos. Um teste confere que o modelo gravado abre e dá a mesma chance de antes
  para os clientes inventados.
- O simulador mostra associação. Ele não diz o que aconteceria com alguém que mudasse de comportamento.
