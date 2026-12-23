# ADR-0001: base aberta da UCI e camadas em DuckDB

**Status:** aceito em 2026-12-23. **Decisor:** autor (base), Claude (camadas).

## Contexto

O projeto testa três hipóteses do TCC do autor com dados reais e precisa ser público e reproduzível. Uma primeira versão
usou a base de uma competição, cujas regras só permitem o uso para os fins da própria competição. Ela continua privada, e
nenhum resultado dela aparece aqui.

## Decisão

1. A base é a [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
   (Yeh, 2009), com licença CC BY 4.0: 30 mil clientes de cartão de um banco de Taiwan, de abril a setembro de 2005, e quem
   não pagou em outubro.
2. O arquivo passa por três camadas em DuckDB. A bronze guarda o original. A silver tira 35 clientes repetidos, traduz os
   códigos e transforma as colunas mensais em uma tabela de um cliente por mês. A gold tem uma linha por cliente, com 28
   variáveis.
3. Só entram meses anteriores ao do alvo. A exploração para se alguma variável sozinha tiver AUC acima de 0,95.
4. O download só segue se o hash SHA-256 for o do arquivo estudado.

## Consequências

- Qualquer pessoa refaz tudo com `uv run just tudo`, sem conta nem senha.
- A base não tem renda, bens nem notas de birôs, e o cadastro tem só cinco variáveis. Isso limita a H2 (ADR-0003).
- Os clientes são de outro país e de 2005. Nada nos modelos vale para o Brasil.
- Os códigos 0, 5 e 6 de escolaridade e 0 de estado civil não têm significado documentado e viram "outros".
