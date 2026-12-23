# ADR-0007: versão do painel em página estática

**Status:** aceito em 2026-12-23. **Decisor:** autor (ter a página), Claude (como).

## Contexto

O painel em Streamlit precisa de Python. Quem visita o portfólio quer abrir um link. O GitHub Pages só serve arquivos prontos.

## Decisão

1. `uv run just pagina` gera três páginas em `docs/`: famílias no Brasil, clientes em risco e perdas. O simulador fica só no
   Streamlit.
2. Textos, números e gráficos saem das mesmas funções do Streamlit. Um teste falha se as páginas ficarem velhas.
3. A conta das perdas muda com os controles, então foi reescrita em JavaScript, em `docs/assets/conta.js`. Um teste roda a versão
   do navegador e a de Python com as mesmas premissas e compara todos os textos.
4. Fonte e bibliotecas de gráfico vão no repositório. A página não carrega nada de terceiros nem usa cookies.
5. O GitHub Pages lê a pasta `docs/` do ramo `main`, sem etapa de publicação.

## Consequências

- Os dados do Brasil são os da última geração. Para atualizar: `uv run just bcb`, `uv run just pagina` e um commit.
- As duas versões da conta precisam mudar juntas. O teste que as compara é pulado sem o Node.js.
- Tudo em `docs/` fica acessível pela página, inclusive estes registros de decisão.
