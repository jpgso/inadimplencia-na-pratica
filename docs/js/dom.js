/** Cria um elemento. Chaves com `--` viram variáveis de CSS, e o que não é propriedade, atributo. */
export function el(name, properties = {}, ...children) {
  const node = document.createElement(name);
  for (const [key, value] of Object.entries(properties)) {
    if (key.startsWith('--')) node.style.setProperty(key, value);
    else if (key in node) node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children);
  return node;
}

export const $ = (id) => document.getElementById(id);

/** Busca um arquivo de `data/` e o entrega à parte da página que o usa. Se falhar, avisa na tela. */
export async function load(name, setup) {
  try {
    const response = await fetch(`data/${name}.json`);
    setup(await response.json());
  } catch (error) {
    $('aviso').textContent = 'Uma parte da página não carregou. Recarregue para tentar de novo.';
    throw error;
  }
}

/** Controle deslizante com nome e valor escritos. O valor não entra no nome lido pelo leitor de tela. */
export function slider(label, options) {
  return el('label', {}, el('span', {}, label), el('b', { 'aria-hidden': true }),
    el('input', { type: 'range', className: 'fill', ...options }));
}

/** Mostra o valor de um controle ao lado dele, na tinta que o preenche e para o leitor de tela. */
export function showValue(input, text) {
  input.previousElementSibling.textContent = text;
  input.style.setProperty('--ratio', (input.value - input.min) / (input.max - input.min));
  input.setAttribute('aria-valuetext', text);
}
