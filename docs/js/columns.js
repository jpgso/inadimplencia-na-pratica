// Colunas de vermelho sobre azul: a mesma leitura da multidão, em tamanho pequeno.

const SVG = 'http://www.w3.org/2000/svg';

export function svg(name, attributes, parent) {
  const element = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  parent?.append(element);
  return element;
}

/** Soma grupos vizinhos da fila. */
export function merge(values, factor) {
  return Array.from({ length: values.length / factor }, (_, i) =>
    values.slice(i * factor, (i + 1) * factor).reduce((a, b) => a + b, 0),
  );
}

/** Uma coluna por grupo da fila, com a parte que não pagou embaixo. As primeiras `alerted` ficam vivas. */
export function columns(container, shares, alerted, label) {
  const root = svg('svg', {
    viewBox: `0 0 ${shares.length} 1`, preserveAspectRatio: 'none', role: 'img', 'aria-label': label,
  });
  shares.forEach((part, x) => {
    const pale = x < alerted ? '' : ' pale';
    svg('rect', { class: `blue${pale}`, x: x + 0.06, width: 0.88, height: 1 - part }, root);
    svg('rect', { class: `red${pale}`, x: x + 0.06, y: 1 - part, width: 0.88, height: part }, root);
  });
  container.replaceChildren(root);
}
