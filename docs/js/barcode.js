// O código de barras: cada barra é um grupo de clientes e a largura preta é a parte que não pagou.
// Mudar a ordem da fila muda a posição da tinta, nunca a quantidade.

const SVG = 'http://www.w3.org/2000/svg';

export function svg(name, attributes, parent) {
  const element = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  parent?.append(element);
  return element;
}

/** Soma barras vizinhas: no celular, a tela só comporta metade delas. */
export function merge(values, factor) {
  return Array.from({ length: values.length / factor }, (_, i) =>
    values.slice(i * factor, (i + 1) * factor).reduce((a, b) => a + b, 0),
  );
}

export function barcode(container, count, label) {
  const root = svg('svg', {
    viewBox: `0 0 ${count} 1`,
    preserveAspectRatio: 'none',
    role: 'img',
    'aria-label': label,
  });
  const alerted = svg('rect', { class: 'alerted', width: 0, height: 1 }, root);
  const bars = Array.from({ length: count }, (_, i) =>
    svg('rect', { x: i, width: 1, height: 1 }, root),
  );
  container.replaceChildren(root);
  return {
    root,
    /** Larguras de 0 a 1 e, se a tinta conta dinheiro, alturas de 0 a 1. */
    draw(widths, heights) {
      bars.forEach((bar, i) => {
        bar.style.transform = `scale(${widths[i]}, ${heights?.[i] ?? 1})`;
      });
    },
    mark(until) {
      alerted.setAttribute('width', until);
    },
    /** Quanto cada barra espera antes de se mexer, em milissegundos. */
    stagger(total) {
      bars.forEach((bar, i) => {
        bar.style.transitionDelay = `${(total * i) / count}ms`;
      });
    },
  };
}
