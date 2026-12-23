// Comprovante: de que arquivo e de que código saiu cada número do texto.

import { $, el } from './dom.js';
import { decimal, int } from './format.js';

const REPOSITORY = 'https://github.com/jpgso/inadimplencia-na-pratica/blob';
const show = (value) => (Number.isInteger(value) ? int(value) : decimal(4)(value));

export function setupReceipts(receipts) {
  const slip = $('comprovante');
  const line = (label, ...value) => el('div', {}, el('dt', {}, label), el('dd', {}, ...value));
  const link = (path, version = 'main') => el('a', { href: `${REPOSITORY}/${version}/${path}` }, path);

  for (const number of document.querySelectorAll('p [data-ref], li [data-ref]')) {
    const { value, interval, file, code, version } = receipts[number.dataset.ref];
    const [, ...path] = number.dataset.ref.split('.');
    const button = el('button',
      { type: 'button', className: 'receipt-link', popoverTargetElement: slip, 'aria-haspopup': 'dialog' },
      ...number.childNodes);
    button.addEventListener('click', () => {
      slip.replaceChildren(
        el('h2', {}, 'Comprovante'),
        el('dl', {},
          line('Valor sem arredondar', show(value)),
          ...(interval ? [line('Intervalo de 95%', `${show(interval[0])} a ${show(interval[1])}`)] : []),
          line('Resultado', link(file)),
          line('Campo', path.join(', ')),
          line('Código', link(code, version), version === 'main' ? '' : `, na versão ${version}`)),
      );
      // Sai para o lado da tela que tem mais espaço, sem cobrir o número.
      const { left, top, bottom } = button.getBoundingClientRect();
      const below = innerHeight - bottom;
      slip.style.setProperty('--left', `${left}px`);
      slip.style.setProperty('--top', top > below ? 'auto' : `${bottom}px`);
      slip.style.setProperty('--bottom', top > below ? `${innerHeight - top}px` : 'auto');
      slip.style.setProperty('--room', `${Math.max(top, below)}px`);
    });
    number.replaceChildren(button);
    // A pontuação vai junto, para não sobrar um ponto sozinho no começo da linha seguinte.
    const next = number.nextSibling;
    const [mark] = /^[.,;:)%]*/.exec(next?.data ?? '');
    if (mark) {
      number.append(mark);
      next.data = next.data.slice(mark.length);
    }
  }
}
