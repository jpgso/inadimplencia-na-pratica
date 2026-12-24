// Os primeiros da fila, dez por vez, com o que aconteceu com cada um.

import { $, el } from './dom.js';
import { int, percent } from './format.js';

const REASONS = {
  september: 'setembro',
  delays: 'outros atrasos',
  usage: 'uso do limite',
  payments: 'pagamentos',
  limit: 'limite',
};
const STEP = 10;

export function setupWorklist({ orders, clients }) {
  const form = $('lista-ordem');
  const more = $('lista-mais');
  let shown = STEP;

  function draw() {
    const order = orders[form.elements['list-order'].value];
    const rows = order.slice(0, shown).map((number, i) => {
      const client = clients[number];
      const cells = [
        int(client.limit),
        int(client.bill),
        client.late_months,
        percent(client.chance),
        percent(client.debt),
        client.reasons.map((reason) => REASONS[reason]).join(' e '),
        el('span', { className: client.defaulted ? 'stamp unpaid' : 'stamp settled' },
          client.defaulted ? 'Não pagou' : 'Pagou'),
      ];
      return el('tr', {}, el('th', { scope: 'row' }, `${i + 1}º`), ...cells.map((c) => el('td', {}, c)));
    });
    $('lista-tabela').tBodies[0].replaceChildren(...rows);
    more.hidden = shown >= order.length;
  }

  more.addEventListener('click', () => {
    shown += STEP;
    draw();
  });
  form.addEventListener('change', draw);
  draw();
}
