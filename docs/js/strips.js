// Tabelas que viram desenho. Os números ficam no HTML; aqui eles só ganham forma.

import { el } from './dom.js';
import { decimal } from './format.js';

const read = (cell) => Number(cell.textContent.replace('%', '').replace(',', '.'));

/** Tira de traços ao lado do número; o marca-texto cobre a parte que ele conta. */
export function strips(table, columns) {
  for (const row of table.tBodies[0].rows) {
    for (const column of columns) {
      const cell = row.cells[column];
      const share = `${read(cell)}%`;
      cell.replaceChildren(
        el('span', { className: 'value' }, ...cell.childNodes),
        el('span', { className: 'strip', '--share': share, 'aria-hidden': true }),
      );
    }
  }
}

/** Régua de 50 a 100 pares certos em 100, com um ponto e o intervalo de cada modelo. */
export function ruler(container, table) {
  const pairs = decimal(1);
  const place = (auc) => `${(auc - 0.5) * 200}%`;
  const marks = [50, 60, 70, 80, 90, 100].map((mark) =>
    el('span', { '--at': place(mark / 100) }, String(mark)),
  );
  const rows = [...table.tBodies[0].rows].map((row) => {
    const [name, value, low, high] = [...row.cells];
    const track = el('span', { className: 'ruler-track' });
    if (low.textContent) {
      const width = `${(read(high) - read(low)) * 200}%`;
      track.append(el('span', { className: 'ruler-range', '--at': place(read(low)), '--width': width }));
    }
    track.append(
      el('span', { className: 'ruler-dot', '--at': place(read(value)) }),
      el('span', { className: 'ruler-value', '--at': place(read(high) || read(value)) }, pairs(100 * read(value))),
    );
    return el('div', { className: row.className ? `ruler-row ${row.className}` : 'ruler-row' },
      el('span', { className: 'ruler-name' }, name.textContent), track);
  });
  container.append(el('div', { className: 'ruler-scale' }, ...marks), ...rows);
}
