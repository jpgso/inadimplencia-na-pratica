// Tabelas que viram desenho. Os números ficam no HTML; aqui eles só ganham forma.

import { el } from './dom.js';
import { decimal } from './format.js';

const read = (cell) => Number(cell.textContent.replace('%', '').replace(',', '.'));

/** Barra ao lado do número, de zero até `top`. */
export function bars(table, columns, top, color) {
  for (const row of table.tBodies[0].rows) {
    for (const column of columns) {
      const cell = row.cells[column];
      const share = `${(100 * read(cell)) / top}%`;
      cell.replaceChildren(
        el('span', { className: 'value' }, ...cell.childNodes),
        el('span', { className: `bar ${color}`, '--share': share, 'aria-hidden': true }),
      );
    }
  }
}

/** Pessoas na horizontal, dinheiro na vertical. As setas são a mesma fila, multiplicada pela fatura. */
export function plane(container, table, links) {
  const [WIDE, HIGH] = [60, 90];
  const points = [...table.tBodies[0].rows].map((row) => ({
    name: row.cells[0].textContent, people: read(row.cells[1]), money: read(row.cells[2]),
    side: row.dataset.side, model: 'model' in row.dataset,
  }));
  const at = ({ people, money }) => ({ '--x': people / WIDE, '--y': money / HIGH });
  const ticks = [20, 40, 60].map((n) => el('span', { className: 'tick-x', '--x': n / WIDE }, `${n}%`));
  const steps = [20, 40, 60, 80].map((n) => el('span', { className: 'tick-y', '--y': n / HIGH }, `${n}%`));
  const arrows = links.map(([from, to]) => {
    const [a, b] = [points[from], points[to]];
    return el('span', { className: 'link', ...at(b),
      '--dx': (a.people - b.people) / WIDE, '--dy': (a.money - b.money) / HIGH });
  });
  container.append(...steps, ...ticks,
    el('span', { className: 'axis-x' }, 'Inadimplentes alcançados'),
    el('span', { className: 'axis-y' }, 'Dinheiro alcançado'),
    ...arrows,
    ...points.map((point) => el('span', { className: `spot ${point.side}${point.model ? ' model' : ''}`, ...at(point) },
      el('b', {}, point.name))));
}

/** Régua de pares certos em 100, com um ponto e o intervalo de cada modelo. */
export function ruler(container, table) {
  const [START, END] = [65, 82];
  const pairs = decimal(1);
  const place = (auc) => `${((100 * auc - START) / (END - START)) * 100}%`;
  const marks = [65, 70, 75, 80].map((mark) =>
    el('span', { '--at': place(mark / 100) }, String(mark)),
  );
  const rows = [...table.tBodies[0].rows].map((row) => {
    const [name, value, low, high] = [...row.cells];
    const track = el('span', { className: 'ruler-track' },
      ...marks.map((mark) => el('i', { '--at': mark.style.getPropertyValue('--at') })));
    if (low.textContent) {
      const width = `${((read(high) - read(low)) * 10000) / (END - START)}%`;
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
