// A bobina: três séries do Banco Central, uma linha impressa por mês, com o ano descendo a página.

import { svg } from './barcode.js';
import { $, el, load } from './dom.js';
import { decimal } from './format.js';
import { setupReceipts } from './receipts.js';

const FIRST = '2011-03'; // começo da série de inadimplência
const RULE = '2025-01';
const TOPS = { delinquency: 8, debt: 60, debt_service: 35 }; // fim da escala de cada coluna, em %
const number = decimal(2);
const longMonth = new Intl.DateTimeFormat('pt-BR', { month: 'long', year: 'numeric', timeZone: 'UTC' });

/** "2011-03" somado de um número de meses. */
function shift(month, steps) {
  const [year, index] = month.split('-').map(Number);
  return new Date(Date.UTC(year, index - 1 + steps, 1)).toISOString().slice(0, 7);
}

/** Uma linha por mês, do primeiro publicado ao último previsto. */
function timeline({ first_month: first, series, forecast }) {
  const lines = new Map();
  const line = (month) => {
    if (!lines.has(month)) lines.set(month, { month, values: {} });
    return lines.get(month).values;
  };
  for (const [name, values] of Object.entries(series)) {
    values.forEach((value, i) => {
      const month = shift(first, i);
      if (month >= FIRST && value !== null) line(month)[name] = { value };
    });
  }
  for (const [name, { months, value, low, high }] of Object.entries(forecast)) {
    months.forEach((month, i) => {
      line(month)[name] = { value: value[i], low: low[i], high: high[i] };
    });
  }
  return [...lines.values()].sort((a, b) => a.month.localeCompare(b.month));
}

function column(name, lines) {
  const width = TOPS[name];
  const root = svg('svg', { viewBox: `0 0 ${width} ${lines.length}`, preserveAspectRatio: 'none' });
  lines.forEach(({ values }, y) => {
    const point = values[name];
    if (!point) return;
    const forecast = point.low !== undefined;
    svg('rect', { class: forecast ? 'forecast' : '', y: y + 0.2, width: point.value, height: 0.6 }, root);
    if (forecast) {
      svg('rect', { class: 'whisker', x: point.low, y: y + 0.35, width: point.high - point.low, height: 0.3 }, root);
    }
  });
  return root;
}

function table(lines) {
  const cell = (point) => {
    if (!point) return '';
    return point.low === undefined ? number(point.value)
      : `${number(point.value)} (${number(point.low)} a ${number(point.high)})`;
  };
  const head = ['Mês', 'Inadimplência (%)', 'Endividamento (%)', 'Renda comprometida (%)'];
  return el('table', { className: 'printout' },
    el('thead', {}, el('tr', {}, ...head.map((text) => el('th', { scope: 'col' }, text)))),
    el('tbody', {}, ...lines.toReversed().map(({ month, values }) =>
      el('tr', {}, el('th', { scope: 'row' }, longMonth.format(new Date(month))),
        ...Object.keys(TOPS).map((name) => el('td', {}, cell(values[name])))))));
}

function setupRoll(data) {
  const lines = timeline(data);
  const paper = $('papel');
  const published = (line, name) => line.values[name] && line.values[name].low === undefined;
  const names = Object.keys(TOPS);
  const latest = Object.fromEntries(
    names.map((name) => [name, lines.findLast((line) => published(line, name)).values[name]]),
  );
  paper.style.setProperty('--lines', lines.length);
  paper.append(...names.map((name) => column(name, lines)));
  paper.querySelector('.years').append(
    ...lines.flatMap(({ month }, y) =>
      month.endsWith('-01') ? [el('span', { '--at': y }, month.slice(0, 4))] : []),
  );
  paper.append(el('p', { className: 'rule', '--at': lines.findIndex(({ month }) => month === RULE) },
    'Muda a regra contábil'));

  /** Põe no cabeçalho o mês em leitura; fora da bobina, o último valor publicado de cada série. */
  function show(y) {
    const { month, values } = lines[y] ?? { values: latest };
    const forecast = values.delinquency.low !== undefined;
    $('linha').hidden = !month;
    $('linha').style.setProperty('--at', y ?? 0);
    $('mes').textContent = month
      ? `${longMonth.format(new Date(month))}${forecast ? ', previsão' : ''}` : 'Último mês publicado';
    for (const name of names) {
      $(`v-${name}`).textContent = values[name] ? `${number(values[name].value)}%` : '−';
    }
  }

  const at = (clientY) => {
    const { top, height } = paper.getBoundingClientRect();
    const y = Math.floor(((clientY - top) / height) * lines.length);
    return y < 0 ? undefined : Math.min(y, lines.length - 1);
  };
  addEventListener('scroll', () => show(scrollY < 8 ? undefined : at(innerHeight * 0.6)), { passive: true });
  paper.addEventListener('pointermove', (event) => {
    if (event.pointerType === 'mouse') show(at(event.clientY));
  });
  show();

  $('meses').addEventListener('toggle', () => $('meses').append(table(lines)), { once: true });
}

load('brazil', setupRoll);
load('receipts', setupReceipts);
