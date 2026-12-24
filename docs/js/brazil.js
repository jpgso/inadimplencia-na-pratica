// Três séries do Banco Central na mesma linha do tempo. Um mês em leitura vale para as três.

import { svg } from './columns.js';
import { $, el, load } from './dom.js';
import { decimal } from './format.js';
import { setupReceipts } from './receipts.js';

const FIRST = '2011-03'; // começo da série de inadimplência
const RULE = '2025-01';
const NAMES = ['delinquency', 'debt', 'debt_service'];
const STEP = { delinquency: 1, debt: 5, debt_service: 2 }; // distância entre as linhas de grade, em pontos
const number = decimal(2);
const longMonth = new Intl.DateTimeFormat('pt-BR', { month: 'long', year: 'numeric', timeZone: 'UTC' });
const written = (month) => longMonth.format(new Date(month));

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

const isForecast = (point) => point?.low !== undefined;

/** Uma série desenhada na largura que houver. Devolve a função que põe a mira em um mês. */
function chart(root, name, lines) {
  const width = root.clientWidth;
  const height = root.clientHeight;
  const [left, right, top, bottom] = [width < 500 ? 34 : 44, 14, 26, 26];
  const points = lines.map(({ values }) => values[name]);
  const all = points.flatMap((p) => (p ? [p.value, p.low ?? p.value, p.high ?? p.value] : []));
  const step = STEP[name];
  const low = Math.floor(Math.min(...all) / step) * step;
  const high = Math.ceil(Math.max(...all) / step) * step;
  const x = (i) => left + (i * (width - left - right)) / (lines.length - 1);
  const y = (value) => top + ((high - value) * (height - top - bottom)) / (high - low);
  const text = (content, attributes) => {
    svg('text', attributes, root).textContent = content;
  };
  root.replaceChildren();
  root.setAttribute('viewBox', `0 0 ${width} ${height}`);

  for (let value = low; value <= high; value += step) {
    svg('path', { class: 'grid', d: `M${left} ${y(value)}H${width - right}` }, root);
    text(`${value}%`, { class: 'scale', x: left - 8, y: y(value) + 4, 'text-anchor': 'end' });
  }
  const every = width < 500 ? 4 : width < 900 ? 2 : 1;
  lines.forEach(({ month }, i) => {
    const year = Number(month.slice(0, 4));
    if (month.endsWith('-01') && year % every === 0) {
      text(String(year), { class: 'scale', x: x(i), y: height - 6, 'text-anchor': 'middle' });
    }
  });

  const path = (items) => items.map(([i, value], n) => `${n ? 'L' : 'M'}${x(i).toFixed(1)} ${y(value).toFixed(1)}`).join('');
  const known = points.flatMap((p, i) => (p && !isForecast(p) ? [[i, p]] : []));
  const ahead = points.flatMap((p, i) => (isForecast(p) ? [[i, p]] : []));
  const [last, latest] = known.at(-1);
  if (ahead.length) {
    const upper = [[last, latest.value], ...ahead.map(([i, p]) => [i, p.high])];
    const lower = ahead.map(([i, p]) => [i, p.low]).reverse();
    svg('path', { class: 'range', d: `${path([...upper, ...lower])}Z` }, root);
    svg('path', { class: 'ahead', d: path([[last, latest.value], ...ahead.map(([i, p]) => [i, p.value])]) }, root);
  }
  if (name === 'delinquency') {
    const at = x(lines.findIndex(({ month }) => month === RULE));
    svg('path', { class: 'rule', d: `M${at} ${top}V${height - bottom}` }, root);
    text('Muda a regra contábil', { class: 'note', x: at - 8, y: top + 12, 'text-anchor': 'end' });
  }
  svg('path', { class: 'series', d: path(known.map(([i, p]) => [i, p.value])) }, root);
  svg('circle', { class: 'latest', cx: x(last), cy: y(latest.value), r: 5 }, root);

  const aim = svg('g', { class: 'aim', visibility: 'hidden' }, root);
  const line = svg('path', {}, aim);
  const dot = svg('circle', { r: 5 }, aim);
  return {
    aim(i) {
      const point = points[i];
      aim.setAttribute('visibility', i === undefined ? 'hidden' : 'visible');
      if (i === undefined) return;
      line.setAttribute('d', `M${x(i)} ${top}V${height - bottom}`);
      dot.setAttribute('visibility', point ? 'inherit' : 'hidden');
      if (point) {
        dot.setAttribute('cx', x(i));
        dot.setAttribute('cy', y(point.value));
      }
    },
    month: (clientX) => {
      const inside = clientX - root.getBoundingClientRect().left;
      const i = Math.round(((inside - left) * (lines.length - 1)) / (width - left - right));
      return Math.min(Math.max(i, 0), lines.length - 1);
    },
  };
}

function table(lines) {
  const cell = (point) => {
    if (!point) return '';
    return isForecast(point) ? `${number(point.value)} (${number(point.low)} a ${number(point.high)})` : number(point.value);
  };
  const head = ['Mês', 'Inadimplência (%)', 'Endividamento (%)', 'Renda comprometida (%)'];
  return el('table', { className: 'printout' },
    el('thead', {}, el('tr', {}, ...head.map((text) => el('th', { scope: 'col' }, text)))),
    el('tbody', {}, ...lines.toReversed().map(({ month, values }) =>
      el('tr', {}, el('th', { scope: 'row' }, written(month)),
        ...NAMES.map((name) => el('td', {}, cell(values[name])))))));
}

function setupCharts(data) {
  const lines = timeline(data);
  const slider = $('mes-lido');
  const roots = NAMES.map((name) => $(`g-${name}`));
  const latest = Object.fromEntries(NAMES.map((name) =>
    [name, lines.findLast(({ values }) => values[name] && !isForecast(values[name])).values[name]]));
  let charts = [];
  let reading;
  slider.max = lines.length - 1;
  slider.value = lines.findLastIndex(({ values }) => values.delinquency && !isForecast(values.delinquency));

  /** Mostra um mês nas três séries; sem mês, o último publicado de cada uma. */
  function show(i) {
    reading = i;
    const { month, values } = lines[i] ?? { values: latest };
    const text = month
      ? `${written(month)}${isForecast(values.delinquency) ? ', previsão' : ''}` : 'Último mês publicado';
    $('mes').textContent = text;
    slider.setAttribute('aria-valuetext', text);
    if (i !== undefined) slider.value = i;
    for (const name of NAMES) {
      $(`v-${name}`).textContent = values[name] ? `${number(values[name].value)}%` : 'sem dado';
    }
    charts.forEach((each) => each.aim(i));
  }

  const draw = () => {
    charts = roots.map((root, i) => chart(root, NAMES[i], lines));
    show(reading);
  };
  new ResizeObserver(draw).observe(roots[0]);
  roots.forEach((root, i) => {
    const point = (event) => show(charts[i].month(event.clientX));
    root.addEventListener('pointermove', point);
    root.addEventListener('pointerdown', point);
    root.addEventListener('pointerleave', (event) => event.pointerType === 'mouse' && show());
  });
  slider.addEventListener('input', () => show(Number(slider.value)));
  $('meses').addEventListener('toggle', () => $('meses').append(table(lines)), { once: true });
}

load('brazil', setupCharts);
load('receipts', setupReceipts);
