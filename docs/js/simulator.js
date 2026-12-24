// O carnê: a pessoa muda o limite e os seis meses, e o modelo responde na hora.

import { $, el, showValue, slider } from './dom.js';
import { decimal, int, money, percent } from './format.js';
import { TOP, describe } from './game.js';
import { cardPoints, explain, loadModel, statement, toFeatures } from './model.js';

const MONTHS = ['setembro', 'agosto', 'julho', 'junho', 'maio', 'abril'];
const LINES = {
  september: 'Situação em setembro',
  delays: 'Histórico de atrasos',
  usage: 'Uso do limite',
  payments: 'Pagamentos',
  limit: 'Tamanho do limite',
};
const QUESTIONS = {
  status_0: 'Como estava setembro?',
  late_months: 'Quantos meses com atraso?',
  credit_limit: 'Qual é o limite, em mil NT$?',
  paid_share_2: 'Quanto do limite pagou em julho?',
  paid_share_3: 'Quanto do limite pagou em junho?',
};
// Setembro primeiro, como no modelo. Faturas e pagamentos em milhares.
const PRESETS = {
  full: [200, [-1, -1, -1, -1, -1, -1], [18, 15, 22, 17, 14, 19], [15, 22, 17, 14, 19, 16]],
  revolving: [50, [0, 0, 0, 0, 0, 0], [47, 46, 46, 44, 43, 41], [2, 2, 2, 2, 2, 2]],
  slipping: [80, [2, 2, 0, 0, 0, 0], [62, 60, 57, 50, 46, 40], [0, 0, 3, 3, 2, 2]],
  late: [30, [3, 2, 2, 2, 2, 2], [30, 29, 29, 28, 27, 27], [0, 1, 0, 1, 0, 1]],
};
const points = decimal(1);

function coupon(month, i) {
  const options = [-2, -1, 0, 1, 2, 3, 4].map((status) =>
    el('option', { value: status }, status === 4 ? 'atraso de 4 meses ou mais' : describe(status)),
  );
  return el('fieldset', { className: 'coupon' },
    el('legend', {}, month),
    el('label', { className: 'situation' }, el('span', {}, 'Situação'), el('select', { name: `status-${i}` }, ...options)),
    el('div', { className: 'meters' },
      slider('Fatura', { name: `bill-${i}`, min: 0, step: 1000 }),
      slider('Pagou', { name: `paid-${i}`, min: 0, step: 1000, className: 'fill paid' })),
  );
}

/** O texto da faixa de uma pergunta da ficha: "até 20", "mais de 12%". */
function bandText(name, bands, i) {
  if (name === 'status_0') return ['sem uso', 'pagou tudo ou parte', 'atraso de 1 mês', '2 meses ou mais'][i];
  const share = name.startsWith('paid');
  const show = (value) => (share ? percent(value) : int(name === 'credit_limit' ? value / 1000 : value));
  const { up_to: top } = bands[i];
  if (top === 0) return share ? 'nada' : 'nenhum';
  if (top === null) return `mais de ${show(bands[i - 1].up_to)}`;
  return name === 'late_months' ? show(top) : `até ${show(top)}`;
}

function drawStatement({ opening, lines, closing }) {
  const entry = (label, from, to, change) =>
    el('tr', {}, el('th', { scope: 'row' }, label),
      el('td', { className: 'flow' }, el('span', {
        className: to < from ? 'down' : '', '--from': Math.min(from, to), '--size': Math.abs(to - from),
      })),
      el('td', {}, change),
      el('td', {}, percent(to)));
  let balance = opening;
  const rows = lines.map(({ name, change, balance: after }) => {
    const row = entry(LINES[name], balance, after, `${change < 0 ? '−' : '+'} ${points(Math.abs(100 * change))}`);
    balance = after;
    return row;
  });
  $('extrato').tBodies[0].replaceChildren(entry('Ponto de partida', 0, opening, ''), ...rows);
  $('extrato-total').textContent = percent(closing);
}

function drawCard({ variables }, sheet) {
  const questions = variables.map(({ name, bands }, v) =>
    el('tr', {}, el('th', { scope: 'row' }, QUESTIONS[name]),
      el('td', { className: 'bands' }, ...bands.map((band, i) => {
        const chosen = band === sheet.bands[v];
        return el('span', { className: chosen ? 'chosen' : '' },
          el('span', {}, bandText(name, bands, i)), el('b', {}, String(band.points)));
      })),
      el('td', {}, String(sheet.bands[v].points))));
  $('ficha').tBodies[0].replaceChildren(...questions);
  $('ficha-total').textContent = String(sheet.total);
  $('ficha-nota').textContent =
    `Para ${sheet.total} pontos, a ficha dá ${percent(sheet.chance)} de chance de não pagar.`;
}

export function setupSimulator({ trees, groups, card, similar, alert_from: alertFrom }) {
  const model = loadModel(trees);
  const form = $('carne');
  form.append(
    slider('Limite do cartão', { name: 'limit', min: 10000, max: 500000, step: 10000 }),
    el('div', { className: 'coupons' }, ...MONTHS.map(coupon).toReversed()),
  );
  form.firstChild.className = 'limit';
  $('vivo-pontos').append(...Array.from({ length: 100 }, () => el('i')));
  const field = form.elements;

  function answer() {
    const limit = Number(field.limit.value);
    showValue(field.limit, money(limit));
    for (const input of form.querySelectorAll('.coupon .fill')) {
      input.max = limit * TOP;
      showValue(input, int(input.value));
    }
    const months = MONTHS.map((_, i) => ({
      status: Number(field[`status-${i}`].value),
      bill: Number(field[`bill-${i}`].value),
      paid: Number(field[`paid-${i}`].value),
    }));
    const row = toFeatures({ limit, months });
    const result = statement(explain(model, row), groups);
    drawStatement(result);
    drawCard(card, cardPoints(card, row));

    const distance = (group) => Math.abs(group.chance - result.closing);
    const nearest = similar.reduce((a, b) => (distance(b) < distance(a) ? b : a));
    $('extrato-nota').textContent =
      `Entre os 1.000 clientes reais com a chance mais parecida, ${int(100 * nearest.defaulted)} em cada 100 não pagaram.`;
    $('vivo-chance').textContent = percent(result.closing);
    $('vivo-alerta').textContent =
      result.closing >= alertFrom ? 'Entraria nos 20% alertados.' : 'Ficaria fora dos 20% alertados.';
    const unpaid = Math.round(100 * result.closing);
    [...$('vivo-pontos').children].forEach((dot, i) => dot.classList.toggle('red', i < unpaid));
  }

  function fill([limit, status, bill, paid]) {
    field.limit.value = limit * 1000;
    MONTHS.forEach((_, i) => {
      for (const [name, values] of Object.entries({ bill, paid })) {
        const input = field[`${name}-${i}`];
        input.max = limit * 1000 * TOP;
        input.value = values[i] * 1000;
      }
      field[`status-${i}`].value = status[i];
    });
    answer();
  }

  const presets = document.querySelectorAll('[data-preset]');
  const press = (chosen) =>
    presets.forEach((button) => button.setAttribute('aria-pressed', button === chosen));
  presets.forEach((button) =>
    button.addEventListener('click', () => {
      press(button);
      fill(PRESETS[button.dataset.preset]);
    }),
  );
  form.addEventListener('input', () => {
    press();
    answer();
  });
  fill(PRESETS.slipping);
}
