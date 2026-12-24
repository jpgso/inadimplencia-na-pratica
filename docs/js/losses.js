// A conta das perdas, com as premissas de quem usa a página.

import { $, el, showValue, slider } from './dom.js';
import { decimal, int, millions, money, percent } from './format.js';

/** O que acontece com um grupo que para de pagar: valores somados, na moeda da base. */
export function losses({ clients, bill, free_limit: free }, { rate, months, recovery, draw }) {
  const exposure = bill + draw * free;
  const interest = exposure * ((1 + rate) ** (months / 12) - 1);
  const recovered = exposure * recovery;
  return { clients, exposure, interest, recovered, lost: exposure - recovered, credit: free * (1 - draw) };
}

const share = { min: 0, max: 1, step: 0.05 };
const PREMISES = [
  ['Juros ao ano', { name: 'rate', ...share, value: 0.2 }],
  ['Meses até o acordo', { name: 'months', min: 0, max: 24, value: 6 }],
  ['Dívida que o banco recupera', { name: 'recovery', ...share, value: 0.25 }],
  ['Limite livre gasto antes de parar de pagar', { name: 'draw', ...share, value: 0 }],
];
const inMonths = (n) => `${n} ${n === 1 ? 'mês' : 'meses'}`;

export function setupLosses({ portfolio, expected, observed }) {
  const form = $('premissas');
  form.append(...PREMISES.map(([label, options]) => slider(label, options)));
  const fields = (list, rows) =>
    list.replaceChildren(
      ...rows.map(([label, value]) => el('div', {}, el('dt', {}, label), el('dd', {}, value))),
    );

  /** Uma barra em duas partes, com o nome de cada uma embaixo. */
  const split = (bar, parts) => {
    const total = parts.reduce((sum, [, value]) => sum + value, 0);
    bar.replaceChildren(...parts.map(([label, value, color]) =>
      el('span', { '--part': total ? value / total : 0 }, el('i', { className: color }), label)));
  };

  function update() {
    const premises = {};
    for (const input of form.querySelectorAll('input')) {
      premises[input.name] = Number(input.value);
      showValue(input, (input.name === 'months' ? inMonths : percent)(Number(input.value)));
    }
    const forecast = losses(expected, premises);
    const actual = losses(observed, premises);
    const each = (value) => money(Math.round(value / actual.clients / 100) * 100);
    fields($('via-familia'), [
      ['Fatura em aberto', each(actual.exposure)],
      ['Juros até o acordo', each(actual.interest)],
      ['Dívida no fim', each(actual.exposure + actual.interest)],
      ['Limite que deixa de ter', each(actual.credit)],
    ]);
    fields($('via-banco'), [
      ['Para de voltar', millions(forecast.exposure)],
      ['Recupera depois', millions(forecast.recovered)],
      ['Perda esperada', millions(forecast.lost)],
      ['Perda sobre a carteira', `${decimal(1)((100 * forecast.lost) / portfolio.bill)}%`],
    ]);
    split($('barra-familia'), [['Fatura', actual.exposure, 'red'], ['Juros', actual.interest, 'ink']]);
    split($('barra-banco'), [['Perda', forecast.lost, 'red'], ['Recupera', forecast.recovered, 'blue']]);
    const gap = forecast.exposure / actual.exposure - 1;
    $('perdas-conferencia').textContent =
      `Conferência: o modelo previa ${int(expected.clients)} clientes sem pagar e ${millions(forecast.exposure, 1)} parados. ` +
      `Foram ${int(observed.clients)} clientes e ${millions(actual.exposure, 1)}, uma diferença de ${decimal(1)(Math.abs(100 * gap))}% no valor. ` +
      'As quatro premissas não têm como ser conferidas com esta base.';
  }
  form.addEventListener('input', update);
  update();
}
