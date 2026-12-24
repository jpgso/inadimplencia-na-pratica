// "Qual dos dois não pagou?": a AUC explicada como ela é, um par de clientes por vez.

import { $, el } from './dom.js';
import { money, percent, thousands } from './format.js';

const MONTHS = ['abr', 'mai', 'jun', 'jul', 'ago', 'set'];
export const TOP = 1.2; // as barras vão até 120% do limite

export function describe(status) {
  if (status === -2) return 'sem uso';
  if (status === -1) return 'pagou tudo';
  if (status === 0) return 'pagou parte';
  return status === 1 ? 'atraso de 1 mês' : `atraso de ${status} meses`;
}

function client({ limit, months }, letter) {
  const shown = months.toReversed();
  const row = (label, cells) =>
    el('tr', {}, el('th', { scope: 'row' }, label), ...cells.map((cell) => el('td', {}, cell)));
  const meter = (value, className) =>
    el('span', { className, '--ratio': Math.min(Math.max(value / limit / TOP, 0), 1) });
  const chart = row('', shown.map(({ bill, paid }) =>
    el('span', { className: 'meters' }, meter(bill, 'meter'), meter(paid, 'meter paid'))));
  chart.setAttribute('aria-hidden', 'true');
  const situation = row('Situação', shown.map(({ status }) => describe(status)));
  shown.forEach(({ status }, i) => situation.cells[i + 1].classList.toggle('late', status > 0));
  return el('div', { className: 'player' },
    el('h3', {}, `Cliente ${letter}`),
    el('p', {}, `Limite de ${money(limit)}. Valores do quadro em milhares.`),
    el('table', { className: 'months' },
      el('thead', {}, el('tr', {}, el('td'), ...MONTHS.map((m) => el('th', { scope: 'col' }, m)))),
      el('tbody', {}, chart, situation,
        row('Fatura', shown.map(({ bill }) => thousands(bill))),
        row('Pagou', shown.map(({ paid }) => thousands(paid)))),
    ),
    el('div', { className: 'outcome' },
      el('button', { type: 'button', className: 'button' }, `O cliente ${letter} não pagou`)),
  );
}

function verdict(you, model) {
  if (you && model) return 'Você acertou, e o modelo também.';
  if (you) return 'Você acertou. O modelo errou.';
  return model ? 'Você errou. O modelo acertou.' : 'Você errou, e o modelo também.';
}

export function setupGame(pairs) {
  const score = { you: 0, model: 0, played: 0 };
  const next = $('proximo-par');

  function show() {
    const { clients, defaulter } = pairs[score.played % pairs.length];
    const players = clients.map((data, i) => client(data, 'AB'[i]));
    const model = clients[0].chance > clients[1].chance ? 0 : 1;
    const answer = (picked) => {
      score.played += 1;
      score.you += picked === defaulter;
      score.model += model === defaulter;
      players.forEach((player, i) => {
        player.querySelector('.outcome').replaceChildren(
          el('span', { className: i === defaulter ? 'stamp unpaid' : 'stamp settled' },
            i === defaulter ? 'Não pagou' : 'Pagou'),
          el('span', {}, `Chance dada pelo modelo: ${percent(clients[i].chance)}`),
        );
      });
      $('veredito').textContent = verdict(picked === defaulter, model === defaulter);
      $('placar-voce').textContent = `${score.you} de ${score.played}`;
      $('placar-modelo').textContent = `${score.model} de ${score.played}`;
      next.hidden = false;
      next.focus({ preventScroll: true });
    };
    players.forEach((player, i) =>
      player.querySelector('button').addEventListener('click', () => answer(i)),
    );
    $('par').replaceChildren(...players);
    $('veredito').textContent = '';
    next.hidden = true;
  }
  next.addEventListener('click', () => {
    show();
    $('par').querySelector('button').focus({ preventScroll: true });
  });
  show();
}
