// A fila de clientes no topo da página: ordem, corte e o que o corte alcança.

import { columns, merge } from './columns.js';
import { crowd, fit, share } from './crowd.js';
import { $ } from './dom.js';
import { int, percent } from './format.js';

const NAMES = {
  random: 'por sorteio',
  rule: 'pelo maior atraso em setembro',
  chance: 'pela chance do modelo',
  expected: 'pela chance vezes a fatura',
};
const sum = (values) => values.reduce((a, b) => a + b, 0);

export function setupQueue(data) {
  const controls = $('controles');
  const cut = $('corte');
  const canvas = $('pontos');
  const narrow = matchMedia('(max-width: 40rem)');
  const still = matchMedia('(prefers-reduced-motion: reduce)');
  const picture = crowd(canvas);
  const orders = Object.keys(data.orders);
  let count; // colunas do desenho: 60, ou 30 no celular
  let opening;

  const factor = () => data.orders.random.defaulters.length / count;
  const edge = (i) => Math.round((data.clients * i) / count);
  const chosen = () => Object.fromEntries(new FormData(controls));
  const totals = (order, what) => merge(data.orders[order][what], factor());
  const coins = (order) => share(data.defaulters, totals(order, 'unpaid'));

  function draw(animate, { order, ink } = chosen(), mixed = false) {
    const people = Array.from({ length: count }, (_, i) => edge(i + 1) - edge(i));
    const money = ink === 'unpaid';
    const red = money ? coins(order) : totals(order, 'defaulters');
    picture.arrange({
      red,
      blue: people.map((n, i) => (money ? 0 : n - red[i])),
      most: Math.max(...(money ? orders.flatMap(coins) : people)),
      mixed,
    }, animate);
    // São tantos pontos quantos clientes não pagaram: cada um vale a dívida média deles.
    const each = int(data.unpaid / data.defaulters / 1000);
    $('fila-legenda').textContent = money
      ? `Cada ponto agora é NT$ ${each} mil sem pagar.`
      : `Vermelho não pagou, azul pagou. Cada coluna reúne cerca de ${int(Math.round(data.clients / count / 10) * 10)} clientes.`;
  }

  function read() {
    const { order } = chosen();
    const until = Math.max(1, cut.value);
    cut.value = until;
    const alerts = edge(until);
    const reached = sum(data.orders[order].defaulters.slice(0, until * factor()));
    const money = sum(data.orders[order].unpaid.slice(0, until * factor())) / data.unpaid;
    picture.mark(until);
    $('l-alertas').textContent = int(alerts);
    $('l-precisao').textContent = int((100 * reached) / alerts);
    $('l-pessoas').textContent = percent(reached / data.defaulters);
    $('l-dinheiro').textContent = percent(money);
    $('l-errados').textContent = int(alerts - reached);
    $('corte-posicao').textContent = `${int(alerts)}º`;
    $('corte-posicao').style.left = `clamp(${narrow.matches ? 4 : 8}rem, ${(100 * until) / count}%, 100% - 8rem)`;
    cut.setAttribute(
      'aria-valuetext',
      `${percent(until / count)} da carteira: ${percent(reached / data.defaulters)} dos inadimplentes e ${percent(money)} do dinheiro`,
    );
    canvas.setAttribute(
      'aria-label',
      `Um ponto por cliente, em fila ${NAMES[order]}. Os primeiros ${percent(until / count)} reúnem ${percent(reached / data.defaulters)} de quem não pagou.`,
    );
  }

  function build() {
    const wanted = narrow.matches ? 30 : 60;
    const part = count ? cut.value / count : 0.2;
    // A altura é a que os pontos ocupam, sem sobra em cima.
    const most = Math.ceil(data.clients / wanted);
    const column = canvas.clientWidth / wanted;
    const across = fit(most, column, Math.min(Math.max(innerHeight * 0.42, 260), 440));
    canvas.parentElement.style.height = `${Math.ceil((Math.ceil(most / across) * column) / across)}px`;
    if (!picture.resize(wanted)) return;
    count = wanted;
    cut.max = count;
    cut.value = Math.round(part * count);
    read();
    draw(false);
  }

  /** Ao abrir, os clientes estão misturados, como o banco os vê. Depois o modelo forma a fila. */
  function open() {
    if (still.matches || document.hidden) return;
    draw(false, { order: 'random', ink: 'defaulters' }, true);
    opening = setTimeout(() => draw(true), 1100);
  }

  build();
  open();
  new ResizeObserver(() => {
    if (canvas.clientWidth) build();
  }).observe(canvas);
  cut.addEventListener('input', () => {
    read();
    picture.paint();
  });
  controls.addEventListener('change', (event) => {
    clearTimeout(opening);
    const before = event.target.name === 'ink' ? undefined : controls.elements.ink.value;
    // Vezes a fatura, a fila junta dinheiro: os pontos passam a contar dinheiro junto.
    if (event.target.name === 'order') {
      controls.elements.ink.value = event.target.value === 'expected' ? 'unpaid' : 'defaulters';
    }
    read();
    draw(before === controls.elements.ink.value && !still.matches);
  });
}

/** A mesma carteira em duas filas, com e sem o comportamento (H2). */
export function setupTwins({ by_information: rates, clients }) {
  for (const [id, name] of [['so-cadastro', 'cadastral'], ['com-comportamento', 'completo']]) {
    const counts = merge(rates[name], 2);
    const alerted = counts.length / 5;
    const reached = percent(sum(counts.slice(0, alerted)) / sum(counts));
    const text = `Os primeiros 20% reúnem ${reached} de quem não pagou.`;
    columns($(id), counts.map((n) => (n * counts.length) / clients), alerted, text);
    $(`${id}-texto`).textContent = text;
  }
}
