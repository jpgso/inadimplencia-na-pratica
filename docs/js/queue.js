// A fila de clientes no topo da página: ordem, corte e o que o corte alcança.

import { barcode, merge } from './barcode.js';
import { $ } from './dom.js';
import { int, percent } from './format.js';

const NAMES = {
  random: 'por sorteio',
  rule: 'pelo maior atraso em setembro',
  chance: 'pela chance do modelo',
  expected: 'pela chance vezes a fatura',
};
const SCAN = 1500;

export function setupQueue(data) {
  const controls = $('controles');
  const cut = $('corte');
  const scanner = document.querySelector('.scanner');
  const narrow = matchMedia('(max-width: 40rem)');
  const still = matchMedia('(prefers-reduced-motion: reduce)');
  let code;
  let bars;

  const sum = (values) => values.reduce((a, b) => a + b, 0);
  const edge = (i) => Math.round((data.clients * i) / bars);
  const chosen = () => Object.fromEntries(new FormData(controls));

  function draw({ order, ink } = chosen()) {
    $('fila-legenda').textContent =
      ink === 'unpaid' ? 'A altura é a fatura média de quem não pagou, e a área preta é dinheiro.' : '';
    const factor = data.orders.random.defaulters.length / bars;
    const totals = (name, what) => merge(data.orders[name][what], factor);
    const people = totals(order, 'defaulters');
    const widths = people.map((n, i) => n / (edge(i + 1) - edge(i)));
    if (ink === 'defaulters') return code.draw(widths);
    // Altura: fatura média de quem não pagou, na mesma escala em todas as ordens.
    const means = (name) =>
      totals(name, 'unpaid').map((value, i) => value / (totals(name, 'defaulters')[i] || 1));
    const top = Math.max(...Object.keys(data.orders).flatMap(means));
    return code.draw(widths, means(order).map((value) => value / top));
  }

  function read() {
    const { order } = chosen();
    const until = Math.max(1, cut.value);
    cut.value = until;
    const factor = data.orders.random.defaulters.length / bars;
    const alerts = edge(until);
    const reached = sum(data.orders[order].defaulters.slice(0, until * factor));
    const money = sum(data.orders[order].unpaid.slice(0, until * factor)) / data.unpaid;
    code.mark(until);
    $('l-alertas').textContent = int(alerts);
    $('l-precisao').textContent = int((100 * reached) / alerts);
    $('l-pessoas').textContent = percent(reached / data.defaulters);
    $('l-dinheiro').textContent = percent(money);
    $('l-errados').textContent = int(alerts - reached);
    $('corte-posicao').textContent = `${int(alerts)}º`;
    $('corte-posicao').style.left = `clamp(${narrow.matches ? 4 : 8}rem, ${(100 * until) / bars}%, 100% - 8rem)`;
    cut.setAttribute(
      'aria-valuetext',
      `${percent(until / bars)} da carteira: ${percent(reached / data.defaulters)} dos inadimplentes e ${percent(money)} do dinheiro`,
    );
    code.root.setAttribute(
      'aria-label',
      `Código de barras da carteira, em fila ${NAMES[order]}. Os primeiros ${percent(until / bars)} reúnem ${percent(reached / data.defaulters)} de quem não pagou.`,
    );
  }

  function build() {
    const share = bars ? cut.value / bars : 0.2;
    bars = narrow.matches ? 60 : 120;
    cut.max = bars;
    cut.value = Math.round(share * bars);
    $('por-barra').textContent = bars === 60 ? '400' : '200';
    code = barcode(document.querySelector('#codigo .bars'), bars, '');
    draw();
    read();
  }

  /** Ao abrir, um leitor passa pelo código e põe em ordem uma fila que estava sorteada. */
  function scan() {
    if (still.matches || document.hidden) return;
    draw({ order: 'random', ink: 'defaulters' });
    code.root.getBoundingClientRect(); // fixa o ponto de partida antes da transição
    code.stagger(SCAN);
    scanner.hidden = false;
    requestAnimationFrame(() => draw());
    const width = scanner.parentElement.clientWidth;
    const path = [{ transform: 'none' }, { transform: `translateX(${width}px)` }];
    scanner.animate(path, { duration: SCAN, fill: 'forwards' }).finished.finally(() => {
      scanner.hidden = true;
      code.stagger(150);
    });
  }

  build();
  scan();
  narrow.addEventListener('change', build);
  cut.addEventListener('input', read);
  controls.addEventListener('change', (event) => {
    // Vezes a fatura, a fila junta dinheiro: a tinta passa a contar dinheiro junto.
    if (event.target.name === 'order') {
      controls.elements.ink.value = event.target.value === 'expected' ? 'unpaid' : 'defaulters';
    }
    draw();
    read();
  });
}

/** A mesma carteira em duas filas, com e sem o comportamento (H2). */
export function setupTwins({ by_information: rates, clients }) {
  for (const [id, name] of [['so-cadastro', 'cadastral'], ['com-comportamento', 'completo']]) {
    const counts = merge(rates[name], 2);
    const sum = (values) => values.reduce((a, b) => a + b, 0);
    const alerted = counts.length / 5;
    const reached = percent(sum(counts.slice(0, alerted)) / sum(counts));
    const text = `Os primeiros 20% reúnem ${reached} de quem não pagou.`;
    const code = barcode($(id), counts.length, text);
    code.draw(counts.map((n) => (n * counts.length) / clients));
    code.mark(alerted);
    $(`${id}-texto`).textContent = text;
  }
}
