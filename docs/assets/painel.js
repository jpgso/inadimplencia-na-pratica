// Desenha os gráficos e liga os controles. As contas ficam em `conta.js`.
import * as conta from './conta.js';

const $ = (seletor, base = document) => base.querySelector(seletor);
const graficos = JSON.parse($('#graficos').textContent);
const milhar = { decimal: ',', thousands: '.', grouping: [3], currency: ['', ''] };

function desenhar(id, opcoes = {}) {
  return vegaEmbed(`#${id}`, graficos[id], { actions: false, renderer: 'svg', formatLocale: milhar, ...opcoes });
}

function elemento(tag, texto, classe) {
  const item = document.createElement(tag);
  if (texto !== undefined) item.textContent = texto;
  if (classe) item.className = classe;
  return item;
}

function numeros(destino, itens) {
  destino.replaceChildren(
    ...itens.map(([rotulo, valor, nota]) => {
      const caixa = elemento('div', undefined, 'numero');
      caixa.append(elemento('p', rotulo, 'rotulo'), elemento('p', valor, 'valor'), elemento('p', nota, 'nota'));
      return caixa;
    }),
  );
}

async function clientes() {
  const resposta = await fetch('dados/clientes.json');
  if (!resposta.ok) throw new Error(`dados/clientes.json: ${resposta.status}`);
  return conta.abrir(await resposta.json());
}

function brasil() {
  const feitos = new Set();
  const mostrar = () => {
    const serie = $('input[name=serie]:checked').value;
    for (const aba of document.querySelectorAll('.aba')) aba.hidden = aba.dataset.serie !== serie;
    // Um gráfico escondido não tem largura: cada um só é desenhado quando aparece.
    for (const id of [`previsao-${serie}`, `erro-${serie}`]) {
      if (!feitos.has(id)) desenhar(id);
      feitos.add(id);
    }
    dispatchEvent(new Event('resize'));
  };
  for (const id in graficos) if (id.startsWith('serie-')) desenhar(id);
  $('.abas').addEventListener('change', mostrar);
  mostrar();
}

async function lista() {
  for (const id in graficos) desenhar(id);
  const todos = await clientes();
  const form = $('#filtros');
  const corpo = $('#lista tbody');
  const mais = $('#mais');
  const nomes = { alto: 'Alto', médio: 'Médio', baixo: 'Baixo' };
  let escolhidos = [];

  const linha = (c) => {
    const tr = elemento('tr');
    const chance = elemento('td');
    const barra = elemento('span', undefined, 'barra');
    barra.append(elemento('span'));
    barra.firstChild.style.width = `${100 * c.chance}%`;
    chance.append(barra, conta.porcento(c.chance));
    tr.append(
      elemento('th', c.id),
      chance,
      ...[
        conta.inteiro(c.emRisco),
        conta.inteiro(c.fatura),
        conta.porcento(c.uso),
        c.motivos,
        c.calote ? 'Não pagou' : 'Pagou',
        nomes[c.faixa],
        c.situacao,
        String(c.atrasos),
      ].map((texto) => elemento('td', texto)),
    );
    tr.firstChild.scope = 'row';
    return tr;
  };
  const acrescentar = () => {
    corpo.append(...escolhidos.slice(corpo.rows.length, corpo.rows.length + 50).map(linha));
    mais.hidden = corpo.rows.length >= escolhidos.length;
  };
  const filtrar = () => {
    const dados = new FormData(form);
    const [faixas, situacoes] = [dados.getAll('faixa'), dados.getAll('situacao')];
    const minimo = Number(dados.get('minimo')) || 0;
    const chave = dados.get('ordem') === 'risk' ? 'chance' : 'emRisco';
    escolhidos = todos
      .filter(
        (c) =>
          c.fatura >= minimo &&
          (!faixas.length || faixas.includes(c.faixa)) &&
          (!situacoes.length || situacoes.includes(c.situacao)),
      )
      .sort((a, b) => b[chave] - a[chave]);
    $('#contagem').textContent = escolhidos.length
      ? `${conta.inteiro(escolhidos.length)} clientes. Valores em dólares taiwaneses (NT$).`
      : 'Nenhum cliente atende a esses filtros. Retire um filtro ou reduza a fatura mínima.';
    corpo.replaceChildren();
    acrescentar();
  };
  form.addEventListener('input', filtrar);
  form.addEventListener('submit', (evento) => evento.preventDefault());
  mais.addEventListener('click', acrescentar);
  filtrar();
}

async function perdas() {
  const todos = await clientes();
  const form = $('#premissas');
  const escolha = $('#escolha');
  const cores = ['var(--previsto)', 'var(--previsto-claro)', 'var(--neutro)'];
  const ordenados = todos.filter((c) => c.fatura >= 1).sort((a, b) => b.chance - a.chance);
  escolha.append(
    ...ordenados.map((c, i) => {
      const chance = conta.porcento(c.chance);
      return new Option(`${c.id}: ${chance} de chance, fatura de ${conta.dinheiro(c.fatura)}`, i);
    }),
  );

  const especificacao = graficos.perdas;
  const dados = Object.keys(especificacao.datasets)[0];
  const { view } = await desenhar('perdas');

  const divisao = ({ titulo, partes }) => {
    const soma = partes.reduce((total, [, valor]) => total + valor, 0) || 1;
    const barra = elemento('div', undefined, 'divisao');
    const legenda = elemento('ul', undefined, 'legenda');
    barra.setAttribute('aria-hidden', 'true');
    partes.forEach(([rotulo, valor, texto], i) => {
      const pedaco = elemento('span');
      pedaco.style.cssText = `width:${(100 * valor) / soma}%;background:${cores[i]}`;
      if (valor > 0) barra.append(pedaco);
      const item = elemento('li');
      const cor = elemento('span', undefined, 'cor');
      cor.style.background = cores[i];
      item.append(cor, elemento('strong', texto), ` ${rotulo}`);
      legenda.append(item);
    });
    $('#divisao').replaceChildren(elemento('p', titulo, 'forte'), barra, legenda);
  };

  const atualizar = () => {
    for (const campo of form.elements) {
      if (campo.type === 'range') $(`#${campo.name}-valor`).textContent = campo.value + campo.dataset.unidade;
    }
    const valor = (nome) => Number(form.elements[nome].value);
    const p = {
      juros: valor('juros') / 100,
      meses: valor('meses'),
      recuperado: valor('recuperado') / 100,
      limite: valor('limite') / 100,
    };
    const inteira = $('input[name=escopo]:checked').value === 'carteira';
    $('#carteira').hidden = $('#conferencia').hidden = !inteira;
    $('#cliente').hidden = inteira;
    if (!inteira) {
      const textos = conta.textosCliente(ordenados[escolha.value], p);
      $('#titulo-cliente').textContent = textos.titulo;
      numeros($('#lado-familia'), textos.familia);
      numeros($('#lado-banco'), textos.banco);
      return;
    }
    const textos = conta.textosCarteira(todos, p);
    $('#titulo-carteira').textContent = textos.titulo;
    $('#confere').textContent = textos.confere;
    $('#nota-carteira').textContent =
      `A carteira soma as faturas de setembro de 2005. ${conta.porcento(p.recuperado)} do que não for pago ` +
      'volta para o banco. Os valores são arredondados.';
    divisao(textos.divisao);
    numeros($('#familias'), textos.familias);
    const linhas = conta.linhasPorFaixa(todos, p);
    const topo = Math.max(1.2 * Math.max(...linhas.map((l) => l.loss)), 0.1);
    view.signal('topo', topo).data(dados, linhas).resize().runAsync();
  };
  form.addEventListener('input', atualizar);
  form.addEventListener('submit', (evento) => evento.preventDefault());
  escolha.addEventListener('change', atualizar);
  $('.abas').addEventListener('change', atualizar);
  atualizar();
}

const inicio = $('#premissas') ? perdas : $('#filtros') ? lista : brasil;
Promise.resolve()
  .then(inicio)
  .catch((erro) => {
    console.error(erro);
    $('main').prepend(elemento('p', 'Não foi possível carregar os dados. Recarregue a página.', 'aviso'));
  });
