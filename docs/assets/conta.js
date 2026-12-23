// A conta das perdas no navegador. É a mesma de `src/credit_risk/losses.py` e dos textos de
// `src/credit_risk/clients_view.py`; `tests/test_site.py` compara as duas. Mude as duas juntas.

// Arredonda pela metade para cima, em decimal, como `brasil_view.number`.
export function numero(valor, casas = 1) {
  const [inteiro, fracao] = Math.abs(valor).toFixed(9).split('.');
  let digitos = BigInt(inteiro + fracao.slice(0, casas));
  if (fracao[casas] >= '5') digitos += 1n;
  const texto = digitos.toString().padStart(casas + 1, '0');
  const corpo = casas ? `${texto.slice(0, -casas)},${texto.slice(-casas)}` : texto;
  return valor < 0 && digitos ? `-${corpo}` : corpo;
}

// Inteiro com pontos de milhar. O meio exato vai para o par, como no Python.
export function inteiro(valor) {
  const baixo = Math.floor(valor);
  const resto = valor - baixo;
  const sobe = resto > 0.5 || (resto === 0.5 && baixo % 2 !== 0);
  return String(baixo + (sobe ? 1 : 0)).replace(/\B(?=(\d{3})+$)/g, '.');
}

export const porcento = (valor, casas = 0) => `${numero(100 * valor, casas)}%`;

export const dinheiro = (valor) =>
  Math.abs(valor) >= 1e6 ? `NT$ ${numero(valor / 1e6)} milhões` : `NT$ ${inteiro(valor)}`;

const semQuebra = (valor) => dinheiro(valor).replaceAll(' ', '\u00a0');

export function abrir(arquivo) {
  const { colunas, textos } = arquivo;
  return colunas.id.map((_, i) => {
    const cliente = {};
    for (const nome in colunas) {
      const valor = colunas[nome][i];
      cliente[nome] = textos[nome] ? textos[nome][valor] : valor;
    }
    cliente.emRisco = cliente.chance * cliente.fatura;
    return cliente;
  });
}

const fatorJuros = (p) => (1 + p.juros) ** (p.meses / 12) - 1;

export function simular(cliente, p) {
  const livre = Math.max(cliente.limite - cliente.fatura, 0);
  const divida = cliente.fatura + p.limite * livre;
  const juros = divida * fatorJuros(p);
  const recuperado = divida * p.recuperado;
  return {
    divida,
    juros,
    recuperado,
    total: divida + juros,
    creditoPerdido: livre - p.limite * livre,
    perda: divida - recuperado,
    perdaTotal: divida - recuperado + juros,
  };
}

export function carteira(clientes, p) {
  const t = { fatura: 0, esperados: 0, ocorridos: 0, perda: 0, perdaReal: 0, juros: 0, divida: 0, recuperado: 0, pago: 0 };
  for (const c of clientes) {
    const v = simular(c, p);
    t.fatura += c.fatura;
    t.esperados += c.chance;
    t.ocorridos += c.calote;
    t.perda += c.chance * v.perda;
    t.perdaReal += c.calote * v.perda;
    t.juros += c.chance * v.juros;
    t.divida += c.chance * v.divida;
    t.recuperado += c.chance * v.recuperado;
    t.pago += (1 - c.chance) * c.fatura;
  }
  return t;
}

export function textosCarteira(clientes, p) {
  const t = carteira(clientes, p);
  const dif = t.perdaReal ? t.perda / t.perdaReal - 1 : 0;
  return {
    titulo: `O banco perderia ${semQuebra(t.perda)}, ${porcento(t.perda / Math.max(t.fatura, 1), 1)} da dívida da carteira`,
    divisao: {
      titulo: `Para onde iriam os ${dinheiro(t.perda + t.recuperado + t.pago)} da carteira`,
      partes: [
        ['seriam perdidos', t.perda, dinheiro(t.perda)],
        ['seriam recuperados pelo banco', t.recuperado, dinheiro(t.recuperado)],
        ['seriam pagos em dia', t.pago, dinheiro(t.pago)],
      ],
    },
    familias: [
      ['Pessoas que podem não pagar', inteiro(t.esperados), 'Soma das chances de todos os clientes.'],
      ['Dívida que ficaria em aberto', dinheiro(t.divida), 'Cada dívida pesada pela chance de não ser paga.'],
      ['Juros do atraso', dinheiro(t.juros), `${porcento(p.juros)} ao ano por ${p.meses} meses.`],
    ],
    confere:
      `O modelo esperava ${inteiro(t.esperados)} clientes sem pagar, e ${inteiro(t.ocorridos)} não pagaram. ` +
      `Com as mesmas premissas, a perda prevista ficou ${porcento(Math.abs(dif), 1)} ${dif >= 0 ? 'acima' : 'abaixo'} ` +
      `da calculada com quem de fato não pagou (${dinheiro(t.perda)} contra ${dinheiro(t.perdaReal)}).`,
  };
}

export function textosCliente(c, p) {
  const v = simular(c, p);
  const esforco =
    c.pagamento > 0
      ? [`${numero(v.total / c.pagamento)} meses`, 'Tempo para quitar tudo pagando a média dos últimos seis meses, sem juros novos.']
      : ['Sem previsão', 'O cliente não fez pagamentos nos últimos seis meses.'];
  return {
    titulo:
      `Se ${c.id} parar de pagar, a família deverá ${semQuebra(v.total)} ` +
      `e o banco perderá ${semQuebra(v.perda)} do valor emprestado`,
    familia: [
      ['Dívida que fica em aberto', dinheiro(v.divida), 'O valor sem pagamento.'],
      ['Juros do atraso', dinheiro(v.juros), `${porcento(p.juros)} ao ano por ${p.meses} meses.`],
      ['Dívida total', dinheiro(v.total), 'Dívida mais juros.'],
      ['Esforço para quitar', ...esforco],
      ['Crédito que perde', dinheiro(v.creditoPerdido), 'Limite livre que o banco tende a bloquear.'],
    ],
    banco: [
      ['Valor em risco', dinheiro(v.divida), 'O que o cliente deve ao parar de pagar.'],
      ['Parte recuperada', dinheiro(v.recuperado), `${porcento(p.recuperado)} do valor em risco.`],
      ['Perda do valor emprestado', dinheiro(v.perda), 'O que não volta.'],
      ['Juros que deixa de receber', dinheiro(v.juros), 'Os mesmos juros da família.'],
      ['Perda total', dinheiro(v.perdaTotal), 'Valor emprestado mais juros.'],
    ],
  };
}

// Linhas do gráfico por faixa, com os mesmos nomes de coluna de `loss_by_band_chart`.
export function linhasPorFaixa(clientes, p) {
  const nomes = { alto: 'Alto', médio: 'Médio', baixo: 'Baixo' };
  return Object.entries(nomes).flatMap(([faixa, band]) => {
    const parte = clientes.filter((c) => c.faixa === faixa);
    const t = carteira(parte, p);
    return [
      ['Prevista pelo modelo', t.perda],
      ['Calculada com quem não pagou', t.perdaReal],
    ].map(([kind, valor]) => ({ band, kind, loss: valor / 1e6, text: numero(valor / 1e6), clients: parte.length }));
  });
}
