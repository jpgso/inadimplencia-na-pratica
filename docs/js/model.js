// O XGBoost do projeto rodando no navegador: a chance e a parcela exata de cada variável.
// Nada do que a pessoa digita sai da página.

const sigmoid = (margin) => 1 / (1 + Math.exp(-margin));

/** Refaz as árvores a partir das três listas em pré-ordem: variável, valor e peso de cada nó. */
export function loadModel({ columns, base, feature, value, cover }) {
  let at = 0;
  const read = () => {
    const i = at++;
    // O XGBoost guarda e compara tudo em 32 bits; em 64, um valor igual ao corte mudaria de lado.
    const node = { value: Math.fround(value[i]), cover: cover[i] };
    if (feature[i] >= 0) {
      node.feature = feature[i];
      node.left = read();
      node.right = read();
    }
    return node;
  };
  const trees = [];
  while (at < feature.length) trees.push(read());
  return { columns, base, trees };
}

/** Peso de Shapley de uma parcela: média, sobre todas as ordens, do que as outras já revelaram. */
function shapleyWeight(others) {
  let known = [1]; // known[s]: soma dos produtos com s variáveis reveladas
  for (const { one, zero } of others) {
    const next = new Array(known.length + 1).fill(0);
    known.forEach((term, s) => {
      next[s] += term * zero;
      next[s + 1] += term * one;
    });
    known = next;
  }
  const n = others.length;
  let choose = 1;
  return known.reduce((sum, term, s) => {
    const part = term / ((n + 1) * choose);
    choose = (choose * (n - s)) / (s + 1);
    return sum + part;
  }, 0);
}

/**
 * Chance prevista e a soma que leva até ela, em log-chance: ponto de partida mais uma parcela por
 * variável. É a mesma conta do TreeSHAP, feita folha por folha.
 */
export function explain(model, row) {
  const parts = Object.fromEntries(model.columns.map((name) => [name, 0]));
  let start = model.base;
  let margin = model.base;

  const visit = (node, path) => {
    if (node.feature === undefined) {
      start += path.reduce((product, step) => product * step.zero, node.value);
      if (path.every((step) => step.one)) margin += node.value;
      for (const step of path) {
        const others = path.filter((other) => other !== step);
        parts[step.name] += node.value * (step.one - step.zero) * shapleyWeight(others);
      }
      return;
    }
    const name = model.columns[node.feature];
    const goesLeft = Math.fround(row[name]) < node.value;
    for (const [child, follows] of [[node.left, goesLeft], [node.right, !goesLeft]]) {
      const before = path.find((step) => step.name === name) ?? { one: 1, zero: 1 };
      const step = {
        name,
        one: before.one * Number(follows), // o cliente chega aqui?
        zero: before.zero * (child.cover / node.cover), // que parte do treino chegava?
      };
      visit(child, [...path.filter((other) => other.name !== name), step]);
    }
  };
  for (const tree of model.trees) visit(tree, []);
  return { chance: sigmoid(margin), start, parts };
}

/** As variáveis do modelo a partir do que está no carnê: limite e seis meses, setembro primeiro. */
export function toFeatures({ limit, months }) {
  const row = { credit_limit: limit };
  const usage = months.map((month) => month.bill / limit);
  const paid = months.map((month) => month.paid / limit);
  months.forEach((month, i) => {
    row[`status_${i}`] = month.status;
    row[`usage_${i}`] = usage[i];
    row[`paid_share_${i}`] = paid[i];
  });
  const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;
  const owed = mean(usage.map((share) => Math.max(share, 0)));
  row.late_months = months.filter((month) => month.status > 0).length;
  row.worst_status = Math.max(...months.map((month) => month.status));
  row.usage_mean = mean(usage);
  row.usage_change = usage[0] - usage.at(-1);
  row.paid_to_owed = owed > 0 ? Math.min(mean(paid) / owed, 1) : 1;
  return row;
}

/** Junta as parcelas em linhas de extrato: da maior para a menor, em mudança de chance. */
export function statement({ start, parts }, groups) {
  const lines = groups.map(({ name, columns }) => ({
    name,
    margin: columns.reduce((sum, column) => sum + parts[column], 0),
  }));
  lines.sort((a, b) => Math.abs(b.margin) - Math.abs(a.margin));
  let margin = start;
  for (const line of lines) {
    const before = sigmoid(margin);
    margin += line.margin;
    line.balance = sigmoid(margin);
    line.change = line.balance - before;
  }
  return { opening: sigmoid(start), lines, closing: sigmoid(margin) };
}

/** Soma da ficha de pontos e a chance que ela indica. */
export function cardPoints({ variables, odds_at_zero: odds, double }, row) {
  const bands = variables.map(({ name, bands: options }) =>
    options.find(({ up_to: top }) => top === null || row[name] <= top),
  );
  const total = bands.reduce((sum, band) => sum + band.points, 0);
  return { bands, total, chance: 1 / (1 + odds * 2 ** (total / double)) };
}
