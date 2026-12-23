// Roda as contas da página fora do navegador. O teste em Python manda os casos e confere as respostas.
import { readFileSync } from 'node:fs';
import { losses } from '../docs/js/losses.js';
import { cardPoints, explain, loadModel, statement, toFeatures } from '../docs/js/model.js';

const { trees, groups, card, clients, group, premises } = JSON.parse(readFileSync(0, 'utf8'));
const model = loadModel(trees);
const answers = clients.map((client) => {
  const row = toFeatures(client);
  const result = explain(model, row);
  return { row, ...result, statement: statement(result, groups), card: cardPoints(card, row) };
});
console.log(JSON.stringify({ answers, losses: losses(group, premises) }));
