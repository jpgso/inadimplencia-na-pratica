import { $, load } from './dom.js';
import { bars, plane, ruler } from './figures.js';
import { setupGame } from './game.js';
import { setupLosses } from './losses.js';
import { setupNav } from './nav.js';
import { setupQueue, setupTwins } from './queue.js';
import { setupReceipts } from './receipts.js';
import { setupSimulator } from './simulator.js';
import { setupWorklist } from './worklist.js';

setupNav();
// Atraso vira taxa × fatura, e chance do modelo vira chance × fatura.
plane($('plano'), $('alcance'), [[2, 4], [3, 5]]);
bars($('contradicoes'), [1, 2], 100, 'red');
bars($('grupos'), [1], 20, 'blue');
ruler($('regua'), $('modelos'));

// Os pedidos saem juntos, e cada parte aparece quando o arquivo dela chega.
load('queue', (queue) => {
  setupQueue(queue);
  setupTwins(queue);
  setupLosses(queue.losses);
});
load('pairs', setupGame);
load('model', setupSimulator);
load('worklist', setupWorklist);
load('receipts', setupReceipts);
