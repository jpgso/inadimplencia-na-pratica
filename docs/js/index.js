import { $, load } from './dom.js';
import { setupGame } from './game.js';
import { setupLosses } from './losses.js';
import { setupQueue, setupTwins } from './queue.js';
import { setupReceipts } from './receipts.js';
import { setupSimulator } from './simulator.js';
import { ruler, strips } from './strips.js';
import { setupWorklist } from './worklist.js';

strips($('alcance'), [1, 2]);
strips($('contradicoes'), [1, 2]);
strips($('grupos'), [1]);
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
