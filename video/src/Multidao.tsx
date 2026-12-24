// A mesma multidão da página, desenhada quadro a quadro: as contas vêm de docs/js/crowd.js.
import { useLayoutEffect, useMemo, useRef } from 'react';
import { Easing, interpolate, interpolateColors, useCurrentFrame } from 'remotion';
import queue from '../../docs/data/queue.json';
import { COLORS, places, seeded, share } from '../../docs/js/crowd.js';

const SIZE = { width: 1080, height: 450, count: 60 };
const NEUTRAL = '#8b8fb5';
type Order = keyof typeof queue.orders;

const merge = (values: number[]) =>
  Array.from({ length: SIZE.count }, (_, i) => values[2 * i] + values[2 * i + 1]);
const coins = (order: Order) => share(queue.defaulters, merge(queue.orders[order].unpaid));

function people(order: Order, mixed = false) {
  const red = merge(queue.orders[order].defaulters);
  const edge = (i: number) => Math.round((queue.clients * i) / SIZE.count);
  const blue = red.map((n, i) => edge(i + 1) - edge(i) - n);
  return places(SIZE, { red, blue, most: 400, mixed });
}

function money(order: Order) {
  const most = Math.max(...coins('expected'));
  return places(SIZE, { red: coins(order), blue: Array(SIZE.count).fill(0), most, mixed: false });
}

/** Quadros em que cada coisa acontece. */
export const CUES = { reveal: 60, sort: 150, alert: 235, coins: 330, bill: 390 };

export const Multidao = () => {
  const frame = useCurrentFrame();
  const canvas = useRef<HTMLCanvasElement>(null);
  const stage = useMemo(() => {
    const random = seeded(11);
    const steps = [people('random', true), people('chance'), money('chance'), money('expected')];
    return { steps, wait: Float32Array.from({ length: queue.clients }, () => random() * 20) };
  }, []);

  useLayoutEffect(() => {
    const pen = canvas.current?.getContext('2d');
    if (!pen) return;
    pen.clearRect(0, 0, SIZE.width, SIZE.height);
    const [from, to, start] = frame < CUES.coins
      ? [stage.steps[0], stage.steps[1], CUES.sort]
      : frame < CUES.bill
        ? [stage.steps[1], stage.steps[2], CUES.coins]
        : [stage.steps[2], stage.steps[3], CUES.bill];
    const clamp = { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' } as const;
    const shown = interpolate(frame, [CUES.reveal, CUES.reveal + 20], [0, 1], clamp);
    const lit = interpolate(frame, [CUES.alert, CUES.alert + 20], [0, 1], clamp);
    const gone = interpolate(frame, [CUES.coins, CUES.coins + 20], [1, 0], clamp);
    const red = interpolateColors(shown, [0, 1], [NEUTRAL, COLORS.red]);
    const blue = interpolateColors(shown, [0, 1], [NEUTRAL, COLORS.blue]);
    const paleRed = interpolateColors(lit, [0, 1], [red, COLORS.paleRed]);
    const paleBlue = interpolateColors(lit, [0, 1], [blue, COLORS.paleBlue]);
    const pitch = interpolate(frame, [start, start + 40], [from.pitch, to.pitch], clamp);
    const radius = pitch * (pitch < 3 ? 0.5 : 0.43); // pontos muito pequenos se encostam
    const limit = SIZE.width / 5 - 0.5;
    const ease = Easing.inOut(Easing.cubic);
    const groups = [red, paleRed, blue, paleBlue].map((color) => ({ color, path: new Path2D() }));
    const count = frame >= CUES.coins + 20 ? from.reds : from.x.length;
    for (let i = 0; i < count; i += 1) {
      const isRed = i < from.reds;
      const goal = i < to.x.length ? to : from;
      const t = ease(interpolate(frame - start - stage.wait[i], [0, 40], [0, 1], clamp));
      const x = from.x[i] + (goal.x[i] - from.x[i]) * t;
      const y = from.y[i] + (goal.y[i] - from.y[i]) * t;
      const { path } = groups[(isRed ? 0 : 2) + (x < limit ? 0 : 1)];
      path.moveTo(x + 2 * radius, y + radius);
      path.arc(x + radius, y + radius, radius, 0, 2 * Math.PI);
    }
    groups.forEach(({ color, path }, i) => {
      pen.globalAlpha = i < 2 ? 1 : gone;
      pen.fillStyle = color;
      pen.fill(path);
    });
    pen.globalAlpha = 1;
  }, [frame, stage]);

  return <canvas ref={canvas} width={SIZE.width} height={SIZE.height} style={{ display: 'block' }} />;
};
