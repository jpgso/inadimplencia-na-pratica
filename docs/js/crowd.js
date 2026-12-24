// A multidão: um ponto por cliente. Vermelho não pagou, azul pagou, e o que fica fora do alerta desbota.
// Mudar a ordem muda o lugar dos pontos, nunca a quantidade de cada cor.

export const COLORS = { red: '#e4252b', paleRed: '#f7b9b8', blue: '#2f56e0', paleBlue: '#c9d3fa' };
const MOVE = 1500;
const LAG = 700; // o último ponto sai este tanto depois do primeiro

/** Gerador com semente: o mesmo desenho em toda visita. */
export function seeded(seed) {
  let state = seed;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
  };
}

/** Quantos pontos lado a lado em cada coluna, para a mais alta caber na altura. */
export const fit = (most, width, height) => Math.max(1, Math.ceil(Math.sqrt((most * width) / height)));

/** Reparte um total inteiro na proporção dos pesos, sem sobra nem falta. */
export function share(total, weights) {
  const sum = weights.reduce((a, b) => a + b, 0);
  let seen = 0;
  let given = 0;
  return weights.map((weight) => {
    seen += weight;
    const until = Math.round((total * seen) / sum);
    const part = until - given;
    given = until;
    return part;
  });
}

/** Lugar de cada ponto da ordem: vermelhos embaixo e azuis em cima, coluna por coluna. */
export function places({ width, height, count }, { red, blue, most, mixed }) {
  const column = width / count;
  const across = fit(most, column, height);
  const pitch = column / across;
  const x = [];
  const y = [];
  const later = { x: [], y: [] };
  const random = seeded(7);
  for (let c = 0; c < count; c += 1) {
    const slots = Array.from({ length: red[c] + blue[c] }, (_, i) => i);
    if (mixed) {
      for (let i = slots.length - 1; i > 0; i -= 1) {
        const j = Math.floor(random() * (i + 1));
        [slots[i], slots[j]] = [slots[j], slots[i]];
      }
    }
    slots.forEach((slot, i) => {
      const target = i < red[c] ? { x, y } : later;
      target.x.push(c * column + (slot % across) * pitch);
      target.y.push(height - (Math.floor(slot / across) + 1) * pitch);
    });
  }
  return { x: Float32Array.from([...x, ...later.x]), y: Float32Array.from([...y, ...later.y]), pitch, reds: x.length };
}

export function crowd(canvas) {
  const context = canvas.getContext('2d');
  let size; // { width, height, count }
  let dots; // posições atuais, de partida e de chegada, vermelhos primeiro
  let reds = 0;
  let cut = 0;
  let frame = 0;
  let sprites;

  function sprite(color, diameter) {
    const image = document.createElement('canvas');
    image.width = image.height = Math.max(1, Math.ceil(diameter));
    const pen = image.getContext('2d');
    pen.fillStyle = color;
    // Abaixo de 2,6 pixels o círculo só clareia a cor e parece desbotado: o ponto vira um quadrado cheio.
    if (diameter < 2.6) pen.rect(0, 0, image.width, image.height);
    else pen.arc(image.width / 2, image.height / 2, diameter / 2, 0, 2 * Math.PI);
    pen.fill();
    return image;
  }

  function paint(time = 1) {
    const { width, height, count } = size;
    const until = (cut * width) / count;
    context.clearRect(0, 0, width, height);
    const total = dots.x.length;
    for (let i = total - 1; i >= 0; i -= 1) {
      let x = dots.x[i];
      let y = dots.y[i];
      if (time < 1) {
        const t = Math.min(Math.max((time * (MOVE + LAG) - dots.wait[i]) / MOVE, 0), 1);
        const eased = t < 0.5 ? 4 * t ** 3 : 1 - (2 - 2 * t) ** 3 / 2;
        x = dots.fromX[i] + (x - dots.fromX[i]) * eased;
        y = dots.fromY[i] + (y - dots.fromY[i]) * eased - Math.sin(Math.PI * eased) * dots.hop[i];
      }
      const lit = x < until - 0.5;
      context.drawImage(sprites[i < reds ? (lit ? 'red' : 'paleRed') : lit ? 'blue' : 'paleBlue'], x, y);
    }
  }

  return {
    /** Ajusta a tela à largura da página. Devolve verdadeiro se o tamanho mudou. */
    resize(count) {
      const ratio = Math.min(devicePixelRatio || 1, 3);
      const width = Math.round(canvas.clientWidth * ratio);
      const height = Math.round(canvas.clientHeight * ratio);
      if (size?.width === width && size.height === height && size.count === count) return false;
      canvas.width = width;
      canvas.height = height;
      size = { width, height, count };
      dots = undefined;
      return true;
    },
    /** Leva os pontos à nova ordem. Sem `animate`, ou se a quantidade mudou, eles só aparecem lá. */
    arrange(order, animate) {
      cancelAnimationFrame(frame);
      const next = places(size, order);
      const before = dots;
      sprites = Object.fromEntries(
        Object.entries(COLORS).map(([name, color]) => [name, sprite(color, next.pitch * (next.pitch < 4 ? 1 : 0.86))]),
      );
      reds = next.reds;
      dots = next;
      if (!animate || before?.x.length !== next.x.length) return paint();
      const random = seeded(11);
      dots.fromX = before.x;
      dots.fromY = before.y;
      dots.wait = Float32Array.from(next.x, () => random() * LAG);
      dots.hop = Float32Array.from(next.x, (x, i) =>
        Math.min(Math.abs(x - before.x[i]) * 0.25, size.height * 0.3) * random());
      const start = performance.now();
      const step = (now) => {
        const time = Math.min((now - start) / (MOVE + LAG), 1);
        paint(time);
        if (time < 1) frame = requestAnimationFrame(step);
      };
      frame = requestAnimationFrame(step);
    },
    mark(until) {
      cut = until;
    },
    paint: () => dots && paint(),
  };
}
