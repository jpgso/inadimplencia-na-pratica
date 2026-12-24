# /// script
# requires-python = ">=3.12"
# dependencies = ["pillow>=12"]
# ///
"""Desenha os dois cartões de compartilhamento e o GIF do README, com os dados da página.

Uso: uv run video/imagens.py
"""

import json
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parents[1]
IMAGES, FONTS = ROOT / "docs" / "img", ROOT / "docs" / "fonts"
INK, WHITE, SOFT = "#14163a", "#ffffff", "#565a80"
RED, BLUE, PALE_RED, PALE_BLUE, DEEP_RED = "#e4252b", "#2f56e0", "#f7b9b8", "#c9d3fa", "#c8161d"
QUEUE = json.loads((ROOT / "docs/data/queue.json").read_text(encoding="utf-8"))
BRAZIL = json.loads((ROOT / "docs/data/brazil.json").read_text(encoding="utf-8"))


def font(name: str, size: float, weight: int | None = None) -> ImageFont.FreeTypeFont:
    face = ImageFont.truetype(str(FONTS / f"{name}.woff2"), round(size))
    if weight:
        axes = {b"Weight": weight, b"Width": 100}
        face.set_variation_by_axes([axes[a["name"]] for a in face.get_variation_axes()])
    return face


def columns(order: str, count: int, people: int) -> list[tuple[int, int]]:
    """Vermelhos e azuis de cada coluna, com um ponto para cada `people` clientes."""
    red = QUEUE["orders"][order]["defaulters"]
    step = len(red) // count
    size = round(QUEUE["clients"] / count / people)
    reds = [round(sum(red[i * step : (i + 1) * step]) / people) for i in range(count)]
    return [(n, size - n) for n in reds]


def places(cols: list[tuple[int, int]], width: float, height: float, mixed: bool = False):
    """Lugar de cada ponto, vermelhos primeiro. A mesma conta de docs/js/crowd.js."""
    most = max(r + b for r, b in cols)
    column = width / len(cols)
    across = math.ceil(math.sqrt(most * column / height))
    pitch = column / across
    rng = random.Random(7)
    red, blue = [], []
    for c, (r, b) in enumerate(cols):
        slots = list(range(r + b))
        if mixed:
            rng.shuffle(slots)
        for i, slot in enumerate(slots):
            spot = (c * column + slot % across * pitch, height - (slot // across + 1) * pitch)
            (red if i < r else blue).append(spot)
    return red, blue, pitch


def dot(draw: ImageDraw.ImageDraw, x: float, y: float, size: float, color: str) -> None:
    draw.ellipse([x, y, x + size, y + size], fill=color)


def heading(draw: ImageDraw.ImageDraw, x: float, y: float, text: str, color: str, size: float):
    """Título em linhas com folga de 1,45: as letras do Letreiro são mais altas que o normal."""
    face = font("letreiro", size)
    for i, line in enumerate(text.split("\n")):
        draw.text((x, y + (i + 1) * size * 1.45), line, color, face, anchor="ls")


def bank_card(scale: int = 3) -> None:
    """Cartão da página principal: os 23.972 clientes em fila, um ponto para cada um."""
    width, height, crowd = 1200, 630, 330
    image = Image.new("RGB", (width * scale, height * scale), WHITE)
    draw = ImageDraw.Draw(image)
    red, blue, pitch = places(columns("chance", 60, 1), width, crowd)
    for spots, vivid, pale in ((red, RED, PALE_RED), (blue, BLUE, PALE_BLUE)):
        for x, y in spots:
            color = vivid if x < width / 5 - 0.5 else pale
            at = (x * scale, (y + height - crowd) * scale)
            dot(draw, *at, pitch * 0.88 * scale, color)
    title = "Quem o banco deveria\nprocurar primeiro?"
    heading(draw, 56 * scale, 20 * scale, title, INK, 58 * scale)
    text = "Cada ponto é um cliente. Os vermelhos não pagaram a fatura."
    draw.text((58 * scale, 226 * scale), text, INK, font("formulario", 29 * scale, 400))
    image.resize((width, height), Image.LANCZOS).save(IMAGES / "cartao.png", optimize=True)


def brazil_card(scale: int = 3) -> None:
    """Cartão da página do Brasil: a série de atraso inteira, em uma linha."""
    width, height = 1200, 630
    image = Image.new("RGB", (width * scale, height * scale), DEEP_RED)
    draw = ImageDraw.Draw(image)
    values = [v for v in BRAZIL["series"]["delinquency"] if v is not None]
    low, high = min(values), max(values)
    points = [
        (i * (width - 90) / (len(values) - 1) * scale,
         (590 - (v - low) / (high - low) * 330) * scale)
        for i, v in enumerate(values)
    ]  # fmt: skip
    draw.line(points, fill=WHITE, width=7 * scale, joint="curve")
    x, y = points[-1]
    dot(draw, x - 13 * scale, y - 13 * scale, 26 * scale, WHITE)
    title = "O atraso das famílias\né o maior desde 2011"
    heading(draw, 56 * scale, 20 * scale, title, WHITE, 58 * scale)
    value = f"{values[-1]:.2f}%".replace(".", ",")
    draw.text((x + 26 * scale, y - 30 * scale), value, WHITE,
              font("letreiro", 40 * scale), anchor="rs")  # fmt: skip
    image.resize((width, height), Image.LANCZOS).save(IMAGES / "cartao-brasil.png", optimize=True)


def ease(t: float) -> float:
    t = min(max(t, 0), 1)
    return 4 * t**3 if t < 0.5 else 1 - (2 - 2 * t) ** 3 / 2


def animation(size: int = 480, scale: int = 2) -> None:
    """A multidão misturada vira fila. Aqui cada ponto vale 10 clientes."""
    crowd, top = 270, 170
    start = places(columns("random", 30, 10), size, crowd, mixed=True)
    end = places(columns("chance", 30, 10), size, crowd)
    # As duas ordens arredondam de formas diferentes; os pontos que sobram ficam de fora.
    pairs = [
        (a, b, color, pale)
        for i, color, pale in ((0, RED, PALE_RED), (1, BLUE, PALE_BLUE))
        for a, b in zip(sorted(start[i]), sorted(end[i]), strict=False)
    ]
    rng = random.Random(11)
    wait = [rng.random() * 0.35 for _ in pairs]
    small = font("formulario", 21 * scale, 400)
    frames, times = [], []
    moves = 22
    for step in range(moves + 2):
        t = min(step / moves, 1)
        done = step == moves + 1
        frame = Image.new("RGB", (size * scale, size * scale), WHITE)
        draw = ImageDraw.Draw(frame)
        for (a, b, color, pale), late in zip(pairs, wait, strict=True):
            k = ease((t * 1.35 - late) / 1)
            x, y = a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k
            shade = pale if done and x >= size / 5 - 0.5 else color
            dot(draw, x * scale, (y + top) * scale, end[2] * 0.86 * scale, shade)
        title = "O modelo\nforma a fila" if step else "22 em cada 100\nnão pagaram"
        heading(draw, 24 * scale, 8 * scale, title, INK if step else DEEP_RED, 35 * scale)
        note = "Cada ponto são 10 clientes"
        if done:
            line = size / 5 * scale
            draw.line([line, (top - 12) * scale, line, (top + crowd) * scale], INK, 3 * scale)
            reached = sum(QUEUE["orders"]["chance"]["defaulters"][:24]) / QUEUE["defaulters"]
            note = f"20% da fila, {reached:.0%} de quem não pagou"
        draw.text((24 * scale, 446 * scale), note, INK if done else SOFT, small)
        frames.append(frame.resize((size, size), Image.LANCZOS))
        times.append(1500 if step == 0 else 3000 if done else 60)
    # Uma paleta só para todos os quadros: sem ela, a cor pisca.
    sheet = Image.new("RGB", (size, 3 * size))
    for i, frame in enumerate((frames[0], frames[moves // 2], frames[-1])):
        sheet.paste(frame, (0, i * size))
    palette = sheet.quantize(48)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(IMAGES / "fila.gif", save_all=True, append_images=frames[1:], duration=times,
                   loop=0, optimize=True)  # fmt: skip


if __name__ == "__main__":
    bank_card()
    brazil_card()
    animation()
