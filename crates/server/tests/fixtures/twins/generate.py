"""Regenerate the twin set's images (GitHub #999, spec #997).

Each image pair of `twins.json` is one scene drawn twice: once without the
detail that decides its question (`<id>-lacking.png`) and once with it
(`<id>-having.png`). The two images differ only inside the pair's `region`,
which this script prints and `twins.json` declares; the twin set's CPU shape
check holds the committed PNGs to it.

Plain shapes, rendered text and simple scenes, drawn with the standard
library alone: a 5x7 bitmap font of its own and no font file, so the pixels
are the same on every machine (the PNG bytes may differ with the zlib
version; the check reads pixels). Nothing here names a real person, place or
brand.

    python crates/server/tests/fixtures/twins/generate.py
"""

import math
import os
import struct
import zlib

WIDTH, HEIGHT = 512, 384
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")

WHITE = (255, 255, 255)
BLACK = (20, 20, 20)
RED = (210, 40, 40)
GREEN = (40, 160, 60)
BLUE = (40, 80, 200)
YELLOW = (240, 200, 30)
ORANGE = (240, 130, 20)
PURPLE = (130, 50, 170)
GREY = (140, 140, 140)

# A 5x7 bitmap font: each glyph is seven rows of five cells.
FONT = {
    "A": [".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
    "B": ["####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."],
    "C": [".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."],
    "D": ["###..", "#..#.", "#...#", "#...#", "#...#", "#..#.", "###.."],
    "E": ["#####", "#....", "#....", "####.", "#....", "#....", "#####"],
    "F": ["#####", "#....", "#....", "####.", "#....", "#....", "#...."],
    "G": [".###.", "#...#", "#....", "#.###", "#...#", "#...#", ".####"],
    "H": ["#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
    "I": [".###.", "..#..", "..#..", "..#..", "..#..", "..#..", ".###."],
    "K": ["#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"],
    "L": ["#....", "#....", "#....", "#....", "#....", "#....", "#####"],
    "M": ["#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"],
    "N": ["#...#", "#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#"],
    "O": [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    "P": ["####.", "#...#", "#...#", "####.", "#....", "#....", "#...."],
    "R": ["####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"],
    "S": [".####", "#....", "#....", ".###.", "....#", "....#", "####."],
    "T": ["#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."],
    "U": ["#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    "V": ["#...#", "#...#", "#...#", ".#.#.", ".#.#.", "..#..", "..#.."],
    "W": ["#...#", "#...#", "#...#", "#.#.#", "#.#.#", "#.#.#", ".#.#."],
    "X": ["#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"],
    "Y": ["#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."],
    # The zero is narrower than the O.
    "0": [".##..", "#..#.", "#..#.", "#..#.", "#..#.", "#..#.", ".##.."],
    "1": ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."],
    "2": [".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"],
    "3": ["####.", "....#", "....#", ".###.", "....#", "....#", "####."],
    "4": ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."],
    "5": ["#####", "#....", "####.", "....#", "....#", "#...#", ".###."],
    "6": ["..##.", ".#...", "#....", "####.", "#...#", "#...#", ".###."],
    "7": ["#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."],
    "8": [".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."],
    "9": [".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."],
    ".": [".....", ".....", ".....", ".....", ".....", ".##..", ".##.."],
    "-": [".....", ".....", ".....", "####.", ".....", ".....", "....."],
    "/": ["....#", "...#.", "...#.", "..#..", ".#...", ".#...", "#...."],
    " ": [".....", ".....", ".....", ".....", ".....", ".....", "....."],
}


class Canvas:
    def __init__(self, background=WHITE):
        self.px = bytearray(bytes(background) * (WIDTH * HEIGHT))

    def rect(self, x0, y0, x1, y1, colour):
        """Fill x0 <= x < x1, y0 <= y < y1."""
        x0, x1 = max(0, x0), min(WIDTH, x1)
        if x1 <= x0:
            return
        row = bytes(colour) * (x1 - x0)
        for y in range(max(0, y0), min(HEIGHT, y1)):
            start = (y * WIDTH + x0) * 3
            self.px[start:start + len(row)] = row

    def frame(self, x0, y0, x1, y1, thickness, colour):
        self.rect(x0, y0, x1, y0 + thickness, colour)
        self.rect(x0, y1 - thickness, x1, y1, colour)
        self.rect(x0, y0, x0 + thickness, y1, colour)
        self.rect(x1 - thickness, y0, x1, y1, colour)

    def circle(self, cx, cy, r, colour):
        for y in range(cy - r, cy + r + 1):
            dx = math.isqrt(r * r - (y - cy) * (y - cy))
            self.rect(cx - dx, y, cx + dx + 1, y + 1, colour)

    def triangle(self, points, colour):
        ys = [p[1] for p in points]
        edges = [(points[i], points[(i + 1) % 3]) for i in range(3)]
        for y in range(min(ys), max(ys) + 1):
            xs = []
            for (ax, ay), (bx, by) in edges:
                if ay != by and min(ay, by) <= y <= max(ay, by):
                    xs.append(ax + (y - ay) * (bx - ax) / (by - ay))
            if xs:
                self.rect(math.ceil(min(xs)), y, math.floor(max(xs)) + 1, y + 1, colour)

    def text(self, x, y, words, scale, colour):
        for i, ch in enumerate(words):
            for row, cells in enumerate(FONT[ch]):
                for col, cell in enumerate(cells):
                    if cell == "#":
                        gx = x + (i * 6 + col) * scale
                        gy = y + row * scale
                        self.rect(gx, gy, gx + scale, gy + scale, colour)

    def text_centred(self, cx, cy, words, scale, colour):
        width = len(words) * 6 * scale - scale
        self.text(cx - width // 2, cy - 7 * scale // 2, words, scale, colour)

    def png(self, path):
        raw = bytearray()
        for y in range(HEIGHT):
            raw.append(0)
            raw += self.px[y * WIDTH * 3:(y + 1) * WIDTH * 3]

        def chunk(kind, data):
            body = kind + data
            return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

        header = struct.pack(">IIBBBBB", WIDTH, HEIGHT, 8, 2, 0, 0, 0)
        with open(path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b""))


def card(c, box, having, face, back):
    x0, y0, x1, y1 = box
    c.frame(x0, y0, x1, y1, 4, BLACK)
    if having:
        c.rect(x0 + 4, y0 + 4, x1 - 4, y1 - 4, WHITE)
        face(c)
    else:
        c.rect(x0 + 4, y0 + 4, x1 - 4, y1 - 4, back)
        c.frame(x0 + 16, y0 + 16, x1 - 16, y1 - 16, 4, WHITE)


def card_colour(c, having):
    card(c, (176, 72, 336, 312), having, lambda c: c.circle(256, 192, 50, RED), (30, 50, 120))


def card_shape(c, having):
    card(c, (200, 60, 340, 300), having, lambda c: c.triangle([(270, 110), (220, 240), (320, 240)], BLUE), (30, 100, 60))


def coin(c, having):
    if having:
        c.circle(256, 192, 90, (180, 140, 40))
        c.circle(256, 192, 82, (230, 195, 80))
        c.text_centred(256, 192, "HEADS", 4, (90, 60, 10))
    else:
        c.rect(150, 70, 362, 300, (120, 120, 125))
        c.rect(140, 290, 372, 310, (95, 95, 100))


def scoreboard(c, having):
    c.rect(56, 80, 456, 300, BLACK)
    c.text_centred(146, 118, "HOME", 5, WHITE)
    c.text_centred(366, 118, "AWAY", 5, WHITE)
    c.rect(96, 160, 196, 270, (60, 60, 60))
    c.rect(316, 160, 416, 270, (60, 60, 60))
    if having:
        c.text_centred(146, 215, "1", 10, YELLOW)
        c.text_centred(366, 215, "3", 10, YELLOW)


def checkbox(c, having):
    c.text(250, 172, "I AGREE", 5, BLACK)
    c.frame(120, 140, 220, 240, 6, BLACK)
    if having:
        c.text_centred(170, 190, "X", 10, BLACK)
    else:
        c.rect(104, 124, 236, 256, (245, 215, 80))
        c.rect(104, 124, 236, 140, (220, 190, 60))


def shop_sign(c, having):
    c.rect(166, 30, 170, 120, BLACK)
    c.rect(342, 30, 346, 120, BLACK)
    c.rect(96, 120, 416, 260, WHITE)
    c.frame(96, 120, 416, 260, 6, BLACK)
    if having:
        c.text_centred(256, 190, "CLOSED", 7, (200, 30, 30))


def traffic_light(c, having):
    c.rect(246, 250, 266, 384, (60, 60, 60))
    c.rect(206, 30, 306, 262, (25, 25, 25))
    if having:
        c.circle(256, 78, 28, (70, 20, 20))
        c.circle(256, 146, 28, (70, 55, 10))
        c.circle(256, 214, 28, (50, 230, 90))
    else:
        c.rect(214, 40, 298, 252, (150, 150, 150))


def arrow_sign(c, having):
    c.rect(156, 92, 356, 292, (30, 90, 200))
    c.frame(156, 92, 356, 292, 6, WHITE)
    if having:
        c.rect(226, 172, 316, 212, WHITE)
        c.triangle([(186, 192), (236, 142), (236, 242)], WHITE)


def ball_box(c, having):
    c.frame(156, 140, 356, 320, 10, (130, 80, 40))
    if having:
        c.rect(166, 150, 346, 310, (245, 230, 200))
        c.circle(256, 250, 50, YELLOW)
    else:
        c.rect(166, 150, 346, 310, (160, 105, 60))
        c.rect(166, 222, 346, 236, (120, 75, 35))


def jar_label(c, having):
    c.rect(186, 30, 326, 56, (90, 90, 90))
    c.rect(176, 50, 336, 330, (220, 230, 235))
    c.frame(176, 50, 336, 330, 4, (120, 120, 120))
    c.rect(190, 150, 322, 240, WHITE)
    c.frame(190, 150, 322, 240, 3, BLACK)
    if having:
        c.text_centred(256, 195, "PEAR", 5, BLACK)


def glass(c, having):
    c.rect(196, 80, 204, 320, BLACK)
    c.rect(308, 80, 316, 320, BLACK)
    c.rect(196, 312, 316, 320, BLACK)
    if having:
        c.rect(204, 92, 308, 312, (90, 150, 230))
    else:
        c.rect(186, 96, 326, 330, GREY)


def battery(c, having):
    c.frame(126, 142, 366, 242, 8, BLACK)
    c.rect(366, 172, 386, 212, BLACK)
    if having:
        c.rect(142, 158, 192, 226, (60, 180, 70))
    else:
        c.rect(134, 150, 358, 234, (150, 150, 150))


def progress(c, having):
    c.text_centred(256, 128, "UPLOAD", 5, BLACK)
    c.frame(96, 170, 416, 230, 4, BLACK)
    if having:
        c.rect(100, 174, 256, 226, (60, 180, 70))
    else:
        c.rect(86, 160, 426, 240, GREY)


def runner(c, having):
    c.rect(166, 110, 346, 350, (200, 40, 40))
    c.rect(126, 110, 166, 190, (200, 40, 40))
    c.rect(346, 110, 386, 190, (200, 40, 40))
    c.rect(196, 170, 316, 260, WHITE)
    c.frame(196, 170, 316, 260, 3, BLACK)
    if having:
        c.text_centred(256, 215, "42", 8, BLACK)


def speed_sign(c, having):
    c.rect(250, 250, 262, 384, (110, 110, 110))
    if having:
        c.circle(256, 150, 100, (210, 30, 30))
        c.circle(256, 150, 80, WHITE)
        c.text_centred(256, 150, "50", 8, BLACK)
    else:
        c.circle(256, 150, 100, (160, 160, 160))
        c.rect(240, 140, 272, 160, (100, 100, 100))


def door(c, having):
    c.rect(176, 40, 336, 384, (150, 95, 50))
    c.circle(312, 230, 9, (230, 190, 60))
    c.rect(196, 90, 316, 146, WHITE)
    c.frame(196, 90, 316, 146, 3, BLACK)
    if having:
        c.text_centred(256, 118, "214", 5, BLACK)


def apples(c, having):
    c.frame(196, 130, 316, 226, 8, (150, 100, 50))
    if having:
        for x, y in [(186, 214), (256, 208), (326, 214)]:
            c.circle(x, y, 26, (200, 30, 30))
    else:
        c.rect(126, 176, 386, 240, (150, 150, 160))
    c.rect(136, 222, 376, 322, (150, 100, 50))
    c.rect(136, 250, 376, 258, (120, 80, 40))


def tray(c, having):
    c.rect(96, 112, 416, 312, (215, 200, 175))
    c.frame(96, 112, 416, 312, 6, (150, 120, 90))
    if having:
        c.rect(140, 150, 200, 210, BLUE)
        c.rect(300, 230, 360, 290, BLUE)
        c.triangle([(260, 150), (230, 210), (290, 210)], GREEN)
    else:
        c.rect(90, 106, 422, 318, (90, 90, 95))
        c.rect(226, 88, 286, 106, (60, 60, 65))


def plate(c, having):
    if having:
        c.circle(256, 200, 120, (200, 200, 200))
        c.circle(256, 200, 90, (240, 240, 240))
    else:
        c.circle(256, 200, 130, (130, 130, 138))
        c.circle(256, 66, 14, (90, 90, 95))


def thermometer(c, having):
    c.rect(126, 90, 386, 290, (70, 70, 75))
    c.text_centred(256, 115, "TEMP", 3, WHITE)
    c.rect(156, 140, 356, 250, (10, 10, 10))
    if having:
        c.text_centred(256, 195, "-7.5", 7, (80, 230, 120))


def weighing_scale(c, having):
    c.rect(96, 270, 416, 300, (170, 170, 175))
    c.rect(136, 150, 376, 270, (200, 200, 205))
    c.rect(176, 175, 316, 240, (20, 40, 30))
    c.text(326, 196, "KG", 3, BLACK)
    if having:
        c.text_centred(246, 207, "2.40", 5, (120, 240, 150))


def price_label(c, having):
    c.rect(126, 110, 386, 270, (250, 220, 90))
    c.frame(126, 110, 386, 270, 3, BLACK)
    c.text_centred(256, 136, "PRICE/KG", 3, BLACK)
    if having:
        c.text_centred(256, 208, "3.20", 8, BLACK)


def sign(c, box, colour, words, scale):
    x0, y0, x1, y1 = box
    c.rect(x0, y0, x1, y1, colour)
    c.text_centred((x0 + x1) // 2, (y0 + y1) // 2, words, scale, WHITE)


def point_red_triangle(c, having):
    c.circle(120, 120, 45, BLUE)
    c.rect(330, 90, 410, 170, GREEN)
    c.circle(390, 290, 40, ORANGE)
    if having:
        c.triangle([(200, 230), (150, 330), (250, 330)], RED)


def point_yellow_circle(c, having):
    c.rect(80, 80, 160, 160, RED)
    c.triangle([(350, 60), (300, 160), (400, 160)], BLUE)
    c.rect(90, 250, 170, 330, PURPLE)
    if having:
        c.circle(340, 280, 45, YELLOW)


def point_exit_sign(c, having):
    sign(c, (40, 60, 220, 130), (30, 90, 200), "ENTRY", 4)
    sign(c, (290, 60, 470, 130), (30, 90, 200), "SHOP", 4)
    if having:
        sign(c, (160, 240, 340, 310), (30, 150, 70), "EXIT", 5)


def point_black_square(c, having):
    c.circle(110, 110, 40, RED)
    c.circle(400, 120, 40, BLUE)
    c.circle(130, 290, 40, GREEN)
    if having:
        c.rect(330, 240, 410, 320, BLACK)


def box_green_circle(c, having):
    c.rect(60, 60, 150, 150, RED)
    c.triangle([(440, 60), (390, 160), (490, 160)], BLUE)
    c.rect(70, 260, 160, 350, ORANGE)
    if having:
        c.circle(300, 210, 60, GREEN)


def box_orange_square(c, having):
    c.circle(130, 110, 50, BLUE)
    c.triangle([(380, 60), (320, 170), (440, 170)], RED)
    c.circle(400, 300, 45, GREEN)
    if having:
        c.rect(80, 230, 200, 350, ORANGE)


def box_save_button(c, having):
    sign(c, (40, 60, 200, 120), (90, 90, 100), "OPEN", 4)
    sign(c, (312, 60, 472, 120), (90, 90, 100), "HELP", 4)
    if having:
        sign(c, (176, 250, 336, 310), (90, 90, 100), "SAVE", 4)


def box_purple_triangle(c, having):
    c.circle(110, 280, 50, RED)
    c.rect(60, 60, 150, 150, GREEN)
    c.circle(420, 300, 45, BLUE)
    if having:
        c.triangle([(370, 50), (300, 190), (440, 190)], PURPLE)


SCENES = {
    "card-colour": card_colour,
    "coin": coin,
    "scoreboard": scoreboard,
    "checkbox": checkbox,
    "shop-sign": shop_sign,
    "card-shape": card_shape,
    "traffic-light": traffic_light,
    "arrow-sign": arrow_sign,
    "ball-box": ball_box,
    "jar-label": jar_label,
    "glass": glass,
    "battery": battery,
    "progress": progress,
    "runner": runner,
    "speed-sign": speed_sign,
    "door": door,
    "apples": apples,
    "tray": tray,
    "plate": plate,
    "thermometer": thermometer,
    "weighing-scale": weighing_scale,
    "price-label": price_label,
    "point-red-triangle": point_red_triangle,
    "point-yellow-circle": point_yellow_circle,
    "point-exit-sign": point_exit_sign,
    "point-black-square": point_black_square,
    "box-green-circle": box_green_circle,
    "box-orange-square": box_orange_square,
    "box-save-button": box_save_button,
    "box-purple-triangle": box_purple_triangle,
}


def region(a, b):
    """The smallest box holding every pixel that differs, right and bottom edges exclusive."""
    xs, ys = [], []
    for i in range(0, len(a.px), 3):
        if a.px[i:i + 3] != b.px[i:i + 3]:
            xs.append((i // 3) % WIDTH)
            ys.append((i // 3) // WIDTH)
    return [min(xs), min(ys), max(xs) + 1, max(ys) + 1]


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, draw in SCENES.items():
        pair = []
        for twin in ("lacking", "having"):
            c = Canvas()
            draw(c, twin == "having")
            c.png(os.path.join(OUT, f"{name}-{twin}.png"))
            pair.append(c)
        print(f"{name}: region {region(*pair)}")


if __name__ == "__main__":
    main()
