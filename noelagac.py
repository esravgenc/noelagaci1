"""
Kar tanesi - Noel sahnesi (profesyonel görünümlü sürüm)

Neler değişti?
  * Her şey 3x süper-örnekleme ile çizilip küçültülüyor -> pürüzsüz (anti-aliased) kenarlar
  * Gökyüzü: gradyan + dithering (bantlanma yok), ay, ince bulutlar, parıldayan yıldızlar
  * Arka planda uzak tepeler ve çam ormanı silüetleri, ay ışığıyla aydınlanmış kar zemini
  * Noel ağacı: ışığa göre gölgelenen katlar, iğne yaprak dokusu, üst katın alt kata gölgesi,
    dallar üzerinde kar, altın süs ipi, toplar, yıldız ve yumuşak "glow" ile yanıp sönen ışıklar
  * Sokak lambası: demir direk, camlı fener, çatıda kar, titreyen halo, hacimli ışık konisi,
    zeminde ışık havuzu
  * Kar: 3 derinlik katmanı (uzak / orta / yakın bokeh), rüzgar, kristal tanecikler,
    lambanın ışığına girince sıcak renge dönen taneler, zeminde parıltılar
  * Vinyet ve final sahnesinde yavaşça dönen, hale (halo) veren kar kristali
"""

import math
import random
import sys

import numpy as np
import pygame

W, H = 480, 860
FPS = 60
TAU = math.tau

TREE_CX = 158
LAMP_X = 318
LAMP_GLASS_Y = 196
LAMP_BASE = 598
MOON = (404, 88)

LIGHTS = (
    (255, 214, 120),
    (255, 92, 88),
    (120, 190, 255),
    (255, 246, 210),
    (150, 230, 140),
)
LAMP = (255, 200, 118)

TIER_TOPS = (108, 158, 214, 278, 346, 420)
TIER_BOTS = (196, 262, 326, 394, 466, 540)
TIER_HALF = (30, 46, 62, 78, 96, 114)

PINE_DARK = (5, 22, 20)
PINE_LIGHT = (58, 126, 92)


# --------------------------------------------------------------------------- yardımcılar
def clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


def lerp(a, b, t):
    return a + (b - a) * t


def mix(c1, c2, t):
    return tuple(int(lerp(a, b, t)) for a, b in zip(c1, c2))


def scale_color(c, k):
    return tuple(int(clamp(v * k, 0, 255)) for v in c)


def star_points(cx, cy, outer, inner, n=6, rot=0.0):
    pts = []
    for i in range(n * 2):
        radius = outer if i % 2 == 0 else inner
        ang = rot + i * math.pi / n
        pts.append((cx + math.cos(ang) * radius, cy + math.sin(ang) * radius))
    return pts


def surf_from_rgb(arr):
    """(h, w, 3) uint8 dizisinden Surface."""
    return pygame.surfarray.make_surface(np.ascontiguousarray(arr.transpose(1, 0, 2)))


def surf_from_rgba(arr):
    """(h, w, 4) uint8 dizisinden alfa kanallı Surface."""
    h, w = arr.shape[:2]
    raw = np.ascontiguousarray(arr).tobytes()
    return pygame.image.frombuffer(raw, (w, h), "RGBA").copy().convert_alpha()


def vgradient(w, h, stops):
    ys = np.linspace(0.0, 1.0, h)
    pos = [p for p, _ in stops]
    out = np.stack([np.interp(ys, pos, [c[k] for _, c in stops]) for k in range(3)], axis=1)
    return np.repeat(out[:, None, :], w, axis=1)


def glow_sprite(rx, ry, color, intensity=1.0, power=2.0):
    """Toplamsal (additive) karıştırma için yumuşak ışık lekesi."""
    w = max(3, int(rx * 2) + 1)
    h = max(3, int(ry * 2) + 1)
    ys, xs = np.mgrid[0:h, 0:w]
    nx = (xs - (w - 1) / 2) / (w / 2)
    ny = (ys - (h - 1) / 2) / (h / 2)
    d = np.clip(np.hypot(nx, ny), 0, 1)
    a = ((1 - d) ** power) * intensity
    rgb = np.clip(a[..., None] * np.array(color, dtype=float), 0, 255).astype(np.uint8)
    return surf_from_rgb(rgb).convert()


class LevelGlow:
    """Birkaç parlaklık seviyesi önceden üretilmiş glow; kareden kareye ucuz."""

    def __init__(self, rx, ry, color, intensity, power=2.0, levels=6, lo=0.0):
        self.levels = [
            glow_sprite(rx, ry, color, intensity * (lo + (1 - lo) * k / (levels - 1)), power)
            for k in range(levels)
        ]

    def draw(self, target, pos, v):
        idx = int(clamp(v) * (len(self.levels) - 1) + 0.5)
        spr = self.levels[idx]
        target.blit(
            spr,
            (int(pos[0] - spr.get_width() / 2), int(pos[1] - spr.get_height() / 2)),
            special_flags=pygame.BLEND_RGB_ADD,
        )


class SS:
    """Süper-örneklemeli çizim yüzeyi: koordinatlar 1x, çizim s kat büyük yüzeye yapılır."""

    def __init__(self, w, h, s, fill=(0, 0, 0, 0), surface=None):
        self.w, self.h, self.s = w, h, s
        if surface is None:
            surface = pygame.Surface((w * s, h * s), pygame.SRCALPHA)
            surface.fill(fill)
        self.surf = surface

    def P(self, pts):
        s = self.s
        return [(x * s, y * s) for x, y in pts]

    def poly(self, color, pts):
        pygame.draw.polygon(self.surf, color, self.P(pts))

    def circle(self, color, c, r):
        s = self.s
        pygame.draw.circle(self.surf, color, (c[0] * s, c[1] * s), max(1, r * s))

    def ellipse(self, color, cx, cy, rx, ry):
        s = self.s
        rect = pygame.Rect(int((cx - rx) * s), int((cy - ry) * s), max(2, int(rx * 2 * s)), max(2, int(ry * 2 * s)))
        pygame.draw.ellipse(self.surf, color, rect)

    def line(self, color, a, b, w=1.0):
        s = self.s
        pygame.draw.line(self.surf, color, (a[0] * s, a[1] * s), (b[0] * s, b[1] * s), max(1, int(w * s)))

    def lines(self, color, pts, w=1.0):
        pygame.draw.lines(self.surf, color, False, self.P(pts), max(1, int(w * self.s)))

    def rect(self, color, x, y, w, h):
        s = self.s
        pygame.draw.rect(self.surf, color, (int(x * s), int(y * s), max(1, int(w * s)), max(1, int(h * s))))

    # --- yarı saydam şekiller (pygame.draw alfa'yı karıştırmaz, o yüzden geçici yüzey)
    def _tmp(self, P, pad=3):
        x0 = int(min(p[0] for p in P)) - pad
        y0 = int(min(p[1] for p in P)) - pad
        x1 = int(max(p[0] for p in P)) + pad
        y1 = int(max(p[1] for p in P)) + pad
        return x0, y0, pygame.Surface((max(1, x1 - x0), max(1, y1 - y0)), pygame.SRCALPHA)

    def apoly(self, color, pts):
        P = self.P(pts)
        x0, y0, tmp = self._tmp(P)
        pygame.draw.polygon(tmp, color, [(x - x0, y - y0) for x, y in P])
        self.surf.blit(tmp, (x0, y0))

    def aellipse(self, color, cx, cy, rx, ry):
        s = self.s
        P = [(cx * s - rx * s, cy * s - ry * s), (cx * s + rx * s, cy * s + ry * s)]
        x0, y0, tmp = self._tmp(P)
        rect = pygame.Rect(int(cx * s - rx * s) - x0, int(cy * s - ry * s) - y0, max(2, int(rx * 2 * s)), max(2, int(ry * 2 * s)))
        pygame.draw.ellipse(tmp, color, rect)
        self.surf.blit(tmp, (x0, y0))

    def alines(self, color, pts, w=1.0):
        P = self.P(pts)
        x0, y0, tmp = self._tmp(P, pad=int(w * self.s) + 2)
        pygame.draw.lines(tmp, color, False, [(x - x0, y - y0) for x, y in P], max(1, int(w * self.s)))
        self.surf.blit(tmp, (x0, y0))

    def gradient_poly(self, pts, stops):
        """Çokgeni, y eksenine göre renk geçişiyle doldurur. stops: [(y, (r,g,b)), ...]"""
        s = self.s
        P = self.P(pts)
        x0 = max(0, int(min(p[0] for p in P)))
        x1 = min(self.surf.get_width(), int(max(p[0] for p in P)) + 1)
        y0 = max(0, int(min(p[1] for p in P)))
        y1 = min(self.surf.get_height(), int(max(p[1] for p in P)) + 1)
        w, h = x1 - x0, y1 - y0
        if w < 1 or h < 1:
            return
        yy = np.arange(y0, y1) / s
        pos = [p for p, _ in stops]
        col = np.stack([np.interp(yy, pos, [c[k] for _, c in stops]) for k in range(3)], axis=1)
        arr = np.repeat(col[:, None, :], w, axis=1).astype(np.uint8)
        g = surf_from_rgb(arr).convert_alpha()
        mask = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.polygon(mask, (255, 255, 255, 255), [(x - x0, y - y0) for x, y in P])
        g.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        self.surf.blit(g, (x0, y0))

    def result(self):
        return pygame.transform.smoothscale(self.surf, (self.w, self.h))


def soft_layer(draw_fn, scale=6):
    """Küçük yüzeye çiz, büyüt -> doğal bulanıklık (gölge, bulut)."""
    small = pygame.Surface((W // scale + 2, H // scale + 2), pygame.SRCALPHA)
    draw_fn(small, 1.0 / scale)
    return pygame.transform.smoothscale(small, (W, H))


# --------------------------------------------------------------------------- arka plan
def ridge_points(base, spec, rng):
    comps = [(a, f, rng.uniform(0, TAU)) for a, f in spec]
    pts = []
    for x in range(-8, W + 14, 3):
        y = base + sum(a * math.sin(x * f + p) for a, f, p in comps)
        pts.append((x, y))
    return pts


def pine(ss, color, x, base, h, w):
    ss.poly(color, [(x, base - h), (x + w * 0.55, base - h * 0.60), (x - w * 0.55, base - h * 0.60)])
    ss.poly(color, [(x, base - h * 0.78), (x + w * 0.8, base - h * 0.28), (x - w * 0.8, base - h * 0.28)])
    ss.poly(color, [(x, base - h * 0.52), (x + w, base), (x - w, base)])


def forest(ss, ridge, color, hmin, hmax, step, rng):
    i = 0
    while i < len(ridge):
        x, y = ridge[i]
        h = rng.uniform(hmin, hmax)
        pine(ss, color, x, y + 4, h, h * rng.uniform(0.26, 0.34))
        i += max(1, int(rng.uniform(*step) / 3))


def build_back(rng):
    s = 2
    stops = [
        (0.00, (3, 5, 16)),
        (0.30, (8, 14, 38)),
        (0.50, (22, 40, 76)),
        (0.62, (46, 74, 112)),
        (1.00, (46, 74, 112)),
    ]
    arr = vgradient(W * s, H * s, stops)
    noise = np.random.default_rng(7).normal(0, 1.1, arr.shape[:2])[..., None]
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    ss = SS(W, H, s, surface=surf_from_rgb(arr))

    # ay
    mx, my = MOON
    ss.circle((232, 236, 224), (mx, my), 22)
    for dx, dy, r, a in ((-7, -5, 6, 70), (6, 4, 8, 60), (-2, 10, 4, 55), (9, -9, 3.5, 50)):
        ss.aellipse((150, 162, 176, a), mx + dx, my + dy, r, r)
    ss.aellipse((20, 30, 60, 55), mx - 12, my + 2, 12, 22)

    # uzak tepeler + orman
    far = ridge_points(470, ((10, 0.012), (6, 0.03), (2.5, 0.08)), rng)
    forest(ss, far, (17, 31, 58), 9, 20, (4, 8), rng)
    ss.poly((26, 44, 78), far + [(W + 14, H), (-8, H)])

    mid = ridge_points(502, ((8, 0.015), (5, 0.04), (2, 0.1)), rng)
    forest(ss, mid, (10, 21, 40), 18, 38, (6, 11), rng)
    ss.poly((34, 56, 92), mid + [(W + 14, H), (-8, H)])

    # kar zemini
    ground = ridge_points(528, ((7, 0.011), (4, 0.03), (1.5, 0.09)), rng)
    poly = ground + [(W + 14, H), (-8, H)]
    ss.gradient_poly(
        poly,
        [(500, (80, 106, 148)), (580, (62, 86, 128)), (700, (38, 54, 90)), (860, (14, 20, 42))],
    )
    ss.alines((176, 200, 240, 120), ground, 1.3)

    # kar tepeciklerinin ışık/gölge çizgileri
    for base, amp, freq, ph, a in (
        (560, 5, 0.012, 0.4, 34),
        (612, 8, 0.009, 1.7, 30),
        (676, 10, 0.007, 3.1, 26),
        (750, 12, 0.006, 0.9, 22),
        (820, 12, 0.005, 2.4, 18),
    ):
        pts = [(x, base + amp * math.sin(x * freq + ph) + 3 * math.sin(x * 0.031 + ph * 2)) for x in range(-5, W + 8, 6)]
        ss.alines((170, 196, 240, a), pts, 2.2)
        ss.alines((6, 10, 24, a + 8), [(x, y + 4) for x, y in pts], 3.0)

    back = ss.result().convert()

    # ay halesi
    back.blit(glow_sprite(130, 130, (60, 82, 130), 0.6, 2.0), (mx - 130, my - 130), special_flags=pygame.BLEND_RGB_ADD)
    back.blit(glow_sprite(46, 46, (120, 130, 150), 0.55, 1.6), (mx - 46, my - 46), special_flags=pygame.BLEND_RGB_ADD)

    # ince bulutlar
    def clouds(surf, k):
        for cx, cy, rx, ry, a in ((372, 94, 70, 5, 34), (436, 112, 60, 4, 30), (396, 126, 80, 5, 24), (60, 190, 90, 5, 14)):
            pygame.draw.ellipse(surf, (74, 98, 146, a), (int((cx - rx) * k), int((cy - ry) * k), int(rx * 2 * k), int(ry * 2 * k)))

    back.blit(soft_layer(clouds, 5), (0, 0))

    # ağaç ve bank gölgeleri
    def shadows(surf, k):
        for cx, cy, rx, ry, a in (
            (TREE_CX - 40, 600, 130, 14, 95),
            (TREE_CX, 592, 70, 9, 70),
            (LAMP_X, LAMP_BASE + 3, 22, 4, 90),
            (424, 648, 58, 6, 85),
        ):
            pygame.draw.ellipse(surf, (4, 8, 22, a), (int((cx - rx) * k), int((cy - ry) * k), int(rx * 2 * k), int(ry * 2 * k)))

    back.blit(soft_layer(shadows, 6), (0, 0))
    return back


# --------------------------------------------------------------------------- ön plan: ağaç, lamba, bank
def tier_brightness(x, y, tier):
    xn = clamp((x - TREE_CX) / (tier["half"] * 1.1) * 0.5 + 0.5)
    yn = clamp((y - tier["top"]) / (tier["bot"] - tier["top"] + tier["amp"]))
    return clamp(0.10 + 0.42 * xn ** 1.3 + 0.34 * yn ** 0.8)


def make_tiers(rng):
    tiers = []
    for top, bot, half in zip(TIER_TOPS, TIER_BOTS, TIER_HALF):
        bumps = max(4, int(half / 12))
        amp = 8 + half * 0.09
        factors = [rng.uniform(0.7, 1.15) for _ in range(bumps + 1)]
        tips = [(TREE_CX + half * (1 - 2 * j / bumps), bot + amp * factors[j]) for j in range(bumps + 1)]
        pts = [(TREE_CX, top)]
        n_side = 14
        end_r = bot + amp * factors[0]
        end_l = bot + amp * factors[bumps]
        for k in range(1, n_side + 1):
            t = k / n_side
            pts.append((TREE_CX + half * t ** 0.82, top + (end_r - top) * t))
        steps = bumps * 10
        for k in range(1, steps):
            u = k / steps
            pos = u * bumps
            j = int(pos)
            fr = pos - j
            f = factors[j] * (1 - fr) + factors[min(j + 1, bumps)] * fr
            x = TREE_CX + half * (1 - 2 * u)
            y = bot + amp * f * (1 - abs(math.sin(math.pi * pos)) ** 0.7)
            pts.append((x, y))
        for k in range(n_side, 0, -1):
            t = k / n_side
            pts.append((TREE_CX - half * t ** 0.82, top + (end_l - top) * t))
        tiers.append({"top": top, "bot": bot, "half": half, "amp": amp, "poly": pts, "tips": tips, "n_side": n_side})
    return tiers


def paint_tier(ss, tier, upper, rng):
    s = ss.s
    pts = tier["poly"]
    x0 = int(min(p[0] for p in pts)) - 2
    x1 = int(max(p[0] for p in pts)) + 3
    y0 = int(min(p[1] for p in pts)) - 2
    y1 = int(max(p[1] for p in pts)) + 3
    bw, bh = x1 - x0, y1 - y0
    top, bot, half, amp = tier["top"], tier["bot"], tier["half"], tier["amp"]

    # taban renk: soldan sağa (lambaya doğru) ve yukarıdan aşağı aydınlanır
    gx = (np.arange(bw * s) / s + x0)[None, :]
    gy = (np.arange(bh * s) / s + y0)[:, None]
    xn = np.clip((gx - TREE_CX) / (half * 1.1) * 0.5 + 0.5, 0, 1)
    yn = np.clip((gy - top) / (bot - top + amp), 0, 1)
    b = np.clip(0.10 + 0.42 * xn ** 1.3 + 0.34 * yn ** 0.8, 0, 1)
    dark = np.array(PINE_DARK, dtype=float)
    light = np.array(PINE_LIGHT, dtype=float)
    rgb = np.clip(dark + (light - dark) * b[..., None], 0, 255).astype(np.uint8)
    sub = surf_from_rgb(rgb).convert_alpha()

    # iğne yaprak dokusu
    count = int(0.18 * bw * bh)
    for _ in range(count):
        x = rng.uniform(x0, x1)
        y = rng.uniform(y0, y1)
        ty = (y - top) / (bot + amp - top)
        if ty < 0 or abs(x - TREE_CX) > half * ty ** 0.82 + 3:
            continue
        side = 1 if x >= TREE_CX else -1
        ang = rng.uniform(0.15, 0.95)
        length = rng.uniform(5, 11)
        ex = x + side * math.cos(ang) * length
        ey = y + math.sin(ang) * length
        bb = tier_brightness(x, y, tier) + rng.uniform(-0.18, 0.22)
        col = (3, 14, 14) if rng.random() < 0.12 else mix(PINE_DARK, PINE_LIGHT, clamp(bb))
        pygame.draw.line(sub, col, ((x - x0) * s, (y - y0) * s), ((ex - x0) * s, (ey - y0) * s), max(1, int(1.1 * s)))

    # sağ kenarda ışık
    edge = [((p[0] - x0) * s, (p[1] - y0) * s) for p in pts[: tier["n_side"] + 1]]
    pygame.draw.lines(sub, (70, 150, 112), False, edge, max(1, int(1.1 * s)))

    # üstteki katın bu kata düşürdüğü gölge
    if upper is not None:
        for dy, a in ((20, 55), (11, 115)):
            tmp = pygame.Surface(sub.get_size(), pygame.SRCALPHA)
            pygame.draw.polygon(tmp, (2, 10, 10, a), [((x - x0) * s, (y + dy - y0) * s) for x, y in upper["poly"]])
            sub.blit(tmp, (0, 0))

    # şekle göre kırp
    mask = pygame.Surface(sub.get_size(), pygame.SRCALPHA)
    pygame.draw.polygon(mask, (255, 255, 255, 255), [((x - x0) * s, (y - y0) * s) for x, y in pts])
    sub.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
    ss.surf.blit(sub, (x0 * s, y0 * s))


def snow_clump(ss, cx, cy, w, h, lit):
    base = mix((150, 172, 208), (234, 243, 255), clamp(lit))
    shade = mix((92, 112, 156), (176, 194, 228), clamp(lit))
    ss.ellipse(shade, cx, cy + h * 0.14, w / 2, h / 2)
    ss.ellipse(base, cx, cy, w / 2 * 0.93, h / 2 * 0.82)
    ss.ellipse(mix(base, (255, 255, 255), 0.6), cx + w * 0.07, cy - h * 0.16, w * 0.30, h * 0.22)


def add_tier_snow(ss, tier, idx, rng):
    top, bot, half = tier["top"], tier["bot"], tier["half"]
    for _ in range(5 + idx * 2):
        side = rng.choice((-1, 1))
        t = rng.uniform(0.45, 0.98)
        y = top + (bot - top) * t
        x = TREE_CX + side * half * t ** 0.82 * rng.uniform(0.15, 0.95)
        lit = (x - TREE_CX) / (half * 2.0) + 0.55 + rng.uniform(-0.1, 0.1)
        snow_clump(ss, x, y, rng.uniform(9, 17), rng.uniform(3.5, 6.0), lit)
    tips = tier["tips"]
    for j in range(len(tips) - 1):
        if rng.random() < 0.5:
            xm = (tips[j][0] + tips[j + 1][0]) / 2
            wd = abs(tips[j][0] - tips[j + 1][0]) * 0.8
            snow_clump(ss, xm, tier["bot"] - 1.5, wd, 3.4, (xm - TREE_CX) / (half * 2.0) + 0.55)


def ornament(ss, x, ty, r, col):
    y = ty + 4.5 + r
    dark = scale_color(col, 0.45)
    light = mix(col, (255, 255, 255), 0.45)
    ss.line((190, 170, 110), (x, ty), (x, ty + 3), 0.7)
    ss.rect((214, 172, 70), x - 1.3, ty + 2.6, 2.6, 2.0)
    ss.circle(dark, (x, y), r)
    ss.circle(col, (x + r * 0.12, y - r * 0.10), r * 0.86)
    ss.circle(light, (x + r * 0.32, y - r * 0.34), r * 0.38)
    ss.circle((255, 255, 255), (x + r * 0.40, y - r * 0.45), r * 0.15)


def garland(ss, tier, idx, bulbs, rng):
    top, bot, half, amp = tier["top"], tier["bot"], tier["half"], tier["amp"]
    t_edge = 0.62
    y_edge = top + t_edge * (bot + amp - top)
    w = half * t_edge ** 0.82 * 0.96
    sag = (bot - top) * 0.16
    n = 44
    pts = []
    for k in range(n + 1):
        u = k / n
        pts.append((TREE_CX - w + 2 * w * u, y_edge + sag * math.sin(math.pi * u) ** 0.9))
    ss.lines((54, 32, 10), [(x, y + 1.1) for x, y in pts], 2.4)
    ss.lines((226, 174, 76), pts, 1.7)
    ss.lines((255, 226, 150), [(x, y - 0.5) for x, y in pts], 0.7)
    for k in range(2, n - 1, 3):
        ss.circle((250, 210, 120), pts[k], 1.1)
    count = 3 + idx
    for k in range(count):
        u = (k + 0.5) / count
        p = pts[int(u * n)]
        ss.circle((30, 24, 20), (p[0], p[1] + 0.8), 1.5)
        bulbs.append(
            {
                "x": p[0],
                "y": p[1] + 1.8,
                "ci": (idx + k) % len(LIGHTS),
                "phase": rng.random() * TAU,
                "speed": 1.8 + rng.random() * 2.2,
            }
        )


def draw_tree(ss, rng, bulbs):
    # gövde
    for xx in range(TREE_CX - 11, TREE_CX + 11):
        t = (xx - (TREE_CX - 11)) / 22
        ss.rect(mix((34, 22, 15), (104, 72, 46), t ** 1.2), xx, 552, 1.05, 40)
    for _ in range(14):
        x = rng.uniform(TREE_CX - 9, TREE_CX + 9)
        ss.line((24, 15, 10), (x, 556), (x + rng.uniform(-1, 1), rng.uniform(570, 588)), 0.8)

    tiers = make_tiers(rng)
    for i in range(len(tiers) - 1, -1, -1):
        upper = tiers[i - 1] if i > 0 else None
        paint_tier(ss, tiers[i], upper, rng)
        add_tier_snow(ss, tiers[i], i, rng)
        garland(ss, tiers[i], i, bulbs, rng)
        tips = tiers[i]["tips"]
        inner = list(range(1, len(tips) - 1))
        rng.shuffle(inner)
        picks = inner[: 1 if i < 2 else 2]
        palette = ((176, 28, 44), (222, 170, 60), (88, 150, 214), (200, 206, 220), (150, 46, 130))
        for j in picks:
            ornament(ss, tips[j][0], tips[j][1] - 1.0, 3.8 + i * 0.35, palette[(i + j) % len(palette)])

    # tepe yıldızı
    cx, cy = TREE_CX, 100
    ss.poly((190, 128, 30), star_points(cx, cy, 13, 5.4, 5, -math.pi / 2))
    ss.poly((255, 214, 110), star_points(cx, cy, 11.2, 4.6, 5, -math.pi / 2))
    ss.poly((255, 240, 190), star_points(cx + 0.6, cy - 0.6, 6.4, 2.6, 5, -math.pi / 2))

    # ağacın dibindeki kar yığını
    ss.ellipse((96, 116, 160), TREE_CX, 592, 84, 12)
    ss.ellipse((186, 204, 236), TREE_CX, 590, 82, 10.5)
    ss.ellipse((226, 238, 254), TREE_CX + 6, 588.5, 70, 7.5)
    return tiers


def draw_lamp(ss):
    x = LAMP_X
    iron = (24, 26, 34)
    iron_mid = (46, 50, 64)
    iron_hi = (96, 104, 124)

    # kaide
    ss.poly(iron, [(x - 15, 598), (x + 15, 598), (x + 11, 578), (x - 11, 578)])
    ss.poly(iron_mid, [(x + 4, 598), (x + 15, 598), (x + 11, 578), (x + 3, 578)])
    ss.rect(iron_mid, x - 12, 573.5, 24, 5)
    ss.rect(iron_hi, x + 4, 573.5, 8, 1.2)
    ss.rect(iron_mid, x - 9, 569.5, 18, 4)

    # gövde
    ss.poly(iron, [(x - 5, 570), (x + 5, 570), (x + 3, 232), (x - 3, 232)])
    ss.poly(iron_mid, [(x + 0.4, 570), (x + 5, 570), (x + 3, 232), (x + 0.6, 232)])
    ss.poly(iron_hi, [(x + 3.2, 570), (x + 5, 570), (x + 3, 232), (x + 2.3, 232)])
    for yy, wd in ((548, 8.5), (470, 6.6), (392, 6.2), (310, 5.8)):
        ss.rect(iron_mid, x - wd, yy, wd * 2, 3.2)
        ss.rect(iron_hi, x + wd * 0.35, yy, wd * 0.65, 1.1)
    # süs halkası
    ss.circle(iron_mid, (x, 258), 3.4)
    ss.circle((12, 14, 20), (x, 258), 1.6)

    # fener altı
    ss.poly(iron, [(x - 9, 232), (x + 9, 232), (x + 13, 222), (x - 13, 222)])
    ss.rect(iron_hi, x + 3, 222, 8, 1)

    # cam (içi parlak)
    ss.poly((255, 190, 90), [(x - 12, 222), (x + 12, 222), (x + 17.5, 168), (x - 17.5, 168)])
    ss.poly((255, 222, 146), [(x - 8.5, 220), (x + 8.5, 220), (x + 12.5, 171), (x - 12.5, 171)])
    ss.poly((255, 246, 218), [(x - 4.5, 217), (x + 4.5, 217), (x + 6.5, 175), (x - 6.5, 175)])
    # çıtalar
    ss.line(iron, (x - 12, 222), (x - 17.5, 168), 1.6)
    ss.line(iron, (x + 12, 222), (x + 17.5, 168), 1.6)
    ss.line(iron, (x - 6, 222), (x - 8.7, 168), 1.0)
    ss.line(iron, (x + 6, 222), (x + 8.7, 168), 1.0)
    ss.line(iron, (x, 222), (x, 168), 1.0)

    # çatı
    ss.rect(iron, x - 22, 165.5, 44, 3.6)
    ss.rect(iron_hi, x + 6, 165.5, 16, 1.0)
    ss.poly(iron_mid, [(x - 20, 166), (x + 20, 166), (x + 8, 149), (x - 8, 149)])
    ss.poly(iron, [(x - 20, 166), (x - 4, 166), (x - 8, 149)])
    ss.poly(iron, [(x - 8, 149), (x + 8, 149), (x + 3, 140), (x - 3, 140)])
    ss.circle(iron, (x, 137), 2.6)
    ss.line(iron, (x, 135), (x, 128), 1.0)
    # çatıda kar
    snow_clump(ss, x, 149, 22, 8, 0.9)
    snow_clump(ss, x - 14, 165.2, 12, 3.6, 0.7)
    snow_clump(ss, x + 15, 165.2, 12, 3.6, 0.9)

    # direğin dibindeki kar
    ss.ellipse((120, 140, 184), x, 600, 26, 5)
    ss.ellipse((226, 238, 254), x - 1, 598.6, 22, 3.6)


def draw_bench(ss):
    x0, x1, seat = 372, 468, 618
    wood = (112, 78, 50)
    wood_hi = (172, 128, 84)
    wood_dk = (62, 40, 26)
    iron = (22, 24, 32)

    for lx in (x0 + 9, x1 - 9):
        ss.line(iron, (lx, seat + 5), (lx, 642), 2.2)
        ss.line(iron, (lx - 5, 642), (lx + 5, 642), 1.8)
        ss.lines(iron, [(lx, seat + 14), (lx + 4, seat + 17), (lx + 5, seat + 21), (lx + 2, seat + 23)], 1.2)
        ss.line(iron, (lx, seat), (lx + 1.5, seat - 28), 2.0)
    for yy in (seat - 27, seat - 18.5, seat - 10):
        ss.rect(wood, x0 + 3, yy, x1 - x0 - 6, 6)
        ss.rect(wood_hi, x0 + 3, yy, x1 - x0 - 6, 1.4)
        ss.rect(wood_dk, x0 + 3, yy + 5, x1 - x0 - 6, 1)
    ss.rect(wood, x0, seat, x1 - x0, 7)
    ss.rect(wood_hi, x0, seat, x1 - x0, 1.6)
    ss.rect(wood_dk, x0, seat + 6, x1 - x0, 1)
    # üstündeki kar
    for xx in range(x0 + 6, x1 - 4, 15):
        snow_clump(ss, xx, seat - 28.4, 18, 5.5, 0.75 + 0.2 * math.sin(xx))
    for xx in range(x0 + 4, x1 - 2, 14):
        snow_clump(ss, xx, seat - 0.8, 17, 4.2, 0.7)


def build_front(rng):
    s = 3
    ss = SS(W, H, s, fill=(6, 10, 22, 0))
    bulbs = []
    draw_tree(ss, rng, bulbs)
    draw_lamp(ss)
    draw_bench(ss)
    return ss.result().convert_alpha(), bulbs


# --------------------------------------------------------------------------- kar
def soft_disc(r, alpha, soft, color=(236, 243, 255)):
    size = int(math.ceil(r * 2)) + 2
    c = (size - 1) / 2
    ys, xs = np.mgrid[0:size, 0:size]
    d = np.hypot(xs - c, ys - c) / r
    a = np.clip((1 - d) / max(soft, 1e-3), 0, 1)
    a = a * a * (3 - 2 * a) * alpha
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[..., 0:3] = color
    arr[..., 3] = a.astype(np.uint8)
    return surf_from_rgba(arr)


def crystal_sprite(r, alpha, rot, color):
    k = 4
    size = int(r * 2 + 6)
    surf = pygame.Surface((size * k, size * k), pygame.SRCALPHA)
    surf.fill((*color, 0))
    c = size * k / 2
    col = (*color, alpha)
    for i in range(6):
        a = rot + i * math.pi / 3
        ex, ey = c + math.cos(a) * r * k, c + math.sin(a) * r * k
        pygame.draw.line(surf, col, (c, c), (ex, ey), max(1, int(k * 0.7)))
        bx, by = c + math.cos(a) * r * k * 0.58, c + math.sin(a) * r * k * 0.58
        for da in (-0.9, 0.9):
            pygame.draw.line(
                surf,
                col,
                (bx, by),
                (bx + math.cos(a + da) * r * k * 0.28, by + math.sin(a + da) * r * k * 0.28),
                max(1, int(k * 0.5)),
            )
    small = pygame.transform.smoothscale(surf, (size, size))
    small.blit(soft_disc(r * 0.34, alpha, 1.0, color), (int(size / 2 - r * 0.34 - 1), int(size / 2 - r * 0.34 - 1)))
    return small


def make_snow(rng):
    WARM = (255, 226, 160)
    COOL = (236, 243, 255)
    layers = {"far": [], "mid": [], "near": []}

    def add(layer, n, r_rng, a_rng, soft, speed_rng, sway_rng, wind_k, crystal=False):
        for _ in range(n):
            r = rng.uniform(*r_rng)
            alpha = int(rng.uniform(*a_rng))
            if crystal:
                rot = rng.uniform(0, math.pi / 3)
                spr = crystal_sprite(r, alpha, rot, COOL)
                warm = crystal_sprite(r, alpha, rot, WARM)
            else:
                spr = soft_disc(r, alpha, soft, COOL)
                warm = soft_disc(r, min(255, alpha + 30), soft, WARM)
            layers[layer].append(
                {
                    "x": rng.uniform(0, W),
                    "y": rng.uniform(0, H),
                    "speed": rng.uniform(*speed_rng),
                    "sa": rng.uniform(*sway_rng),
                    "sf": rng.uniform(0.5, 1.6),
                    "ph": rng.random() * TAU,
                    "wk": wind_k,
                    "spr": spr,
                    "warm": warm,
                    "r": spr.get_width() / 2,
                }
            )

    add("far", 70, (0.9, 1.6), (90, 150), 0.7, (14, 26), (3, 7), 0.5)
    add("mid", 44, (1.7, 3.0), (150, 215), 0.75, (30, 52), (6, 14), 0.9)
    add("mid", 9, (4.5, 7.0), (200, 235), 1.0, (24, 40), (6, 12), 0.9, crystal=True)
    add("near", 12, (6.0, 11.0), (36, 70), 1.0, (70, 110), (10, 22), 1.6)
    return layers


def make_vignette():
    ys, xs = np.mgrid[0:H, 0:W]
    nx = (xs - W / 2) / (W / 2)
    ny = (ys - H / 2) / (H / 2)
    d = np.sqrt(nx ** 2 * 0.9 + ny ** 2 * 0.75) / 1.05
    a = np.clip((d - 0.5) / 0.7, 0, 1) ** 1.8 * 150
    arr = np.zeros((H, W, 4), dtype=np.uint8)
    arr[..., 0] = 3
    arr[..., 1] = 4
    arr[..., 2] = 10
    arr[..., 3] = a.astype(np.uint8)
    return surf_from_rgba(arr)


def make_cone():
    top = LAMP_GLASS_Y + 30
    bottom = LAMP_BASE + 4
    h = bottom - top
    hw_max = 190
    ys, xs = np.mgrid[0:h, 0:hw_max * 2]
    dx = xs - hw_max
    yy = ys.astype(float)
    hw = 14 + yy * 0.44
    edge = np.clip(1 - np.abs(dx) / hw, 0, 1) ** 1.3
    fall = (1 - yy / h) ** 1.2 * 0.75 + 0.25 * (1 - yy / h)
    inten = edge * fall * 0.22
    rgb = np.clip(inten[..., None] * np.array(LAMP, dtype=float), 0, 255).astype(np.uint8)
    return surf_from_rgb(rgb).convert(), (LAMP_X - hw_max, top)


# --------------------------------------------------------------------------- snowflake (final)
def snowflake_field(grow, size=340):
    """Altı kollu kristal. Mesafe alanı videodaki snowflake.js ile aynı fikir."""
    ys, xs = np.mgrid[-1.15:1.15:size * 1j, -1.15:1.15:size * 1j]
    scale = 0.18 + 0.82 * grow
    x = xs / scale
    y = ys / scale
    radius = np.hypot(x, y)
    sector = math.pi / 3
    ang = np.abs(np.mod(np.arctan2(y, x), sector) - sector / 2)
    px = radius * np.cos(ang)
    py = radius * np.sin(ang)

    plate = 0.15 * grow
    ax = np.abs(x)
    ay = np.abs(y)
    hex_d = np.maximum(ax * 0.8660254 + ay * 0.5, ay) - plate

    arm_len = 0.98 * grow
    width = 0.04 * (1.0 - 0.5 * np.clip(px / 1.05, 0, 1)) + 0.007
    arm = np.maximum(py - width, px - arm_len)
    tip = (px - arm_len) * 0.8660254 + py * 0.5
    arm = np.maximum(arm, tip)

    s3 = 0.8660254
    for i, frac in enumerate((0.42, 0.62, 0.8)):
        origin = arm_len * frac
        qx = px - origin
        qy = py
        bx = qx * 0.5 + qy * s3
        by = np.abs(-qx * s3 + qy * 0.5)
        branch_len = (0.30 - i * 0.07) * grow
        branch_w = 0.016 - i * 0.002
        branch = np.maximum(by - branch_w, bx - branch_len)
        branch = np.where(bx > -0.01, branch, 1.0)
        arm = np.minimum(arm, branch)

    dist = np.minimum(hex_d, arm)
    body = np.clip(-dist * 9.0, 0, 1)
    rim = np.exp(-np.clip(dist, 0, None) * 28.0)
    alpha = np.clip(body * 235 + rim * 150, 0, 255).astype(np.uint8)
    red = np.clip(170 + body * 80, 0, 255).astype(np.uint8)
    green = np.clip(198 + body * 50, 0, 255).astype(np.uint8)
    blue = np.full_like(red, 255)
    image = np.dstack([red, green, blue, alpha])
    surface = pygame.image.frombuffer(np.ascontiguousarray(image).tobytes(), (size, size), "RGBA")
    return surface.copy()


# --------------------------------------------------------------------------- sahne
class Scene:
    def __init__(self):
        rng = random.Random(11)
        self.rng = rng
        self.back = build_back(rng)
        self.front, self.bulbs = build_front(rng)
        self.snow = make_snow(rng)
        self.vignette = make_vignette()
        self.cone, self.cone_pos = make_cone()
        self.wind = 0.0

        # ışık sprite'ları
        self.bulb_glow = [LevelGlow(15, 15, c, 0.9, 2.0, levels=7, lo=0.05) for c in LIGHTS]
        self.star_halo = LevelGlow(50, 50, (255, 214, 120), 0.55, 1.8, levels=6, lo=0.7)
        self.star_flare_h = LevelGlow(62, 2.6, (255, 232, 170), 0.8, 1.0, levels=6, lo=0.5)
        self.star_flare_v = LevelGlow(2.6, 62, (255, 232, 170), 0.8, 1.0, levels=6, lo=0.5)
        self.lamp_halo = LevelGlow(160, 160, LAMP, 0.55, 2.2, levels=6, lo=0.82)
        self.lamp_core = LevelGlow(36, 36, (255, 240, 200), 0.95, 1.6, levels=6, lo=0.8)
        self.lamp_flare = glow_sprite(120, 7, (255, 214, 150), 0.45, 1.2)
        self.lamp_pool = glow_sprite(210, 52, LAMP, 0.42, 1.8)
        self.lamp_pool_core = glow_sprite(90, 22, (255, 226, 160), 0.45, 1.4)

        # yıldızlar
        self.stars = []
        for _ in range(110):
            x = rng.uniform(0, W)
            y = 455 * rng.random() ** 1.4
            if math.hypot(x - MOON[0], y - MOON[1]) < 50:
                continue
            self.stars.append(
                {
                    "x": x,
                    "y": y,
                    "big": rng.random() < 0.12,
                    "ph": rng.random() * TAU,
                    "sp": rng.uniform(0.8, 2.8),
                    "base": rng.uniform(0.4, 1.0),
                }
            )
        self.star_small = LevelGlow(2.3, 2.3, (200, 214, 255), 0.95, 1.2, levels=5)
        self.star_big = LevelGlow(4.5, 4.5, (225, 232, 255), 1.0, 1.4, levels=5)
        self.star_cross_h = LevelGlow(10, 1.2, (170, 190, 255), 0.8, 1.0, levels=5)
        self.star_cross_v = LevelGlow(1.2, 10, (170, 190, 255), 0.8, 1.0, levels=5)

        # zemin parıltıları
        self.glints = []
        for _ in range(55):
            x = rng.uniform(4, W - 4)
            y = rng.uniform(548, 840)
            warm = math.hypot(x - LAMP_X, (y - LAMP_BASE) * 2.2) < 190
            self.glints.append({"x": x, "y": y, "ph": rng.random() * TAU, "sp": rng.uniform(0.6, 1.8), "warm": warm})
        self.glint_cool = LevelGlow(3, 3, (180, 205, 255), 0.9, 1.3, levels=5)
        self.glint_warm = LevelGlow(3, 3, (255, 224, 160), 0.95, 1.3, levels=5)
        self.glint_fx_cool = LevelGlow(7, 1, (180, 205, 255), 0.8, 1.0, levels=5)
        self.glint_fx_warm = LevelGlow(7, 1, (255, 224, 160), 0.85, 1.0, levels=5)
        self.glint_fy_cool = LevelGlow(1, 7, (180, 205, 255), 0.8, 1.0, levels=5)
        self.glint_fy_warm = LevelGlow(1, 7, (255, 224, 160), 0.85, 1.0, levels=5)

        # final
        self.crystals = [snowflake_field(max(k / 40, 0.02)) for k in range(41)]
        self.finale_halo = LevelGlow(215, 215, (90, 150, 255), 0.45, 1.8, levels=8)
        self.veil = pygame.Surface((W, H)).convert()
        self.veil.fill((2, 3, 8))

    # --- kar fiziği
    def update(self, dt, t):
        self.wind = 9 * math.sin(t * 0.23) + 5 * math.sin(t * 0.61 + 1.3) - 3
        for layer in self.snow.values():
            for f in layer:
                f["y"] += f["speed"] * dt
                f["x"] += (self.wind * f["wk"] + math.cos(t * f["sf"] + f["ph"]) * f["sa"]) * dt
                r = f["r"]
                if f["y"] > H + r:
                    f["y"] = -r
                    f["x"] = self.rng.uniform(0, W)
                if f["x"] < -r:
                    f["x"] += W + 2 * r
                elif f["x"] > W + r:
                    f["x"] -= W + 2 * r

    def _draw_snow(self, screen, layer, lit_check=False):
        for f in self.snow[layer]:
            spr = f["spr"]
            if lit_check:
                y = f["y"]
                if y > 190 and abs(f["x"] - LAMP_X) < 20 + 0.45 * (y - 190) and y < LAMP_BASE + 20:
                    spr = f["warm"]
            screen.blit(spr, (f["x"] - spr.get_width() / 2, f["y"] - spr.get_height() / 2))

    def draw(self, screen, t):
        screen.blit(self.back, (0, 0))

        # yıldızlar
        for st in self.stars:
            v = st["base"] * (0.55 + 0.45 * math.sin(t * st["sp"] + st["ph"]))
            pos = (st["x"], st["y"])
            if st["big"]:
                self.star_big.draw(screen, pos, v)
                self.star_cross_h.draw(screen, pos, v)
                self.star_cross_v.draw(screen, pos, v)
            else:
                self.star_small.draw(screen, pos, v)

        self._draw_snow(screen, "far")
        screen.blit(self.front, (0, 0))

        # ağaç ışıkları
        for b in self.bulbs:
            pulse = 0.5 + 0.5 * math.sin(t * b["speed"] + b["phase"])
            pulse = pulse ** 0.8
            pos = (b["x"], b["y"])
            self.bulb_glow[b["ci"]].draw(screen, pos, pulse)
            col = mix(scale_color(LIGHTS[b["ci"]], 0.25), LIGHTS[b["ci"]], 0.45 + 0.55 * pulse)
            pygame.draw.circle(screen, col, (int(pos[0]), int(pos[1])), 2)
            if pulse > 0.8:
                screen.set_at((int(pos[0]), int(pos[1])), (255, 255, 255))

        # tepe yıldızı ışıması
        sv = 0.5 + 0.5 * math.sin(t * 1.6)
        star_pos = (TREE_CX, 100)
        self.star_halo.draw(screen, star_pos, sv)
        self.star_flare_h.draw(screen, star_pos, sv)
        self.star_flare_v.draw(screen, star_pos, 1 - sv * 0.6)

        # lamba: ışık konisi, zemin havuzu, halo
        screen.blit(self.cone, self.cone_pos, special_flags=pygame.BLEND_RGB_ADD)
        screen.blit(
            self.lamp_pool,
            (LAMP_X - self.lamp_pool.get_width() // 2, LAMP_BASE + 6 - self.lamp_pool.get_height() // 2),
            special_flags=pygame.BLEND_RGB_ADD,
        )
        screen.blit(
            self.lamp_pool_core,
            (LAMP_X - self.lamp_pool_core.get_width() // 2, LAMP_BASE + 6 - self.lamp_pool_core.get_height() // 2),
            special_flags=pygame.BLEND_RGB_ADD,
        )
        flicker = 0.6 + 0.2 * math.sin(t * 13.1) + 0.12 * math.sin(t * 7.3 + 1.0) + 0.08 * math.sin(t * 31.0)
        lamp_pos = (LAMP_X, LAMP_GLASS_Y)
        self.lamp_halo.draw(screen, lamp_pos, flicker)
        self.lamp_core.draw(screen, lamp_pos, flicker)
        screen.blit(
            self.lamp_flare,
            (LAMP_X - self.lamp_flare.get_width() // 2, LAMP_GLASS_Y - self.lamp_flare.get_height() // 2),
            special_flags=pygame.BLEND_RGB_ADD,
        )

        # zemin parıltıları
        for g in self.glints:
            v = math.sin(t * g["sp"] + g["ph"])
            if v > 0.8:
                k = (v - 0.8) / 0.2
                pos = (g["x"], g["y"])
                if g["warm"]:
                    self.glint_warm.draw(screen, pos, k)
                    self.glint_fx_warm.draw(screen, pos, k)
                    self.glint_fy_warm.draw(screen, pos, k)
                else:
                    self.glint_cool.draw(screen, pos, k)
                    self.glint_fx_cool.draw(screen, pos, k)
                    self.glint_fy_cool.draw(screen, pos, k)

        self._draw_snow(screen, "mid", lit_check=True)
        self._draw_snow(screen, "near")
        screen.blit(self.vignette, (0, 0))

    def draw_finale(self, screen, cycle):
        if cycle <= 8.0:
            return
        fade = min(1.0, (cycle - 8.0) / 1.3)
        self.veil.set_alpha(int(255 * fade))
        screen.blit(self.veil, (0, 0))

        grow = clamp((cycle - 8.4) / 4.2)
        grow = grow * grow * (3 - 2 * grow)
        key = int(round(grow * 40))
        crystal = self.crystals[key]
        angle = -(cycle - 8.4) * 6.0
        img = pygame.transform.rotozoom(crystal, angle, 1.0)
        center = (W // 2, 385)
        self.finale_halo.draw(screen, center, grow * fade)
        screen.blit(img, img.get_rect(center=center))


def main():
    pygame.init()

    # Pencereyi ekranın ~%90 yüksekliğine göre büyüt (oran korunur, boyutu elle de değiştirilebilir)
    info = pygame.display.Info()
    factor = min(info.current_h * 0.90 / H, info.current_w * 0.95 / W)
    factor = max(1.0, factor)
    window = pygame.display.set_mode((int(W * factor), int(H * factor)), pygame.RESIZABLE)
    pygame.display.set_caption("Kar tanesi")
    window.fill((4, 6, 14))
    pygame.display.flip()

    canvas = pygame.Surface((W, H)).convert()  # sahne her zaman 480x860 çizilir
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("segoeui,helveticaneue,helvetica,arial", 22)
    scene = Scene()
    caption = font.render("One snowflake grows.", True, (214, 220, 230))
    started = pygame.time.get_ticks()

    running = True
    while running:
        dt = min(clock.tick(FPS) / 1000.0, 0.05)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key in (pygame.K_f, pygame.K_F11):
                    pygame.display.toggle_fullscreen()

        t = (pygame.time.get_ticks() - started) / 1000.0
        cycle = t % 14.0
        scene.update(dt, t)
        scene.draw(canvas, t)
        scene.draw_finale(canvas, cycle)

        caption.set_alpha(int(255 * clamp(t / 1.2)))
        canvas.blit(caption, (W // 2 - caption.get_width() // 2, H - 48))

        # canvas'ı pencereye oranı bozmadan sığdır
        ww, wh = window.get_size()
        k = min(ww / W, wh / H)
        fw, fh = max(1, int(W * k)), max(1, int(H * k))
        frame = canvas if (fw, fh) == (W, H) else pygame.transform.smoothscale(canvas, (fw, fh))
        window.fill((0, 0, 0))
        window.blit(frame, ((ww - fw) // 2, (wh - fh) // 2))
        pygame.display.flip()

    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()