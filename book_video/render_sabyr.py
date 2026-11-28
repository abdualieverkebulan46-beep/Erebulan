#!/usr/bin/env python3
"""
«Ерлер бар» (Мұхаммеджан Тазабек) — «Тоқаевтың сабырлығының ар жағында не бар?»
Instagram Reels үшін 9:16 анимациялық ролик: субтитрлер + процедуралық анимация + синтезделген музыка.

Іске қосу:
    python3 render_sabyr.py              # толық видео -> out/erler_bar_sabyr.mp4
    python3 render_sabyr.py --preview    # әр сахнадан бір кадр -> out/preview/*.png
"""
import math, os, subprocess, sys, wave
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
ASSETS = os.path.join(HERE, "assets")
os.makedirs(OUT, exist_ok=True)

FD = "/usr/share/fonts/truetype/dejavu/"
_fc = {}


def F(name, size):
    k = (name, size)
    if k not in _fc:
        _fc[k] = ImageFont.truetype(FD + name, size)
    return _fc[k]


SERIF_B, SERIF, SANS_B, SANS = "DejaVuSerif-Bold.ttf", "DejaVuSerif.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"

NAVY = (24, 38, 66)
NAVY_L = (52, 74, 112)
GOLD = (196, 146, 52)
GOLD_L = (238, 204, 128)
SKY = (0, 160, 205)
CREAM = (252, 247, 237)
SAND = (216, 172, 92)
GREEN = (112, 168, 92)

PHOTO_CREDIT = "Фото: ҚР Президентінің баспасөз қызметі / Wikimedia Commons, CC BY 4.0"

# ---------------------------------------------------------------- мәтін (сценарий)
SEGMENTS = [
    ("intro", "Сәлем, достар! Бүгін біз Мұхаммеджан Тазабек ағамыздың «Ерлер бар» кітабын талдайтын боламыз."),
    ("topic", "Кітаптың ішінен біз таңдаған тақырып — «Тоқаевтың сабырлығының ар жағында не бар?»"),
    ("hourglass", "Ер азаматтың үлкен қасиеттерінің бірі — күте білу. Істің сәтін күту — әрекетсіздік емес."),
    ("list", "Асықпай жүріп өзіңді жоғалтпау, нәтиже кешіккенде күйіп-піспеу, алдыңнан біреу озып кеткенде "
             "артынан айқайламау, өз уақытың келгенше абыройыңды сақтай білу."),
    ("photo", "Қасым-Жомарт Тоқаевтың ұзақ саяси жолына қарағанда, осы сабыр мен дипломатиялық тәжірибенің "
              "қатар қалыптасқанын көруге болады."),
    ("scales", "Мәмілегерлік — қайшылықты ушықтыра бермей, мемлекеттік мүддені келіссөз бен дипломатия арқылы "
               "қорғауға ұмтылатын өнер. Ал оған тек білім емес, ұстамдылық та керек."),
    ("career", "Тоқаев Сыртқы істер министрі де, Премьер-министр де, Сенат төрағасы да, Біріккен Ұлттар "
               "Ұйымының Женевадағы бөлімшесінің Бас директоры да болды."),
    ("portrait", "Саясаттың талай кезеңінен өтті, бірақ оның қоғамдық бейнесіне омыраулап алға шығу емес, "
                 "байсалдылық пен ұстамдылық көбірек тән болды."),
    ("y2019", "Нәтижесінде 2019 жылы мемлекеттік тізгін ол кісінің қолына өтті."),
    ("fast", "Осы ұзақ жолдың өзі бүгінгі жасқа бір ой салады. Қазіргі заман адамды бәріне тез жеткісі келуге "
             "үйретті: тез танылу, тез баю, қызметте тез өсу, нәтижені тез көру."),
    ("tree", "Ал үлкен өмір кейде адамды баяу дайындайды. Сабыр — кеш қалу емес. "
             "Сабыр — өз уақытың келгенше өзіңді жоғалтпау."),
    ("door", "Кейбір есікті итеріп ашудың қажеті жоқ. Кейде сол есіктің ашылатын күніне өзіңді дайындау керек."),
    ("door2", "Өйткені мүмкіндік ерте келуі міндетті емес. Бірақ мүмкіндік келген кезде оған дайын болу — "
              "адамның өз қолындағы нәрсе."),
    ("sunrise", "Сабырдың мәні де осында шығар: қол қусырып отыруда емес, уақытыңды күте жүріп, "
                "сол уақытқа лайық адам болып қалыптасуда."),
    ("outro", ""),
]

HIGHLIGHT = ("сабыр", "күте", "күту", "ұстамды", "дипломат", "мәмілегер", "уақыт", "мүмкіндік", "дайын",
             "тез", "2019", "абырой", "байсалды", "ерлер", "тоқаев", "баяу")

SUB_FONT = F(SANS_B, 54)
SUB_MAXW = 900
CPS = 13.0  # оқу жылдамдығы: секундына әріп


def seg_duration(kind, text):
    if kind == "outro":
        return 7.0
    return max(5.5, len(text) / CPS + 1.6)


# ---------------------------------------------------------------- көмекші функциялар
def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def ease(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def ease_io(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def rgba(c, a):
    return tuple(c[:3]) + (int(clamp(a) * 255),)


def wrap(text, font, maxw):
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if font.getlength(t) <= maxw or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def paste(base, src, x, y):
    """RGBA src-ты base-ке (x, y) нүктесіне шекарадан шықса да қиып салады."""
    x, y = int(round(x)), int(round(y))
    sx0, sy0 = max(0, -x), max(0, -y)
    sx1, sy1 = min(src.width, W - x), min(src.height, H - y)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    part = src.crop((sx0, sy0, sx1, sy1)) if (sx0, sy0, sx1, sy1) != (0, 0, src.width, src.height) else src
    base.alpha_composite(part, (x + sx0, y + sy0))


def fade(img, a):
    if a >= 0.999:
        return img
    al = img.getchannel("A").point(lambda v: int(v * a))
    img = img.copy()
    img.putalpha(al)
    return img


def glow_sprite(r, col, power=2.2, amax=1.0):
    yy, xx = np.mgrid[-r:r, -r:r]
    dd = np.sqrt(xx * xx + yy * yy) / r
    a = np.clip(1 - dd, 0, 1) ** power * 255 * amax
    arr = np.zeros((2 * r, 2 * r, 4), np.uint8)
    arr[..., 0], arr[..., 1], arr[..., 2] = col
    arr[..., 3] = a.astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def vgrad(w, h, top, bot):
    t = np.linspace(0, 1, h)[:, None]
    arr = np.zeros((h, w, 3), np.float32)
    for i in range(3):
        arr[..., i] = top[i] + (bot[i] - top[i]) * t
    return Image.fromarray(arr.astype(np.uint8), "RGB").convert("RGBA")


def round_mask(w, h, r):
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, w - 1, h - 1], r, fill=255)
    return m


def shadow_for(w, h, r, blur=22, alpha=70, pad=50):
    s = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    ImageDraw.Draw(s).rounded_rectangle([pad, pad, pad + w, pad + h], r, fill=(40, 30, 20, alpha))
    return s.filter(ImageFilter.GaussianBlur(blur))


def text_c(d, xy, txt, font, col, a=1.0, anchor="mm", **kw):
    d.text(xy, txt, font=font, anchor=anchor, fill=rgba(col, a), **kw)


def spaced(d, cx, y, txt, font, col, a=1.0, sp=8):
    widths = [font.getlength(ch) for ch in txt]
    total = sum(widths) + sp * (len(txt) - 1)
    x = cx - total / 2
    for ch, wd in zip(txt, widths):
        d.text((x, y), ch, font=font, anchor="lm", fill=rgba(col, a))
        x += wd + sp


def ram_horn(d, cx, cy, s, col, w=4, a=1.0):
    """Қошқар мүйіз ою-өрнегінің қарапайым нұсқасы."""
    for side in (-1, 1):
        pts = []
        for i in range(60):
            th = i / 59 * 2.6 * math.pi
            r = s * (1 - th / (3.0 * math.pi))
            pts.append((cx + side * (s * 0.95 - r * math.cos(th)), cy - r * math.sin(th) * 0.9))
        d.line(pts, fill=rgba(col, a), width=w, joint="curve")
    d.line([(cx, cy - s * 0.2), (cx, cy + s * 0.9)], fill=rgba(col, a), width=w)


def ornament_line(d, cx, y, half, col, a=1.0, w=3):
    d.line([(cx - half, y), (cx - 46, y)], fill=rgba(col, a), width=w)
    d.line([(cx + 46, y), (cx + half, y)], fill=rgba(col, a), width=w)
    d.regular_polygon((cx, y, 14), 4, rotation=45, fill=rgba(col, a))
    d.regular_polygon((cx - 30, y, 6), 4, rotation=45, fill=rgba(col, a))
    d.regular_polygon((cx + 30, y, 6), 4, rotation=45, fill=rgba(col, a))


# ---------------------------------------------------------------- алдын ала дайындалатын қабаттар
def build_assets():
    A = {}
    bg = vgrad(W, H, (255, 251, 242), (240, 230, 212))
    sun = glow_sprite(900, (255, 226, 160), power=1.8, amax=0.75)
    bg.alpha_composite(sun, (W // 2 - 900, -700))
    sky = glow_sprite(700, (190, 228, 245), power=2.0, amax=0.35)
    bg.alpha_composite(sky, (-500, H - 900))
    A["bg"] = bg

    # күн сәулелері (кішкентай, кейін үлкейтіледі)
    R = 360
    rays = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    rd = ImageDraw.Draw(rays)
    n = 18
    for i in range(n):
        a0 = i / n * 2 * math.pi
        a1 = a0 + math.pi / n * 0.8
        rd.polygon([(R, R), (R + 2 * R * math.cos(a0), R + 2 * R * math.sin(a0)),
                    (R + 2 * R * math.cos(a1), R + 2 * R * math.sin(a1))], fill=(255, 214, 130, 60))
    m = glow_sprite(R, (255, 255, 255), power=1.2).getchannel("A")
    rays.putalpha(Image.fromarray((np.asarray(rays.getchannel("A"), np.float32) *
                                   np.asarray(m, np.float32) / 255).astype(np.uint8)))
    A["rays"] = rays.filter(ImageFilter.GaussianBlur(4))

    A["glow_gold"] = glow_sprite(260, (255, 215, 130), power=2.0)
    A["glow_white"] = glow_sprite(300, (255, 250, 230), power=1.6)
    A["mote"] = glow_sprite(10, (255, 220, 140), power=1.5)

    # кітап мұқабасы
    bw, bh = 520, 740
    book = Image.new("RGBA", (bw + 120, bh + 120), (0, 0, 0, 0))
    sh = shadow_for(bw + 24, bh, 10, blur=18, alpha=90, pad=40)
    book.alpha_composite(sh, (22, 40))
    bd = ImageDraw.Draw(book)
    ox, oy = 50, 50
    bd.rounded_rectangle([ox + 14, oy + 8, ox + bw + 16, oy + bh - 4], 8, fill=(246, 238, 220))  # беттер
    for k in range(6):
        bd.line([(ox + bw + 4 + k * 2, oy + 16), (ox + bw + 4 + k * 2, oy + bh - 12)], fill=(220, 208, 184), width=1)
    cov = vgrad(bw, bh, (34, 52, 88), (20, 30, 54))
    book.paste(cov, (ox, oy), round_mask(bw, bh, 10))
    bd.rectangle([ox, oy, ox + 22, oy + bh], fill=(16, 24, 44))
    bd.rounded_rectangle([ox + 44, oy + 30, ox + bw - 26, oy + bh - 30], 6, outline=GOLD, width=3)
    bd.rounded_rectangle([ox + 54, oy + 40, ox + bw - 36, oy + bh - 40], 4, outline=rgba(GOLD, 0.5), width=1)
    cx = ox + (bw + 22) // 2
    ram_horn(bd, cx, oy + 150, 60, GOLD, w=4)
    text_c(bd, (cx, oy + 330), "ЕРЛЕР", F(SERIF_B, 86), GOLD_L)
    text_c(bd, (cx, oy + 430), "БАР", F(SERIF_B, 86), GOLD_L)
    ornament_line(bd, cx, oy + 515, 150, GOLD)
    text_c(bd, (cx, oy + 590), "Мұхаммеджан", F(SERIF, 34), CREAM)
    text_c(bd, (cx, oy + 635), "Тазабек", F(SERIF, 34), CREAM)
    A["book"] = book

    # Тоқаевтың суреті
    src = Image.open(os.path.join(ASSETS, "tokayev_portrait.jpg")).convert("RGB")
    A["photo_src"] = src
    pw, ph = 760, 1000
    A["photo_mask"] = round_mask(pw, ph, 36)
    A["photo_shadow"] = shadow_for(pw, ph, 36, blur=26, alpha=80, pad=60)
    cs = 620
    cm = Image.new("L", (cs, cs), 0)
    ImageDraw.Draw(cm).ellipse([0, 0, cs - 1, cs - 1], fill=255)
    A["circle_mask"] = cm
    A["circle_shadow"] = glow_sprite(cs // 2 + 60, (60, 40, 20), power=1.4, amax=0.35)

    # тақырып тақтасы (жоғарғы)
    hd = Image.new("RGBA", (W, 170), (0, 0, 0, 0))
    hdd = ImageDraw.Draw(hd)
    text_c(hdd, (W // 2, 62), "«ЕРЛЕР БАР»", F(SERIF_B, 46), GOLD)
    text_c(hdd, (W // 2, 112), "Мұхаммеджан Тазабек", F(SERIF, 32), NAVY_L)
    ornament_line(hdd, W // 2, 150, 200, GOLD, a=0.8, w=2)
    A["header"] = hd

    # даланың төбелері (күн шығу сахнасы)
    sky_img = vgrad(W, H, (255, 214, 170), (255, 245, 225))
    hills = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    hdr = ImageDraw.Draw(hills)
    layers = [(1180, 60, (222, 190, 160)), (1260, 50, (204, 160, 120)), (1360, 40, (176, 128, 88)),
              (1470, 30, (140, 98, 66))]
    for li, (base, amp, col) in enumerate(layers):
        pts = [(0, H)]
        for x in range(0, W + 21, 20):
            y = base - amp * (0.6 * math.sin(x / 210 + li * 1.7) + 0.4 * math.sin(x / 97 + li * 3.1))
            pts.append((x, y))
        pts.append((W, H))
        hdr.polygon(pts, fill=col + (255,))
    A["sky"] = sky_img
    A["hills"] = hills
    return A


A = None
MOTES = np.random.RandomState(7).rand(70, 4)


# ---------------------------------------------------------------- сахналар
def draw_rays(L, cx, cy, size, ang, a=1.0):
    r = A["rays"].rotate(ang, resample=Image.BILINEAR)
    r = r.resize((size, size), Image.BILINEAR)
    paste(L, fade(r, a), cx - size / 2, cy - size / 2)


def motes(L, gt, a=1.0):
    m = A["mote"]
    for i, (x0, y0, sp, ph) in enumerate(MOTES):
        x = (x0 * W + 30 * math.sin(gt * 0.6 + ph * 6)) % W
        y = (y0 * H - gt * (20 + 40 * sp)) % H
        tw = 0.4 + 0.6 * (0.5 + 0.5 * math.sin(gt * 2 + ph * 9))
        s = int(8 + 14 * sp)
        paste(L, fade(m.resize((2 * s, 2 * s)), a * tw), x - s, y - s)


def sc_intro(L, d, t, dur):
    k = ease(t / 1.6)
    draw_rays(L, W / 2, 760, 1500, t * 6, a=k)
    paste(L, fade(A["glow_gold"], 0.8 * k), W / 2 - 260, 760 - 260)
    s = 0.62 + 0.38 * k
    b = A["book"]
    bb = b.resize((int(b.width * s), int(b.height * s)), Image.BILINEAR)
    fy = 8 * math.sin(t * 1.4)
    paste(L, fade(bb, k), W / 2 - bb.width / 2, 770 - bb.height / 2 + fy + (1 - k) * 120)
    spaced(d, W / 2, 230, "КІТАП ТАЛДАУ", F(SANS_B, 40), GOLD, a=ease((t - 0.6) / 0.8), sp=10)
    ornament_line(d, W / 2, 290, 220 * ease((t - 0.8) / 1.0) + 50, GOLD, a=ease((t - 0.8) / 0.6))


def sc_topic(L, d, t, dur):
    text_c(d, (W / 2, 760), "?", F(SERIF_B, 760), GOLD, a=0.10 * ease(t / 1.0))
    spaced(d, W / 2, 420, "ТАҚЫРЫП", F(SANS_B, 38), GOLD, a=ease(t / 0.6), sp=12)
    lines = ["Тоқаевтың", "сабырлығының", "ар жағында", "не бар?"]
    f = F(SERIF_B, 92)
    for i, ln in enumerate(lines):
        k = ease((t - 0.3 - i * 0.25) / 0.7)
        col = GOLD if "сабыр" in ln else NAVY
        text_c(d, (W / 2, 560 + i * 120 + (1 - k) * 40), ln, f, col, a=k)
    u = ease((t - 1.4) / 1.0)
    d.line([(W / 2 - 300 * u, 1060), (W / 2 + 300 * u, 1060)], fill=rgba(GOLD, 1), width=6)


def sc_hourglass(L, d, t, dur):
    cx, top, bot = W / 2, 330, 1250
    neck = (top + bot) / 2
    hw = 220
    k = ease(t / 0.8)
    paste(L, fade(A["glow_gold"], 0.6 * k), cx - 260, neck - 260)
    p = clamp(0.1 + 0.85 * t / dur)
    hb = neck - top - 30
    # шыны
    d.polygon([(cx - hw, top + 20), (cx + hw, top + 20), (cx + 14, neck), (cx + hw, bot - 20), (cx - hw, bot - 20),
               (cx - 14, neck)], fill=rgba((214, 236, 246), 0.55 * k))
    # жоғарғы құм
    hs = hb * (1 - p) * 0.85
    if hs > 2:
        ww = (hw - 14) * hs / hb + 14
        d.polygon([(cx - ww, neck - hs), (cx + ww, neck - hs), (cx + 10, neck - 4), (cx - 10, neck - 4)],
                  fill=rgba(SAND, k))
    # төменгі үйінді
    hp = hb * p * 0.75
    d.polygon([(cx - hw + 26, bot - 22), (cx + hw - 26, bot - 22), (cx + 40, bot - 22 - hp), (cx - 40, bot - 22 - hp)],
              fill=rgba(SAND, k))
    # ағын
    if p < 0.97:
        d.line([(cx, neck), (cx, bot - 22 - hp)], fill=rgba(SAND, k), width=6)
        for i in range(6):
            yy = neck + ((t * 380 + i * 70) % max(1, (bot - 22 - hp - neck)))
            d.ellipse([cx - 5, yy - 5, cx + 5, yy + 5], fill=rgba(GOLD, k))
    # контур
    d.line([(cx - hw, top + 20), (cx - 14, neck), (cx - hw, bot - 20)], fill=rgba(NAVY, k), width=7, joint="curve")
    d.line([(cx + hw, top + 20), (cx + 14, neck), (cx + hw, bot - 20)], fill=rgba(NAVY, k), width=7, joint="curve")
    for y in (top, bot - 24):
        d.rounded_rectangle([cx - hw - 40, y, cx + hw + 40, y + 24], 10, fill=rgba(GOLD, k))
    for x in (cx - hw - 24, cx + hw + 24):
        d.line([(x, top + 24), (x, bot - 24)], fill=rgba(NAVY, k), width=8)
    spaced(d, W / 2, 250, "КҮТЕ БІЛУ", F(SERIF_B, 64), GOLD, a=ease((t - 0.4) / 0.8), sp=6)


def sc_list(L, d, t, dur):
    spaced(d, W / 2, 290, "САБЫР — БҰЛ...", F(SERIF_B, 62), GOLD, a=ease(t / 0.6), sp=4)
    items = ["Асықпай, өзіңді жоғалтпау", "Нәтиже кешіксе — күйіп-піспеу", "Біреу озса — айқайламау",
             "Абыройыңды сақтай білу"]
    step = (dur - 1.5) / 4
    f = F(SANS_B, 44)
    for i, it in enumerate(items):
        k = ease((t - 0.5 - i * step) / 0.7)
        if k <= 0:
            continue
        y = 420 + i * 210
        x = 90 - (1 - k) * 300
        paste(L, fade(A["card_sh"], k), x - 40, y - 40)
        d.rounded_rectangle([x, y, x + 900, y + 160], 30, fill=rgba((255, 255, 255), 0.92 * k))
        d.ellipse([x + 34, y + 40, x + 114, y + 120], fill=rgba(GOLD, k))
        d.line([(x + 54, y + 82), (x + 70, y + 98), (x + 96, y + 62)], fill=rgba((255, 255, 255), k), width=8,
               joint="curve")
        lines = wrap(it, f, 720)
        for j, ln in enumerate(lines):
            d.text((x + 150, y + 80 + (j - (len(lines) - 1) / 2) * 52), ln, font=f, anchor="lm", fill=rgba(NAVY, k))


def photo_frame(L, d, t, dur, crop, scale_from=1.0, scale_to=1.08):
    pw, ph = 760, 1000
    k = ease(t / 1.0)
    cx, cy = W / 2, 760 + (1 - k) * 160
    src = A["photo_src"]
    x0, y0, x1, y1 = crop
    z = scale_from + (scale_to - scale_from) * clamp(t / dur)
    cw, ch = (x1 - x0) / z, (y1 - y0) / z
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2 - (z - 1) * 120
    im = src.transform((pw, ph), Image.EXTENT, (mx - cw / 2, my - ch / 2, mx + cw / 2, my + ch / 2), Image.BILINEAR)
    im = im.convert("RGBA")
    im.putalpha(A["photo_mask"])
    paste(L, fade(A["photo_shadow"], k), cx - pw / 2 - 60, cy - ph / 2 - 40)
    paste(L, fade(im, k), cx - pw / 2, cy - ph / 2)
    d.rounded_rectangle([cx - pw / 2 - 6, cy - ph / 2 - 6, cx + pw / 2 + 6, cy + ph / 2 + 6], 40,
                        outline=rgba(GOLD, k), width=6)
    return cx, cy, pw, ph, k


def sc_photo(L, d, t, dur):
    cx, cy, pw, ph, k = photo_frame(L, d, t, dur, (100, 120, 1180, 1540))
    kk = ease((t - 0.8) / 0.8)
    f = F(SANS_B, 46)
    name = "Қасым-Жомарт Тоқаев"
    tw = f.getlength(name)
    y = cy + ph / 2 - 10
    d.rounded_rectangle([W / 2 - tw / 2 - 44, y - 46, W / 2 + tw / 2 + 44, y + 46], 46, fill=rgba(NAVY, kk))
    text_c(d, (W / 2, y), name, f, (255, 255, 255), a=kk)
    text_c(d, (W / 2, 210), PHOTO_CREDIT, F(SANS, 22), NAVY_L, a=0.75 * k)


def sc_scales(L, d, t, dur):
    cx, py = W / 2, 560
    k = ease(t / 0.8)
    spaced(d, W / 2, 300, "МӘМІЛЕГЕРЛІК", F(SERIF_B, 70), GOLD, a=k, sp=4)
    paste(L, fade(A["glow_gold"], 0.5 * k), cx - 260, py - 200)
    d.rounded_rectangle([cx - 12, py, cx + 12, 1240], 8, fill=rgba(NAVY, k))
    d.polygon([(cx - 170, 1290), (cx + 170, 1290), (cx + 70, 1220), (cx - 70, 1220)], fill=rgba(NAVY, k))
    ang = 0.32 * math.sin(t * 2.2) * math.exp(-t * 0.45)
    L2 = 330
    ends = []
    for s in (-1, 1):
        ex, ey = cx + s * L2 * math.cos(ang), py + s * L2 * math.sin(ang)
        ends.append((ex, ey))
    d.line([ends[0], ends[1]], fill=rgba(NAVY, k), width=14)
    d.ellipse([cx - 26, py - 26, cx + 26, py + 26], fill=rgba(GOLD, k))
    labels = ["БІЛІМ", "ҰСТАМДЫЛЫҚ"]
    f = F(SANS_B, 38)
    for (ex, ey), lab in zip(ends, labels):
        py2 = ey + 230
        d.line([(ex, ey), (ex - 120, py2)], fill=rgba(NAVY_L, k), width=3)
        d.line([(ex, ey), (ex + 120, py2)], fill=rgba(NAVY_L, k), width=3)
        d.chord([ex - 150, py2 - 70, ex + 150, py2 + 70], 0, 180, fill=rgba(GOLD, k))
        d.ellipse([ex - 12, ey - 12, ex + 12, ey + 12], fill=rgba(GOLD, k))
        text_c(d, (ex, py2 + 120), lab, f, NAVY, a=ease((t - 1.0) / 0.8))


def sc_career(L, d, t, dur):
    spaced(d, W / 2, 270, "ҰЗАҚ ЖОЛ", F(SERIF_B, 66), GOLD, a=ease(t / 0.6), sp=6)
    items = ["Сыртқы істер министрі", "Премьер-министр", "Сенат төрағасы",
             "БҰҰ-ның Женевадағы бөлімшесінің Бас директоры"]
    lx, y0, gap = 150, 420, 230
    u = ease(t / (dur * 0.75))
    d.line([(lx, y0), (lx, y0 + (gap * 3 + 80) * u)], fill=rgba(GOLD, 1), width=6)
    f = F(SANS_B, 42)
    step = (dur - 1.8) / 4
    for i, it in enumerate(items):
        k = ease((t - 0.4 - i * step) / 0.7)
        if k <= 0:
            continue
        y = y0 + i * gap
        d.ellipse([lx - 30, y + 50, lx + 30, y + 110], fill=rgba(NAVY, k))
        text_c(d, (lx, y + 80), str(i + 1), F(SANS_B, 34), (255, 255, 255), a=k)
        x = 220 + (1 - k) * 260
        paste(L, fade(A["card_sh2"], k), x - 40, y - 40)
        d.rounded_rectangle([x, y, x + 800, y + 160], 28, fill=rgba((255, 255, 255), 0.94 * k))
        d.rectangle([x, y + 30, x + 8, y + 130], fill=rgba(GOLD, k))
        lines = wrap(it, f, 720)
        for j, ln in enumerate(lines):
            d.text((x + 40, y + 80 + (j - (len(lines) - 1) / 2) * 50), ln, font=f, anchor="lm", fill=rgba(NAVY, k))


def sc_portrait(L, d, t, dur):
    k = ease(t / 1.0)
    cs = 620
    cx, cy = W / 2, 660
    src = A["photo_src"]
    z = 1 + 0.08 * t / dur
    bx = (300, 120, 1000, 820)
    cw, ch = (bx[2] - bx[0]) / z, (bx[3] - bx[1]) / z
    mx, my = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
    im = src.transform((cs, cs), Image.EXTENT, (mx - cw / 2, my - ch / 2, mx + cw / 2, my + ch / 2),
                       Image.BILINEAR).convert("RGBA")
    im.putalpha(A["circle_mask"])
    sh = A["circle_shadow"]
    paste(L, fade(sh, k), cx - sh.width / 2, cy - sh.height / 2 + 24)
    paste(L, fade(im, k), cx - cs / 2, cy - cs / 2)
    r = cs / 2 + 22
    n = 36
    for i in range(n):
        a0 = (i / n) * 360 + t * 12
        d.arc([cx - r, cy - r, cx + r, cy + r], a0, a0 + 6, fill=rgba(GOLD, k), width=6)
    d.ellipse([cx - cs / 2 - 6, cy - cs / 2 - 6, cx + cs / 2 + 6, cy + cs / 2 + 6], outline=rgba(GOLD, k), width=5)
    f = F(SANS_B, 46)
    for i, (w, col) in enumerate([("БАЙСАЛДЫЛЫҚ", NAVY), ("ҰСТАМДЫЛЫҚ", GOLD)]):
        kk = ease((t - 1.2 - i * 0.9) / 0.7)
        tw = f.getlength(w)
        y = 1080 + i * 120
        d.rounded_rectangle([W / 2 - tw / 2 - 40, y - 46, W / 2 + tw / 2 + 40, y + 46], 46,
                            fill=rgba(col, kk))
        text_c(d, (W / 2, y), w, f, (255, 255, 255), a=kk)
    text_c(d, (W / 2, 1260), PHOTO_CREDIT, F(SANS, 22), NAVY_L, a=0.75 * k)


def sc_2019(L, d, t, dur):
    cx, cy = W / 2, 720
    k = ease(t / 0.8)
    draw_rays(L, cx, cy, 1300, t * 10, a=k)
    paste(L, fade(A["glow_gold"].resize((760, 760)), 0.8 * k), cx - 380, cy - 380)
    rr = 270 * ease(t / 1.0)
    d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=rgba(SKY, 0.95 * k))
    n = 32
    for i in range(n):
        a = i / n * 2 * math.pi + t * 0.2
        r0, r1 = rr + 20, rr + 70 + 14 * math.sin(t * 3 + i)
        d.line([(cx + r0 * math.cos(a), cy + r0 * math.sin(a)), (cx + r1 * math.cos(a), cy + r1 * math.sin(a))],
               fill=rgba(GOLD, k), width=6)
    yr = int(round(1990 + 29 * ease(t / 2.4)))
    text_c(d, (cx, cy + 8), str(yr), F(SERIF_B, 190), (255, 255, 255), a=k)
    kk = ease((t - 2.2) / 0.8)
    spaced(d, W / 2, 1150, "МЕМЛЕКЕТТІК ТІЗГІН", F(SERIF_B, 58), NAVY, a=kk, sp=4)
    ornament_line(d, W / 2, 1230, 260 * kk + 50, GOLD, a=kk)


def sc_fast(L, d, t, dur):
    k = ease(t / 0.6)
    cx, cy, r = W / 2, 360, 130
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=rgba((255, 255, 255), 0.95 * k), outline=rgba(NAVY, k), width=8)
    for i in range(12):
        a = i / 12 * 2 * math.pi
        d.line([(cx + (r - 26) * math.cos(a), cy + (r - 26) * math.sin(a)),
                (cx + (r - 10) * math.cos(a), cy + (r - 10) * math.sin(a))], fill=rgba(NAVY, k), width=5)
    for spd, ln, wd, col in ((9.0, 95, 8, NAVY), (1.2, 65, 10, GOLD)):
        a = t * spd - math.pi / 2
        d.line([(cx, cy), (cx + ln * math.cos(a), cy + ln * math.sin(a))], fill=rgba(col, k), width=wd)
    d.ellipse([cx - 12, cy - 12, cx + 12, cy + 12], fill=rgba(GOLD, k))
    words = ["ТЕЗ ТАНЫЛУ", "ТЕЗ БАЮ", "ТЕЗ ӨСУ", "ТЕЗ НӘТИЖЕ"]
    f = F(SERIF_B, 84)
    for i, w in enumerate(words):
        kk = ease((t - 0.6 - i * (dur - 2.5) / 4) / 0.45)
        if kk <= 0:
            continue
        dirn = 1 if i % 2 == 0 else -1
        x = W / 2 - dirn * (1 - kk) * 900
        y = 640 + i * 160
        col = GOLD if i % 2 else NAVY
        if kk < 0.98:
            for tr in range(5, 0, -1):
                text_c(d, (x - dirn * tr * 50 * (1 - kk), y), w, f, col, a=0.12 * (6 - tr))
        text_c(d, (x, y), w, f, col, a=min(1, kk * 1.5))
    rs = np.random.RandomState(int(t * 10))
    for _ in range(14):
        y = rs.randint(560, 1300)
        x = rs.randint(-200, W)
        d.line([(x, y), (x + rs.randint(120, 380), y)], fill=rgba(NAVY_L, 0.25 * k), width=3)


def branch(d, x, y, ang, ln, depth, g, maxd, bid, leaves):
    if depth >= maxd or g <= depth:
        return
    frac = clamp(g - depth)
    x2 = x + math.cos(ang) * ln * frac
    y2 = y - math.sin(ang) * ln * frac
    d.line([(x, y), (x2, y2)], fill=(120, 84, 56, 255), width=max(3, int((maxd - depth) ** 1.5 * 3)))
    if frac < 1:
        return
    if depth >= maxd - 3:
        leaves.append((x2, y2, bid))
    for kch, da in enumerate((-0.45, 0.40)):
        cid = bid * 2 + kch + 1
        j = ((cid * 9301 + 49297) % 233280) / 233280 - 0.5
        branch(d, x2, y2, ang + da + j * 0.35, ln * (0.72 + j * 0.1), depth + 1, g, maxd, cid, leaves)


def sc_tree(L, d, t, dur):
    k = ease(t / 0.6)
    paste(L, fade(A["glow_gold"].resize((900, 900)), 0.7 * k), W / 2 - 450, 280)
    d.ellipse([W / 2 - 330, 1250, W / 2 + 330, 1330], fill=rgba((190, 160, 110), 0.6 * k))
    g = 0.3 + 6.7 * ease_io(t / (dur * 0.85))
    leaves = []
    branch(d, W / 2, 1290, math.pi / 2, 260, 0, g, 7, 0, leaves)
    lg = clamp(g - 5.2)
    for (x, y, bid) in leaves:
        r = 26 * ease(lg * 1.5)
        if r < 1:
            continue
        sw = 3 * math.sin(t * 1.5 + bid)
        col = GREEN if bid % 5 else (232, 176, 80)
        d.ellipse([x - r + sw, y - r, x + r + sw, y + r], fill=rgba(col, 0.85))
    spaced(d, W / 2, 260, "САБЫР — КЕШ ҚАЛУ ЕМЕС", F(SERIF_B, 54), GOLD, a=ease((t - 0.5) / 0.8), sp=3)


def door(L, d, t, openp, light):
    cx, x0, x1, y0, y1 = W / 2, W / 2 - 170, W / 2 + 170, 430, 1180
    paste(L, fade(A["glow_white"].resize((900, 900)), light), cx - 450, (y0 + y1) / 2 - 450)
    # еденге түскен жарық
    d.polygon([(x0, y1), (x1, y1), (x1 + 330 * light, H - 360), (x0 - 330 * light, H - 360)],
              fill=rgba((255, 222, 150), 0.45 * light))
    # ашық ойық
    d.rectangle([x0, y0, x1, y1], fill=rgba((255, 246, 222), 1))
    for i in range(7):
        yy = y0 + 40 + i * 100
        d.line([(x0 + 20, yy), (x1 - 20, yy - 30)], fill=rgba((255, 214, 140), 0.35 * light), width=10)
    # есік жақтауы
    d.rectangle([x0 - 30, y0 - 30, x1 + 30, y1], outline=rgba(NAVY, 1), width=24)
    ram_horn(d, cx, y0 - 70, 50, GOLD, w=5)
    # есік жапқышы (сол жақтағы топсамен айналады)
    ang = openp * math.radians(78)
    pw = (x1 - x0) * math.cos(ang)
    persp = 40 * math.sin(ang)
    pts = [(x0, y0), (x0 + pw, y0 - persp), (x0 + pw, y1 + persp), (x0, y1)]
    shade = int(20 * math.sin(ang))
    d.polygon(pts, fill=(70 - shade, 96 - shade, 140 - shade, 255))
    if pw > 30:
        ix = 22 * math.cos(ang)
        d.polygon([(x0 + ix, y0 + 40), (x0 + pw - ix, y0 + 40 - persp * 0.9), (x0 + pw - ix, (y0 + y1) / 2 - 20),
                   (x0 + ix, (y0 + y1) / 2 - 20)], outline=rgba(GOLD, 0.8), width=4)
        d.polygon([(x0 + ix, (y0 + y1) / 2 + 20), (x0 + pw - ix, (y0 + y1) / 2 + 20),
                   (x0 + pw - ix, y1 - 40 + persp * 0.9), (x0 + ix, y1 - 40)], outline=rgba(GOLD, 0.8), width=4)
        hx = x0 + pw * 0.85
        d.ellipse([hx - 12, (y0 + y1) / 2 - 12, hx + 12, (y0 + y1) / 2 + 12], fill=rgba(GOLD, 1))


def sc_door(L, d, t, dur):
    openp = 0.32 * ease_io((t - dur * 0.45) / (dur * 0.55))
    door(L, d, t, openp, 0.25 + 0.5 * openp)
    spaced(d, W / 2, 250, "ӨЗІҢДІ ДАЙЫНДА", F(SERIF_B, 60), GOLD, a=ease((t - 0.4) / 0.8), sp=4)


def sc_door2(L, d, t, dur):
    openp = 0.32 + 0.68 * ease_io(t / (dur * 0.6))
    light = 0.4 + 0.6 * openp
    door(L, d, t, openp, light)
    kk = ease((t - 1.2) / 1.0)
    paste(L, fade(A["glow_gold"], 0.8 * kk), W / 2 - 260, 250 - 260)
    spaced(d, W / 2, 250, "МҮМКІНДІК", F(SERIF_B, 76), GOLD, a=kk, sp=8)
    for i in range(10):
        a = i / 10 * 2 * math.pi + t
        r = 220 + 30 * math.sin(t * 2 + i)
        x, y = W / 2 + r * math.cos(a) * 1.2, 800 + r * math.sin(a) * 1.6
        s = 6 + 4 * math.sin(t * 3 + i)
        d.regular_polygon((x, y, s * light), 4, rotation=45, fill=rgba(GOLD, light))


def sc_sunrise(L, d, t, dur):
    k = ease(t / 1.0)
    L.alpha_composite(fade(A["sky"], k))
    p = ease_io(t / (dur * 0.8))
    sy = 1250 - 480 * p
    draw_rays(L, W / 2, sy, 1700, t * 5, a=k * (0.4 + 0.6 * p))
    paste(L, fade(A["glow_gold"].resize((900, 900)), k), W / 2 - 450, sy - 450)
    d.ellipse([W / 2 - 150, sy - 150, W / 2 + 150, sy + 150], fill=rgba((255, 196, 90), k))
    L.alpha_composite(fade(A["hills"], k))
    for i in range(5):
        bx = (t * (60 + i * 8) + i * 170) % (W + 200) - 100
        by = 560 + i * 40 + 10 * math.sin(t * 2 + i)
        wv = 14 * math.sin(t * 7 + i)
        d.line([(bx - 24, by - wv), (bx, by), (bx + 24, by - wv)], fill=rgba(NAVY_L, 0.8 * k), width=4,
               joint="curve")
    spaced(d, W / 2, 250, "САБЫРДЫҢ МӘНІ", F(SERIF_B, 64), NAVY, a=ease((t - 0.6) / 0.8), sp=4)


def sc_outro(L, d, t, dur):
    k = ease(t / 1.0)
    draw_rays(L, W / 2, 620, 1300, t * 6, a=k)
    b = A["book"]
    s = 0.66
    bb = b.resize((int(b.width * s), int(b.height * s)), Image.BILINEAR)
    paste(L, fade(bb, k), W / 2 - bb.width / 2, 640 - bb.height / 2 + 6 * math.sin(t * 1.4))
    f = F(SERIF_B, 64)
    for i, ln in enumerate(["Сабыр — уақытыңа", "лайық адам болу"]):
        kk = ease((t - 0.8 - i * 0.3) / 0.8)
        text_c(d, (W / 2, 1120 + i * 90), ln, f, NAVY if i == 0 else GOLD, a=kk)
    kk = ease((t - 1.8) / 0.8)
    ornament_line(d, W / 2, 1290, 240, GOLD, a=kk)
    text_c(d, (W / 2, 1370), "«Ерлер бар» — Мұхаммеджан Тазабек", F(SERIF, 40), NAVY_L, a=kk)
    text_c(d, (W / 2, 1440), "Кітапты толық оқып шығыңыз!", F(SANS_B, 40), GOLD, a=ease((t - 2.4) / 0.8))
    text_c(d, (W / 2, 1830), PHOTO_CREDIT, F(SANS, 22), NAVY_L, a=0.7 * kk)


SCENES = dict(intro=sc_intro, topic=sc_topic, hourglass=sc_hourglass, list=sc_list, photo=sc_photo,
              scales=sc_scales, career=sc_career, portrait=sc_portrait, y2019=sc_2019, fast=sc_fast,
              tree=sc_tree, door=sc_door, door2=sc_door2, sunrise=sc_sunrise, outro=sc_outro)


# ---------------------------------------------------------------- субтитрлер
def build_timeline():
    tl, t = [], 0.0
    for kind, text in SEGMENTS:
        dur = seg_duration(kind, text)
        chunks = []
        if text:
            words = text.split()
            groups, cur = [], []
            for w in words:
                test = cur + [w]
                if cur and len(wrap(" ".join(test), SUB_FONT, SUB_MAXW)) > 2:
                    groups.append(cur)
                    cur = [w]
                else:
                    cur = test
                if w[-1] in ".!?:»" and len(cur) >= 4 and w != words[-1]:
                    groups.append(cur)
                    cur = []
            if cur:
                groups.append(cur)
            lead, tail = 0.5, 0.4
            total = sum(len(" ".join(g)) for g in groups)
            ct = t + lead
            for g in groups:
                cd = (dur - lead - tail) * len(" ".join(g)) / total
                chunks.append((ct, cd, layout_chunk(g)))
                ct += cd
        tl.append(dict(kind=kind, start=t, dur=dur, chunks=chunks))
        t += dur
    return tl, t


def layout_chunk(words):
    lines = wrap(" ".join(words), SUB_FONT, SUB_MAXW)
    sp = SUB_FONT.getlength(" ")
    lh = 70
    items, wi = [], 0
    for li, ln in enumerate(lines):
        lw = ln.split()
        total = SUB_FONT.getlength(ln)
        x = W / 2 - total / 2
        y = li * lh
        for w in lw:
            ww = SUB_FONT.getlength(w)
            hl = any(h in w.lower() for h in HIGHLIGHT)
            items.append((w, x, y, wi, hl))
            x += ww + sp
            wi += 1
    width = max(SUB_FONT.getlength(ln) for ln in lines)
    return dict(items=items, n=wi, width=width, height=len(lines) * lh)


def draw_subs(img, d, gt, chunks):
    for (ct, cd, c) in chunks:
        if not (ct - 0.05 <= gt < ct + cd):
            continue
        lt = gt - ct
        a = clamp(lt / 0.18) * clamp((cd - lt) / 0.15)
        cy = 1600
        top = cy - c["height"] / 2
        pw, ph = c["width"] + 90, c["height"] + 56
        d.rounded_rectangle([W / 2 - pw / 2 + 6, top - 28 + 10, W / 2 + pw / 2 + 6, top - 28 + ph + 10], 34,
                            fill=(60, 40, 20, int(28 * a)))
        d.rounded_rectangle([W / 2 - pw / 2, top - 28, W / 2 + pw / 2, top - 28 + ph], 34,
                            fill=(255, 255, 255, int(236 * a)))
        d.rounded_rectangle([W / 2 - pw / 2, top - 28, W / 2 - pw / 2 + 10, top - 28 + ph], 5,
                            fill=rgba(GOLD, a))
        per = min(0.16, cd * 0.55 / max(1, c["n"]))
        for (w, x, y, wi, hl) in c["items"]:
            k = ease((lt - wi * per) / 0.28)
            if k <= 0:
                continue
            col = GOLD if hl else NAVY
            d.text((x, top + y + 35 + (1 - k) * 16), w, font=SUB_FONT, anchor="lm", fill=rgba(col, k * a))


# ---------------------------------------------------------------- кадр
def render_frame(gt, tl, total):
    img = A["bg"].copy()
    d0 = ImageDraw.Draw(img)
    motes(img, gt, a=0.8)
    for seg in tl:
        s, e = seg["start"], seg["start"] + seg["dur"]
        if not (s - 0.01 <= gt < e + 0.5):
            continue
        lt = gt - s
        if lt < 0:
            continue
        fa = clamp(lt / 0.5) * clamp((seg["dur"] + 0.5 - lt) / 0.5) if seg["kind"] != "outro" else clamp(lt / 0.5)
        if fa <= 0:
            continue
        L = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(L)
        SCENES[seg["kind"]](L, d, lt, seg["dur"])
        img.alpha_composite(fade(L, fa))
    cur = next((s for s in tl if s["start"] <= gt < s["start"] + s["dur"]), tl[-1])
    if cur["kind"] not in ("intro", "outro", "sunrise"):
        ha = clamp((gt - tl[1]["start"]) / 0.8)
        paste(img, fade(A["header"], ha), 0, 30)
    S = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw_subs(S, ImageDraw.Draw(S), gt, cur["chunks"])
    img.alpha_composite(S)
    d = ImageDraw.Draw(img)
    # прогресс жолағы
    d.rectangle([0, H - 10, W * gt / total, H], fill=rgba(GOLD, 0.9))
    return img.convert("RGB")


# ---------------------------------------------------------------- музыка
def music(path, dur, sr=44100):
    n = int(dur * sr)
    out = np.zeros(n, np.float32)
    bpm = 72
    beat = 60 / bpm
    # D-A-Bm-G (I-V-vi-IV)
    prog = [(50, [62, 66, 69]), (45, [61, 64, 69]), (47, [62, 66, 71]), (43, [62, 67, 71])]
    chord_len = 4 * beat
    tt = np.arange(n) / sr

    def hz(m):
        return 440 * 2 ** ((m - 69) / 12)

    # пэд
    for ci in range(int(dur / chord_len) + 1):
        root, notes = prog[ci % 4]
        s0 = int(ci * chord_len * sr)
        ln = int((chord_len + 1.5) * sr)
        s1 = min(n, s0 + ln)
        if s0 >= n:
            break
        tl = np.arange(s1 - s0) / sr
        env = np.minimum(1, tl / 1.2) * np.clip((chord_len + 1.5 - tl) / 1.5, 0, 1)
        sig = np.zeros_like(tl)
        for m in notes:
            f = hz(m - 12)
            for det in (-0.6, 0.6):
                sig += np.sin(2 * np.pi * (f + det) * tl) * 0.05
                sig += np.sin(2 * np.pi * 2 * (f + det) * tl) * 0.012
        sig += np.sin(2 * np.pi * hz(root - 12) * tl) * 0.10
        out[s0:s1] += sig * env
    # пианино арпеджиосы
    rs = np.random.RandomState(3)
    pat = [0, 1, 2, 1, 2, 3, 2, 1]
    step = beat / 2
    i = 0
    while True:
        st = 2.0 + i * step
        if st > dur - 4:
            break
        ci = int(st / chord_len) % 4
        root, notes = prog[ci]
        tones = notes + [notes[0] + 12]
        m = tones[pat[i % 8]] + (12 if (i // 16) % 2 and rs.rand() < 0.3 else 0)
        vel = 0.10 + 0.05 * (i % 4 == 0) + rs.rand() * 0.02
        s0 = int(st * sr)
        ln = int(2.4 * sr)
        s1 = min(n, s0 + ln)
        tl = np.arange(s1 - s0) / sr
        f = hz(m)
        env = np.exp(-tl * 2.2) * np.minimum(1, tl / 0.005)
        sig = (np.sin(2 * np.pi * f * tl) + 0.35 * np.sin(2 * np.pi * 2 * f * tl) * np.exp(-tl * 3)
               + 0.12 * np.sin(2 * np.pi * 3 * f * tl) * np.exp(-tl * 5))
        out[s0:s1] += sig * env * vel
        i += 1
    fi, fo = int(2.5 * sr), int(5 * sr)
    out[:fi] *= np.linspace(0, 1, fi)
    out[-fo:] *= np.linspace(1, 0, fo)
    out /= max(1e-6, np.abs(out).max()) / 0.8
    raw = path + ".raw.wav"
    with wave.open(raw, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((out * 32767).astype(np.int16).tobytes())
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-af",
                    "aecho=0.8:0.6:90|170:0.30|0.18,loudnorm=I=-18:TP=-2:LRA=11", "-ar", "44100", "-ac", "2", path],
                   check=True)
    os.remove(raw)


# ---------------------------------------------------------------- іске қосу
def main():
    global A
    A = build_assets()
    A["card_sh"] = shadow_for(900, 160, 30, blur=16, alpha=45, pad=40)
    A["card_sh2"] = shadow_for(800, 160, 28, blur=16, alpha=45, pad=40)
    tl, total = build_timeline()
    print(f"Ұзақтығы: {total:.1f} с, сахналар: {len(tl)}")

    if "--preview" in sys.argv:
        pdir = os.path.join(OUT, "preview")
        os.makedirs(pdir, exist_ok=True)
        for i, seg in enumerate(tl):
            gt = seg["start"] + seg["dur"] * 0.6
            render_frame(gt, tl, total).save(os.path.join(pdir, f"{i:02d}_{seg['kind']}.png"))
        print("preview ->", pdir)
        return

    wav = os.path.join(OUT, "_music.wav")
    music(wav, total)
    path = os.path.join(OUT, "erler_bar_sabyr.mp4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-i", wav, "-c:v", "libx264", "-preset", "medium", "-crf", "20",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    nf = int(total * FPS)
    for fi in range(nf):
        p.stdin.write(render_frame(fi / FPS, tl, total).tobytes())
        if fi % 300 == 0:
            print(f"  {fi}/{nf}", flush=True)
    p.stdin.close()
    p.wait()
    os.remove(wav)
    print("Дайын:", path)


if __name__ == "__main__":
    main()
