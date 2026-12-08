"""Kingdom of the Dawn: previews of the generated map for the user (colour-blind safe: no red/green, no magenta/blue).

Usage: python preview.py <world dir> <out dir>
Writes: 00_overview_terrain.png, 00_overview_density.png and one close-up per major region (1 px = 1 mile).
"""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

WORLD, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
G = np.load(os.path.join(WORLD, "ground.npz"))
lab = np.load(os.path.join(WORLD, "labels.npz"))["lab"]
J = json.load(open(os.path.join(WORLD, "locations.json"), encoding="utf-8"))
MI = J["mi_per_picture_px"]; M = 160
L = J["locations"]; N = len(L)
tan = G["tan"]
KCOL = {"land": (225, 210, 165), "volcanic": (125, 105, 95), "mountains": (205, 85, 70), "wasteland": (192, 192, 188),
        "impassable forest": (100, 88, 78), "impassable ridge": (78, 78, 78), "edge wall": (50, 50, 50),
        "lake": (70, 110, 170), "sea": (40, 60, 100)}
LEGEND = [("land", "land"), ("land", "tan zone"), ("volcanic", "volcanic (harsh)"), ("mountains", "mountains (passable)"),
          ("impassable ridge", "impassable ridge"), ("impassable forest", "impassable forest"),
          ("wasteland", "wasteland"), ("edge wall", "edge wall (impassable)"), ("lake", "lake"), ("sea", "sea")]
rng = np.random.default_rng(3)
pal = np.zeros((N + 1, 3), np.float32)
for l in L:
    c = np.array(KCOL[l["kind"]], np.float32)
    jit = 1 + rng.uniform(-0.06, 0.06) if l["kind"] not in ("sea", "lake") else 1 + rng.uniform(-0.1, 0.1)
    pal[l["id"]] = np.clip(c * jit, 0, 255)
# the tan zone: land locations mostly inside it get a straw tint
tan_share = ndimage.mean(tan, lab, np.arange(1, N + 1))
for l in L:
    if l["kind"] == "land" and tan_share[l["id"] - 1] > 0.5:
        pal[l["id"]] = np.array((238, 214, 130), np.float32) * (1 + rng.uniform(-0.05, 0.05))
pal = pal.astype(np.uint8)
# density colours as on sheet 03 (by the location's actual size)
dpal = np.zeros((N + 1, 3), np.uint8)
for l in L:
    if l["kind"] in ("land", "volcanic", "mountains"):
        a = l["area"]
        dpal[l["id"]] = (255, 215, 0) if a < 450 else (245, 245, 240) if a < 750 else (0, 80, 255) if a < 1700 else (230, 0, 0)
    else:
        dpal[l["id"]] = KCOL[l["kind"]] if l["kind"] in ("sea", "lake") else (120, 120, 120)

try:
    FONT = ImageFont.truetype("arialbd.ttf", 22); SMALL = ImageFont.truetype("arial.ttf", 18)
except OSError:
    FONT = SMALL = ImageFont.load_default()


def render(s, palette):
    img = palette[s].astype(np.float32)
    b = np.zeros(s.shape, bool)
    b[:, 1:] |= s[:, 1:] != s[:, :-1]; b[1:] |= s[1:] != s[:-1]
    img[b] *= 0.55
    img[s == 0] = 0
    return img.astype(np.uint8)


def with_band(img, title, lines, legend=True):
    h = 40 + 26 * len(lines) + (62 if legend else 0)
    band = Image.new("RGB", (max(img.shape[1], 1300), h), (255, 255, 255))
    d = ImageDraw.Draw(band)
    d.text((12, 8), title, fill=(0, 0, 0), font=FONT)
    for i, t in enumerate(lines):
        d.text((12, 40 + 26 * i), t, fill=(0, 0, 0), font=SMALL)
    if legend:
        x, y = 12, 40 + 26 * len(lines) + 6
        for k, name in LEGEND:
            col = (238, 214, 130) if name == "tan zone" else KCOL[k]
            w = d.textlength(name, font=SMALL) + 40
            if x + w > band.width - 10:
                x, y = 12, y + 28
            d.rectangle([x, y, x + 24, y + 20], fill=col, outline=(0, 0, 0)); d.text((x + 30, y), name, fill=(0, 0, 0), font=SMALL)
            x += w + 10
    out = Image.new("RGB", (band.width, h + img.shape[0]), (255, 255, 255))
    out.paste(band, (0, 0)); out.paste(Image.fromarray(img), (0, h))
    return out


def label_points(im, h0, pts):
    d = ImageDraw.Draw(im)
    for (x, y, t) in pts:
        d.text((x, y + h0), t, fill=(0, 0, 0), font=FONT, stroke_width=3, stroke_fill=(255, 255, 255))


# counts for the band
kc = {}
for l in L:
    kc[l["kind"]] = kc.get(l["kind"], 0) + 1
land_n = sum(kc.get(k, 0) for k in ("land", "volcanic", "mountains"))
summary = (f"{land_n:,} playable land locations ({kc.get('land', 0):,} land, {kc.get('volcanic', 0):,} volcanic, {kc.get('mountains', 0):,} mountains); "
           f"{kc.get('wasteland', 0):,} wasteland; {kc.get('impassable ridge', 0) + kc.get('impassable forest', 0) + kc.get('edge wall', 0):,} impassable; "
           f"{kc.get('sea', 0):,} sea zones; {kc.get('lake', 0):,} lakes")

S = 3
s = lab[::S, ::S]
im = with_band(render(s, pal), "Kingdom of the Dawn - whole map (1 px here = 3 miles)",
               [summary, "The world is 5,860 x 3,665 miles, core at Berlin's height on the 16,384 x 8,192 map. "
                         "Grey band round the edge = the wall where you drew mountain wall / land to fill later."])
im.save(os.path.join(OUT, "00_overview_terrain.png"))
im = with_band(render(s, dpal), "Kingdom of the Dawn - location sizes (compare with your sheet 03)",
               [summary, "Yellow: under 450 sq mi (dense)   White: 450-750 (normal)   Blue: 750-1,700 (sparse)   "
                         "Red: over 1,700 (very sparse)   Grey: wasteland and impassable"], legend=False)
im.save(os.path.join(OUT, "00_overview_density.png"))

# close-ups: picture px boxes (x0, y0, x1, y1) on image0.jpg
REGIONS = [
    ("01_far_north_west", "Far north-west: the dark castle and the golden palace", (0, 0, 430, 300)),
    ("02_north_western_isles", "North-western isles", (120, 240, 580, 560)),
    ("03_western_landmass_north", "Western landmass, north", (0, 300, 360, 640)),
    ("04_western_landmass_south", "Western landmass, south: the impassable forest and the volcano", (0, 560, 380, 992)),
    ("05_fleur_de_lis_and_great_forest", "West coast of the central land (fleur-de-lis) and the great forest", (420, 170, 900, 560)),
    ("06_germanic_north", "The Germanic north", (640, 0, 1210, 330)),
    ("07_slavic_east", "The Slavic east (eagles)", (950, 150, 1460, 480)),
    ("08_laurel_coast_and_inland_sea", "The laurel coast and the inland sea", (640, 400, 1110, 700)),
    ("09_southern_isles_and_bull_island", "The southern isles and the bull island", (440, 500, 900, 800)),
    ("10_south_east_and_tan_zone", "The south-east: Germanic south, the tan zone", (870, 470, 1330, 800)),
    ("11_south_and_wasteland", "The south: the southern land and its wasteland", (500, 700, 1200, 992)),
    ("12_south_east_coast_and_islands", "South-east coast and islands", (1130, 700, 1586, 992)),
    ("13_north_eastern_archipelago", "North-eastern archipelago", (1200, 0, 1586, 440)),
    ("14_far_eastern_islands", "Far-eastern islands", (1360, 360, 1586, 992)),
]
for fn, title, (x0, y0, x1, y1) in REGIONS:
    X0, Y0 = int(M + x0 * MI), int(M + y0 * MI)
    X1, Y1 = int(M + x1 * MI), int(M + y1 * MI)
    if x0 == 0: X0 = 0
    if y0 == 0: Y0 = 0
    if x1 >= 1586: X1 = lab.shape[1]
    if y1 >= 992: Y1 = lab.shape[0]
    sub = lab[Y0:Y1, X0:X1]
    ids = np.unique(sub); ids = ids[ids > 0]
    kinds = {}
    for i in ids:
        k = L[i - 1]["kind"]; kinds[k] = kinds.get(k, 0) + 1
    ln = sum(kinds.get(k, 0) for k in ("land", "volcanic", "mountains"))
    im = with_band(render(sub, pal), f"{title}  (1 px = 1 mile; {X1 - X0:,} x {Y1 - Y0:,} miles)",
                   [f"{ln:,} playable land locations in view, {kinds.get('wasteland', 0):,} wasteland, "
                    f"{kinds.get('impassable ridge', 0) + kinds.get('impassable forest', 0) + kinds.get('edge wall', 0):,} impassable, "
                    f"{kinds.get('sea', 0):,} sea zones, {kinds.get('lake', 0):,} lakes (locations cut by the frame count too)"])
    im.save(os.path.join(OUT, fn + ".png"))
    print("written", fn, im.size)
