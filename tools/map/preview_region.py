"""Close-up previews of one region for a region pass (colour-blind safe: no red/green, no magenta/blue).

  python tools/map/preview_region.py <name> <x0> <y0> <x1> <y1> [--zoom 2] [--wide x0 y0 x1 y1]

Box in base/ (box) miles. Writes to Desktop/Kingdom of the Dawn/preview/<name>/:
  01_your_map.png    your drawing (source/image0.jpg), same frame
  02_locations.png   locations, coloured by kind, key numbers on land
  03_relief.png      the saved base relief, shaded, with location borders
  04_wider_view.png  (with --wide) locations in a larger frame, the close-up frame outlined
"""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "base")
OUTROOT = os.path.join(os.path.expanduser("~"), "Desktop", "Kingdom of the Dawn", "preview")
SEA = 5466

args = sys.argv[1:]
zoom = 2
if "--zoom" in args:
    i = args.index("--zoom"); zoom = int(args[i + 1]); del args[i:i + 2]
wide = None
if "--wide" in args:
    i = args.index("--wide"); wide = tuple(int(v) for v in args[i + 1:i + 5]); del args[i:i + 5]
name = args[0]; x0, y0, x1, y1 = (int(v) for v in args[1:5])
OUT = os.path.join(OUTROOT, name); os.makedirs(OUT, exist_ok=True)

lab = np.load(os.path.join(BASE, "labels.npz"))["lab"]
J = json.load(open(os.path.join(BASE, "locations.json"), encoding="utf-8"))
L = J["locations"]; N = len(L); MI = J["mi_per_picture_px"]
tan = np.load(os.path.join(BASE, "ground.npz"))["tan"]
KCOL = {"land": (225, 210, 165), "volcanic": (125, 105, 95), "mountains": (205, 85, 70), "wasteland": (192, 192, 188),
        "impassable forest": (100, 88, 78), "impassable ridge": (78, 78, 78), "edge wall": (50, 50, 50),
        "lake": (70, 110, 170), "sea": (40, 60, 100)}
rng = np.random.default_rng(3)
pal = np.zeros((N + 1, 3), np.float32)
for l in L:
    jit = 1 + rng.uniform(-0.07, 0.07)
    pal[l["id"]] = np.clip(np.array(KCOL[l["kind"]], np.float32) * jit, 0, 255)
pal = pal.astype(np.uint8)
try:
    FONT = ImageFont.truetype("arialbd.ttf", 22); SMALL = ImageFont.truetype("arial.ttf", 18)
    TINY = ImageFont.truetype("arial.ttf", 11)
except OSError:
    FONT = SMALL = TINY = ImageFont.load_default()


def borders(s):
    b = np.zeros(s.shape, bool)
    b[:, 1:] |= s[:, 1:] != s[:, :-1]; b[1:] |= s[1:] != s[:-1]
    return b


def up(a, z):
    return np.repeat(np.repeat(a, z, 0), z, 1)


def band(img, title, lines):
    h = 40 + 26 * len(lines)
    out = Image.new("RGB", (max(img.width, 900), h + img.height), (255, 255, 255))
    d = ImageDraw.Draw(out)
    d.text((12, 8), title, fill=(0, 0, 0), font=FONT)
    for i, t in enumerate(lines):
        d.text((12, 40 + 26 * i), t, fill=(0, 0, 0), font=SMALL)
    out.paste(img, (0, h))
    return out


def locations(bx, z, numbers):
    X0, Y0, X1, Y1 = bx
    s = up(lab[Y0:Y1, X0:X1], z)
    img = pal[s].astype(np.float32)
    img[borders(s)] *= 0.5
    im = Image.fromarray(img.astype(np.uint8))
    if numbers:
        d = ImageDraw.Draw(im)
        for l in L:
            if l["kind"] in ("land", "volcanic", "mountains") and X0 <= l["cx"] < X1 and Y0 <= l["cy"] < Y1:
                t = str(int(l["key"].split("_")[1]))
                x, y = (l["cx"] - X0) * z, (l["cy"] - Y0) * z
                w = d.textlength(t, font=TINY)
                d.text((x - w / 2, y - 6), t, fill=(0, 0, 0), font=TINY)
    return im, s


def counts(bx):
    X0, Y0, X1, Y1 = bx
    ids = np.unique(lab[Y0:Y1, X0:X1]); ids = ids[ids > 0]
    k = {}
    for i in ids:
        kk = L[i - 1]["kind"]; k[kk] = k.get(kk, 0) + 1
    land = sum(k.get(x, 0) for x in ("land", "volcanic", "mountains"))
    return (f"{land} land locations, {k.get('wasteland', 0)} wasteland, {k.get('lake', 0)} lakes, "
            f"{k.get('sea', 0)} sea zones in view (counting those cut by the frame)")


bx = (x0, y0, x1, y1)
W, H = x1 - x0, y1 - y0
frame = f"{W} x {H} miles; 1 mile = {zoom} px here"

# 01 your drawing
src = Image.open(os.path.join(HERE, "source", "image0.jpg")).convert("RGB")
px0, py0 = (x0 - 160) / MI, (y0 - 160) / MI
px1, py1 = (x1 - 160) / MI, (y1 - 160) / MI
crop = src.crop((int(px0), int(py0), int(np.ceil(px1)), int(np.ceil(py1)))).resize((W * zoom, H * zoom), Image.LANCZOS)
band(crop, f"{name}: your map", [frame + " (your drawing, enlarged, so it looks soft)"]).save(os.path.join(OUT, "01_your_map.png"))

# 02 locations
im, s = locations(bx, zoom, True)
band(im, f"{name}: locations", [frame, counts(bx) + "; numbers = location keys (kotd_NNNNN)",
                                "beige land, red mountains, grey wasteland, dark grey impassable, light blue lakes, dark blue sea"]
     ).save(os.path.join(OUT, "02_locations.png"))

# 03 relief
h = np.load(os.path.join(BASE, "terrain.npz"))["h"][y0:y1, x0:x1].astype(np.float32)
from scipy.ndimage import zoom as nzoom
hz = nzoom(h, zoom, order=3)
gy, gx = np.gradient(hz)
shade = np.clip(0.75 + (-gx + gy) * 0.004 * zoom, 0.35, 1.25)
t = np.clip((hz - SEA) / 26000, 0, 1)
landc = np.stack([0.80 - 0.30 * t + 0.15 * t ** 3, 0.76 - 0.36 * t + 0.20 * t ** 3, 0.60 - 0.28 * t + 0.30 * t ** 3], -1)
d = np.clip((SEA - hz) / 3600, 0, 1)
seac = np.stack([0.30 - 0.20 * d, 0.48 - 0.30 * d, 0.62 - 0.30 * d], -1)
rgb = np.where((hz > SEA)[..., None], landc * shade[..., None], seac)
rgb[borders(s)] *= 0.8
band(Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)), f"{name}: relief",
     [frame, "lit from the top left; light = low, dark brown = high, pale = peaks; sea darker with depth; faint lines = location borders"]
     ).save(os.path.join(OUT, "03_relief.png"))

# 04 wider view
if wide:
    im, _ = locations(wide, 1, False)
    d = ImageDraw.Draw(im)
    d.rectangle([x0 - wide[0], y0 - wide[1], x1 - wide[0], y1 - wide[1]], outline=(255, 255, 255), width=3)
    band(im, f"{name}: wider view", [f"{wide[2] - wide[0]} x {wide[3] - wide[1]} miles; 1 mile = 1 px; white frame = the close-ups",
                                     counts(wide)]).save(os.path.join(OUT, "04_wider_view.png"))
print("written to", OUT)
