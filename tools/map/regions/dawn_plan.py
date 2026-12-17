"""Region pass 1, the Kingdom of the Dawn: the plan, for the user to check before the map changes.

  python tools/map/regions/dawn_plan.py

Writes tools/map/regions/dawn_plan.json (location key -> part) and
Desktop/Kingdom of the Dawn/preview/kingdom_of_the_dawn_archipelago/05_plan.png.
Colour-blind safe: no red vs green, no magenta/purple vs blue; every part is also labelled.
"""
import json, os
from collections import deque
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "..", "base")
OUT = os.path.join(os.path.expanduser("~"), "Desktop", "Kingdom of the Dawn", "preview", "kingdom_of_the_dawn_archipelago")
FX0, FY0, FX1, FY1 = 4050, 80, 5480, 1860           # frame (box miles)
AX0, AY0, AX1, AY1 = 4300, 250, 5480, 1860          # the archipelago frame (islands only inside it)

lab = np.load(os.path.join(BASE, "labels.npz"))["lab"]
J = json.load(open(os.path.join(BASE, "locations.json"), encoding="utf-8"))
L = J["locations"]; N = len(L)
kind = np.array(["none"] + [l["kind"] for l in L])
LANDK = ("land", "volcanic", "mountains", "wasteland")

# --- islands in the archipelago frame (anything not touching the frame's west edge = not mainland)
sub = lab[AY0:AY1, AX0:AX1]
land = np.isin(kind[sub], LANDK)
cl, n = ndimage.label(land)
isl_of = {}                                           # location id -> island number
sizes = {}
for c in range(1, n + 1):
    m = cl == c
    ys, xs = np.where(m)
    if xs.min() == 0 or ys.min() == 0:
        continue
    for i in np.unique(sub[m]):
        isl_of[int(i)] = c
    sizes[c] = int(m.sum())
order = sorted(sizes, key=lambda c: -sizes[c])
GREAT, ARM = order[0], order[1]
loc = {l["id"]: l for l in L}


def island_at(x, y):
    return isl_of.get(int(lab[y, x]))


part = {}
# outer isles: islands whose centre lies south-west of the core (box y > 1150 or x < 4880 below y 1000)
for i, c in isl_of.items():
    l = loc[i]
    if c == GREAT:
        continue
    if c == ARM:
        part[i] = "Forefinger"; continue
    x, y = l["cx"], l["cy"]
    if y > 1120:
        part[i] = "Outer Isles"
    elif x < 5060 and y < 620:
        part[i] = "Forefinger"                        # north-west islets
    elif x > 5150 and y < 520:
        part[i] = "Crown"                             # narrow island off the north-east coast
    elif y > 920 and x < 5120:
        part[i] = "Little"                            # south-west string
    elif x < 4960 and 700 < y < 900:
        part[i] = "Thumb"                             # islet off the western lobe
    else:
        part[i] = "Ring"                              # islands south of the Crown

# great island: grow from seeds over shared borders
ids = [i for i, c in isl_of.items() if c == GREAT]
idset = set(ids)
a, b = sub[:, :-1].ravel(), sub[:, 1:].ravel()
a2, b2 = sub[:-1].ravel(), sub[1:].ravel()
pairs = np.unique(np.stack([np.concatenate([a, a2]), np.concatenate([b, b2])], 1), axis=0)
nb = {i: set() for i in ids}
for p, q in pairs:
    p, q = int(p), int(q)
    if p != q and p in idset and q in idset:
        nb[p].add(q); nb[q].add(p)
SEEDS = {"Crown": (5330, 720), "Middle": (5105, 800), "Thumb": (4975, 735)}
dist, owner = {}, {}
dq = deque()
for name, (x, y) in SEEDS.items():
    s = min(ids, key=lambda i: (loc[i]["cx"] - x) ** 2 + (loc[i]["cy"] - y) ** 2)
    dist[s], owner[s] = 0, name; dq.append(s)
while dq:
    i = dq.popleft()
    for j in nb[i]:
        if j not in dist:
            dist[j] = dist[i] + 1; owner[j] = owner[i]; dq.append(j)
for i in ids:
    part[i] = owner.get(i, "Middle")

# --- Drowned Lands: the sea enclosed by the southern islands (the Outer Isles and the Little Hold), which mark its
# borders; nothing beyond them (user, 2026-12-09: "it should be bounded by islands, which mark its borders, they dont go
# on the other side, just tighten it up"). The polygon is the islands' convex hull, so every corner is an island.
# The whole old peninsula (islands, Drowned Lands, the neck to the mainland) shows as lighter water: dawn_ghost.py.
from scipy.spatial import ConvexHull
_pts = np.array([(loc[i]["cx"], loc[i]["cy"]) for i, q in part.items() if q in ("Outer Isles", "Little")])
_ids = [i for i, q in part.items() if q in ("Outer Isles", "Little")]
_ys, _xs = np.nonzero(np.isin(lab, _ids))
_pp = np.stack([_xs, _ys], 1)
_hull = ConvexHull(_pp)
POLY = [(int(_pp[v, 0]), int(_pp[v, 1])) for v in _hull.vertices]


def inside(x, y, poly):
    c = False
    for k in range(len(poly)):
        (x1, y1), (x2, y2) = poly[k], poly[k - 1]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            c = not c
    return c


for l in L:
    if l["kind"] == "sea" and inside(l["cx"], l["cy"], POLY):
        part[l["id"]] = "Drowned Lands"

# --- Dead Shore: mainland land locations within ~50 mi of the coast facing the islands
fr = lab[FY0:FY1, FX0:FX1]
sea = kind[fr] == "sea"
dsea = ndimage.distance_transform_edt(~sea)
mainland = np.isin(kind[fr], LANDK) & ~np.isin(fr, list(isl_of))
for i in np.unique(fr[mainland]):
    m = fr == i
    l = loc[int(i)]
    if dsea[m].min() <= 2 and dsea[m].mean() < 40 and l["cx"] > 4150:
        part[int(i)] = "Dead Shore"

key_part = {loc[i]["key"]: p for i, p in part.items()}
json.dump({"frame": [FX0, FY0, FX1, FY1], "drowned_polygon": POLY, "parts": key_part},
          open(os.path.join(HERE, "dawn_plan.json"), "w"), indent=0)

# --- picture
COL = {"Crown": (242, 193, 78), "Middle": (250, 250, 245), "Thumb": (224, 123, 57), "Forefinger": (142, 198, 232),
       "Ring": (216, 195, 154), "Little": (120, 90, 50), "Outer Isles": (160, 160, 160),
       "Drowned Lands": (120, 150, 175), "Dead Shore": (95, 88, 80)}
pal = np.zeros((N + 1, 3), np.uint8)
for l in L:
    k = l["kind"]
    pal[l["id"]] = (40, 60, 100) if k == "sea" else (70, 110, 170) if k == "lake" else (205, 198, 175) if k in LANDK else (60, 60, 60)
for i, p in part.items():
    pal[i] = COL[p]
img = pal[fr].astype(np.float32)
bd = np.zeros(fr.shape, bool)
bd[:, 1:] |= fr[:, 1:] != fr[:, :-1]; bd[1:] |= fr[1:] != fr[:-1]
img[bd] *= 0.6
im = Image.fromarray(img.astype(np.uint8))
d = ImageDraw.Draw(im)
F = ImageFont.truetype("arialbd.ttf", 26); S = ImageFont.truetype("arial.ttf", 18)


def label(x, y, t, f=F):
    w = d.textlength(t, font=f)
    d.text((x - FX0 - w / 2, y - FY0 - 12), t, fill=(0, 0, 0), font=f, stroke_width=3, stroke_fill=(255, 255, 255))


for p in COL:
    pts = [(loc[i]["cx"], loc[i]["cy"], loc[i]["area"]) for i, q in part.items() if q == p]
    if p in ("Outer Isles", "Dead Shore", "Drowned Lands") or not pts:
        continue
    w = sum(a for *_, a in pts)
    label(sum(x * a for x, _, a in pts) / w, sum(y * a for _, y, a in pts) / w, p)
label(4730, 1300, "Drowned Lands"); label(4730, 1330, "(shallows)", S)
label(4840, 1500, "Outer Isles")
label(4230, 1050, "Dead Shore")
# the Tower of the Dawn: easternmost point of the Crown's land
crown = [i for i, q in part.items() if q == "Crown" and isl_of.get(i) == GREAT]
ys, xs = np.where(np.isin(lab, crown))
e = np.argmax(xs); tx, ty = int(xs[e]) - 12, int(ys[e])
d.regular_polygon((tx - FX0, ty - FY0, 14), 5, fill=(255, 255, 255), outline=(0, 0, 0))
label(tx - 60, ty + 30, "Tower of the Dawn", S); label(tx - 60, ty + 52, "and the capital", S)
# the drawing's dark blobs
BLOBS = [(5293, 525), (5319, 525), (5313, 574), (5132, 530), (5147, 582), (4991, 643), (4928, 682), (5053, 688),
         (5145, 702), (5169, 712), (5330, 730), (5132, 767), (5262, 803)]
for k, (x, y) in enumerate(BLOBS, 1):
    d.ellipse((x - FX0 - 9, y - FY0 - 9, x - FX0 + 9, y - FY0 + 9), outline=(0, 0, 0), width=3)
counts = {}
for i, p in part.items():
    if loc[i]["kind"] in LANDK:
        counts[p] = counts.get(p, 0) + 1
lines = ["Plan for the Kingdom of the Dawn (1 px = 1 mile). Colours = parts; land counts: "
         + ", ".join(f"{p} {counts[p]}" for p in COL if p in counts),
         "Star = the Tower of the Dawn and the capital. Black circles = the dark blobs on your drawing (to become bays or lakes).",
         f"Drowned Lands = {sum(1 for p in part.values() if p == 'Drowned Lands')} shallow sea zones inside the southern islands. "
         "Dead Shore = the mainland coast facing the islands."]
band = Image.new("RGB", (im.width, 30 + 26 * len(lines)), (255, 255, 255))
db = ImageDraw.Draw(band)
for k, t in enumerate(lines):
    db.text((10, 8 + 26 * k), t, fill=(0, 0, 0), font=S)
out = Image.new("RGB", (im.width, band.height + im.height)); out.paste(band, (0, 0)); out.paste(im, (0, band.height))
out.save(os.path.join(OUT, "05_plan.png"))
print(counts, "drowned", sum(1 for p in part.values() if p == "Drowned Lands"))
