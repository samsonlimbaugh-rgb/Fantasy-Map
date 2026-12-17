"""The old cities of the Dawn (user, 2026-12-09: "we need to build cities across the main chain of islands, it was once
an urban and advanced civilization"; 25 towns and 4 cities "fit").

  python tools/map/regions/dawn_cities.py --preview   (picture only)
  python tools/map/regions/dawn_cities.py             (writes regions/dawn_cities.json, read by dawn_rules.py)

The main chain: the great island and the large island beside it. Cities: Agarzal (already one), and the Hold seats on
the chain (the fortress-cities of the Fingers); the Tower stays a town (user). Towns: the other seats on the chain,
then old towns spread evenly along it (the widest spacing that fits 25), on the best ground (flat or farmland first, then the coast,
never the mountains). Their people stay few: these are the half-empty white cities of the synopsis.
"""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
TM = os.path.join(HERE, "..")
OUT = os.path.join(os.path.expanduser("~"), "Desktop", "Kingdom of the Dawn", "preview", "cities")
N_CITIES, N_TOWNS, SPACING = 4, 25, 70.0      # spacing: start wide, narrowed until 25 towns fit (an even spread)

J = json.load(open(os.path.join(TM, "base", "locations.json"), encoding="utf-8")); L = J["locations"]
lab = np.load(os.path.join(TM, "base", "labels.npz"))["lab"]
O = json.load(open(os.path.join(HERE, "dawn_overrides.json"), encoding="utf-8"))
OV, DWN = O["locations"], O["countries"]["DWN"]
K = {l["key"]: l["id"] for l in L}; KEY = {l["id"]: l["key"] for l in L}
kind = np.array(["none"] + [l["kind"] for l in L])
names = {k: v.get("name", k) for k, v in OV.items()}

own = np.isin(lab, [K[k] for k in DWN["keys"]])
cc, n = ndimage.label(own)
sz = np.bincount(cc.ravel()); sz[0] = 0
chain_ids = set(np.argsort(-sz)[:2])
chain = set()
for j in chain_ids:
    chain |= {KEY[i] for i in np.unique(lab[cc == j]) if i}
cy, cx = [np.asarray(v) for v in zip(*ndimage.center_of_mass(np.ones_like(lab), lab, np.arange(1, len(L) + 1)))]
pos = {k: (cx[K[k] - 1], cy[K[k] - 1]) for k in chain}
water = np.isin(kind, ["sea", "lake"])
coastal = {k for k in chain if water[lab[np.clip(int(pos[k][1]) - 12, 0, None):int(pos[k][1]) + 13,
                                          np.clip(int(pos[k][0]) - 12, 0, None):int(pos[k][0]) + 13]].any()}

TOPO = json.load(open(os.path.join(TM, "base", "terrain_topo.json"), encoding="utf-8"))
topo_of = {k: OV.get(k, {}).get("topography") or TOPO.get(k, "hills") for k in chain}

TOWER, AGAR = "kotd_01041", "kotd_01222"
SEATS = [k for k, v in OV.items() if v.get("name") in ("Lagamal", "Namtar", "Adar", "Mamit", "Azag")]
chain_seats = [k for k in SEATS if k in chain]
cities = [AGAR] + chain_seats[:N_CITIES - 1]
towns = [TOWER] + [k for k in chain_seats[N_CITIES - 1:]]


def score(k):
    o = OV.get(k, {})
    s = {"farmland": 3.0, "grasslands": 2.0, "woods": 1.0, "sparse": 0.5}.get(o.get("vegetation"), 1.0)
    s += 1.5 if k in coastal else 0
    s += 2.0 * o.get("pop", 0.35)
    return s


picked = cities + towns
cand = sorted((k for k in chain if k not in picked and topo_of[k] != "mountains"), key=lambda k: -score(k))
sp = SPACING
base_towns = list(towns)
while True:                                         # the widest spacing at which all 25 towns fit
    towns, picked = list(base_towns), cities + base_towns
    for k in cand:
        if len(towns) >= N_TOWNS:
            break
        if all((pos[k][0] - pos[q][0]) ** 2 + (pos[k][1] - pos[q][1]) ** 2 >= sp * sp for q in picked):
            towns.append(k); picked.append(k)
    if len(towns) >= N_TOWNS:
        break
    sp *= 0.95
while len(towns) < N_TOWNS:
    added = False
    for k in cand:
        if k in picked:
            continue
        if all((pos[k][0] - pos[q][0]) ** 2 + (pos[k][1] - pos[q][1]) ** 2 >= sp * sp for q in picked):
            towns.append(k); picked.append(k); added = True
            if len(towns) >= N_TOWNS:
                break
    if not added:
        sp *= 0.9
print(f"main chain: {len(chain)} locations; cities: {', '.join(names.get(k, k) for k in cities)}; "
      f"{len(towns)} towns (spacing {sp:.0f} mi)")

if "--preview" in sys.argv:
    os.makedirs(OUT, exist_ok=True)
    xs = [p[0] for p in pos.values()]; ys = [p[1] for p in pos.values()]
    x0, x1, y0, y1 = int(min(xs)) - 30, int(max(xs)) + 30, int(min(ys)) - 30, int(max(ys)) + 30
    sub = lab[y0:y1, x0:x1]
    S = 3
    img = np.full(sub.shape + (3,), 200, np.uint8)
    img[np.isin(kind[sub], ["sea", "lake"])] = (40, 60, 100)
    inch = np.isin(sub, [K[k] for k in chain])
    img[inch] = (230, 222, 196)
    mtn = np.isin(sub, [K[k] for k in chain if topo_of[k] == "mountains"])
    img[mtn] = (175, 165, 150)
    e = np.zeros(sub.shape, bool); e[:, 1:] |= sub[:, 1:] != sub[:, :-1]; e[1:] |= sub[1:] != sub[:-1]
    img[e & ~np.isin(kind[sub], ["sea", "lake"])] = (150, 140, 120)
    out = Image.fromarray(img).resize((sub.shape[1] * S, sub.shape[0] * S), Image.NEAREST)
    d = ImageDraw.Draw(out)
    F = ImageFont.truetype("arialbd.ttf", 15)
    for k in towns:
        X, Y = (pos[k][0] - x0) * S, (pos[k][1] - y0) * S
        d.ellipse((X - 7, Y - 7, X + 7, Y + 7), fill=(20, 20, 20), outline=(255, 255, 255), width=2)
    for k in cities:
        X, Y = (pos[k][0] - x0) * S, (pos[k][1] - y0) * S
        d.regular_polygon((X, Y, 14), 5, fill=(240, 200, 60), outline=(0, 0, 0), width=2)
        d.text((X + 16, Y - 8), names.get(k, k), fill=(0, 0, 0), font=F, stroke_width=3, stroke_fill=(255, 255, 255))
    X, Y = (pos[TOWER][0] - x0) * S, (pos[TOWER][1] - y0) * S
    d.text((X + 12, Y - 8), "Anzagar-Udzala", fill=(0, 0, 0), font=F, stroke_width=3, stroke_fill=(255, 255, 255))
    d.text((10, 10), f"The main chain: gold stars = the {len(cities)} cities, black dots = the {len(towns)} towns "
           "(the Tower among them). Darker = mountains (no towns there).", fill=(0, 0, 0),
           font=ImageFont.truetype("arial.ttf", 17), stroke_width=3, stroke_fill=(255, 255, 255))
    out.save(os.path.join(OUT, "01_cities.png"))
    print(os.path.join(OUT, "01_cities.png"))
    sys.exit()

json.dump({"cities": cities, "towns": towns}, open(os.path.join(HERE, "dawn_cities.json"), "w"), indent=1)
print("written regions/dawn_cities.json")
