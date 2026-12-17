# RETIRED 2026-12-17: the seven fleur-de-lis kingdoms are made by regions/doc_kingdoms.py now (the document's names,
# borders re-read from the drawn lines). fleur_overrides.json is empty on purpose; this script's last output is kept in
# fleur_2026-12-09.json, which doc_kingdoms.py reads for the forest edge. Running this would bring the old kingdoms back.
import sys
sys.exit("fleur_kingdoms.py is retired: see regions/doc_kingdoms.py")
"""The fleur-de-lis kingdoms of the mainland (user, 2026-12-09: "check the map i sent you originally, make all those
fleur de lis kingdoms (on the mainland, not the colonies or islands)").

  python tools/map/regions/fleur_kingdoms.py --preview   (picture only)
  python tools/map/regions/fleur_kingdoms.py             (writes regions/fleur_overrides.json)

The user's picture (source/image0.jpg) has seven fleurs-de-lis on the western peninsula of the central landmass, each
inside its own black-bordered kingdom; two of the kingdoms also have a gold star (read as their capital). Each kingdom
is the plain green of the picture inside its borders; a location goes to the kingdom under its centre. The great
forest east of them (where the borders run under the trees) is left out, and so are the fleurs on the islands and on the
southern coast (colonies).
Names, tags, colours: Claude's drafts for the user to judge. People: vanilla French as a placeholder.
"""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
TM = os.path.join(HERE, "..")
OUT = os.path.join(os.path.expanduser("~"), "Desktop", "Kingdom of the Dawn", "preview", "fleur_kingdoms")

# tag: name, adjective, fleur (picture px), star/capital (picture px or None), colour
KINGDOMS = {
    "AUR": ("Aurennes",   "Aurennois",  (467, 285), (468, 232), (50, 80, 170)),
    "BEL": ("Belcaire",   "Belcairois", (537, 341), None,       (215, 185, 115)),
    "COR": ("Corvelle",   "Corvellois", (527, 382), None,       (140, 195, 235)),
    "DOR": ("Doravelle",  "Doravellois", (569, 370), None,      (230, 135, 40)),
    "EST": ("Estremont",  "Estremontois", (610, 398), None,     (115, 75, 40)),
    "FON": ("Fontenay",   "Fontenois",  (564, 408), None,       (245, 228, 110)),
    "GAR": ("Garrance",   "Garrançois", (577, 459), (579, 485), (235, 235, 235)),
}

P = np.load(os.path.join(TM, "source", "parsed.npz"))
MI = float(P["mi_per_px"])
im = np.array(Image.open(os.path.join(TM, "source", "image0.jpg")).convert("RGB")).astype(np.int16)
r, g, b = im[..., 0], im[..., 1], im[..., 2]
green = (g > 150) & (g > r + 50) & (g > b + 50) & P["land"]          # plain land: no lines, symbols or trees
comp, n = ndimage.label(green)
d_g, (iy, ix) = ndimage.distance_transform_edt(~green, return_indices=True)
nearest = comp[iy, ix]                                              # every picture px -> nearest plain-green piece
kcomp = {}
for t, (_, _, fl, _, _) in KINGDOMS.items():
    x, y = fl                                                       # the biggest piece round the symbol (the green
    win = comp[y - 6:y + 7, x - 6:x + 7]                            # specks inside the symbol are pieces too)
    vals = [v for v in np.unique(win) if v]
    kcomp[t] = int(max(vals, key=lambda v: (comp == v).sum()))
assert len(set(kcomp.values())) == len(KINGDOMS), f"two fleurs in one piece: {kcomp}"
comp2tag = {v: k for k, v in kcomp.items()}

J = json.load(open(os.path.join(TM, "base", "locations.json"), encoding="utf-8"))
L = J["locations"]; BX, BY = J["box"][0], J["box"][1]
lab = np.load(os.path.join(TM, "base", "labels.npz"))["lab"]
OWNABLE = ("land",)
X0 = 8400 - (930 + 0.5) * MI; Y0 = 1737 - (260 + 0.5) * MI              # as build_game.pic_to_canvas
idx = np.arange(1, len(L) + 1)
cy, cx = [np.asarray(v) for v in zip(*ndimage.center_of_mass(np.ones_like(lab), lab, idx))]
own = {t: [] for t in KINGDOMS}
for l, x_, y_ in zip(L, cx, cy):
    if l["kind"] not in OWNABLE:
        continue
    px = (x_ + BX - X0) / MI - 0.5; py = (y_ + BY - Y0) / MI - 0.5
    xi, yi = int(round(px)), int(round(py))
    if not (0 <= xi < im.shape[1] and 0 <= yi < im.shape[0]):
        continue
    if d_g[yi, xi] > 2.5:                                           # under the forest, mountains: nobody's yet
        continue
    t = comp2tag.get(int(nearest[yi, xi]))
    if t:
        own[t].append((l["key"], x_, y_))

# Holes and coast strips: a location whose centre fell on a hill symbol, a border line or past the drawn coast (the
# coast was warped from the picture's) goes to the kingdom holding most of its border - unless it lies under the trees
# or the mountains, which stay nobody's.
treeish = (g > 90) & (g < 175) & (r < 130) & ~green                  # tree crowns and the drawn mountains' dark parts
treeish |= (np.abs(r - g) < 20) & (np.abs(g - b) < 20) & (r > 90) & (r < 230)   # grey mountain rock
forest = ndimage.uniform_filter(treeish.astype(np.float32), 9) > 0.30
keyid = {l["key"]: l["id"] for l in L}
tagid = np.zeros(len(L) + 1, np.int16)
names = list(KINGDOMS)
for k_, t in enumerate(names, 1):
    for key, _, _ in own[t]:
        tagid[keyid[key]] = k_
xs_ = [o[1] for t in own for o in own[t]]; ys_ = [o[2] for t in own for o in own[t]]
wx0, wx1, wy0, wy1 = int(min(xs_)) - 40, int(max(xs_)) + 40, int(min(ys_)) - 40, int(max(ys_)) + 40
sub = lab[wy0:wy1, wx0:wx1]
pairs = np.concatenate([np.stack([sub[:, 1:].ravel(), sub[:, :-1].ravel()], 1), np.stack([sub[1:].ravel(), sub[:-1].ravel()], 1)])
pairs = pairs[pairs[:, 0] != pairs[:, 1]]
pairs = np.concatenate([pairs, pairs[:, ::-1]])
kinds = np.array(["none"] + [l["kind"] for l in L])
for _ in range(8):
    changed = 0
    for i in np.unique(pairs[:, 0]):
        if kinds[i] not in OWNABLE or tagid[i]:
            continue
        px = (cx[i - 1] + BX - X0) / MI - 0.5; py = (cy[i - 1] + BY - Y0) / MI - 0.5
        xi, yi = int(round(px)), int(round(py))
        if 0 <= xi < im.shape[1] and 0 <= yi < im.shape[0] and forest[yi, xi]:
            continue
        nb = pairs[pairs[:, 0] == i, 1]
        nb = nb[np.isin(kinds[nb], OWNABLE + ("wasteland",))]
        if not len(nb):
            continue
        cnt = np.bincount(tagid[nb], minlength=len(names) + 1)
        best = cnt[1:].argmax() + 1
        if cnt[best] >= 0.5 * len(nb):
            tagid[i] = best; changed += 1
            own[names[best - 1]].append((L[i - 1]["key"], cx[i - 1], cy[i - 1]))
    if not changed:
        break


def capital(t):
    _, _, fl, st, _ = KINGDOMS[t]
    x, y = st or fl
    tx, ty = (x + 0.5) * MI + X0 - BX, (y + 0.5) * MI + Y0 - BY
    return min(own[t], key=lambda o: (o[1] - tx) ** 2 + (o[2] - ty) ** 2)[0]


for t in KINGDOMS:
    print(f"{t} {KINGDOMS[t][0]:11s} {len(own[t]):4d} locations, capital {capital(t)}")

if "--preview" in sys.argv:
    os.makedirs(OUT, exist_ok=True)
    keyid = {l["key"]: l["id"] for l in L}
    tagof = np.zeros(len(L) + 1, np.int16)
    for k, t in enumerate(KINGDOMS, 1):
        for key, _, _ in own[t]:
            tagof[keyid[key]] = k
    xs = [o[1] for t in own for o in own[t]]; ys = [o[2] for t in own for o in own[t]]
    x0, x1, y0, y1 = int(min(xs)) - 60, int(max(xs)) + 160, int(min(ys)) - 60, int(max(ys)) + 60
    sub = lab[y0:y1, x0:x1]
    kind = np.array(["none"] + [l["kind"] for l in L])[sub]
    img = np.full(sub.shape + (3,), 205, np.uint8)
    img[np.isin(kind, ["sea", "lake"])] = (40, 60, 100)
    img[kind == "wasteland"] = (150, 150, 150)
    cols = np.array([(205, 205, 205)] + [KINGDOMS[t][4] for t in KINGDOMS], np.uint8)
    tk = tagof[sub]
    img[tk > 0] = cols[tk[tk > 0]]
    e = np.zeros(sub.shape, bool); e[:, 1:] |= sub[:, 1:] != sub[:, :-1]; e[1:] |= sub[1:] != sub[:-1]
    img[e & ~np.isin(kind, ["sea", "lake"])] = (img[e & ~np.isin(kind, ["sea", "lake"])] * 0.75).astype(np.uint8)
    te = np.zeros(sub.shape, bool); te[:, 1:] |= tk[:, 1:] != tk[:, :-1]; te[1:] |= tk[1:] != tk[:-1]
    img[te & ~np.isin(kind, ["sea", "lake"])] = (0, 0, 0)
    S = 2
    out = Image.fromarray(img).resize((sub.shape[1] * S, sub.shape[0] * S), Image.NEAREST)
    d = ImageDraw.Draw(out)
    F = ImageFont.truetype("arialbd.ttf", 20)
    for t in KINGDOMS:
        c = next(o for o in own[t] if o[0] == capital(t))
        X, Y = (c[1] - x0) * S, (c[2] - y0) * S
        d.regular_polygon((X, Y, 9), 5, fill=(255, 255, 255), outline=(0, 0, 0))
        mxc = np.mean([o[1] for o in own[t]]); myc = np.mean([o[2] for o in own[t]])
        d.text(((mxc - x0) * S - 40, (myc - y0) * S + 12), f"{KINGDOMS[t][0]}\n{len(own[t])} loc.", fill=(0, 0, 0),
               font=F, stroke_width=3, stroke_fill=(255, 255, 255))
    d.text((10, 10), "The fleur-de-lis kingdoms (draft names). Star = capital. Grey = not given to anyone (the forest, "
           "the rest of the mainland).", fill=(0, 0, 0), font=ImageFont.truetype("arial.ttf", 18),
           stroke_width=3, stroke_fill=(255, 255, 255))
    out.save(os.path.join(OUT, "01_kingdoms.png"))
    print(os.path.join(OUT, "01_kingdoms.png"))
    sys.exit()

COUNTRIES = {}
for t, (nm, adj, _, _, col) in KINGDOMS.items():
    COUNTRIES[t] = {"name": nm, "adj": adj, "culture": "french", "religion": "catholic", "color": list(col),
                    "capital": capital(t), "keys": sorted(o[0] for o in own[t]), "rank": "rank_kingdom",
                    "town_setup": "french_town"}
json.dump({"countries": COUNTRIES}, open(os.path.join(HERE, "fleur_overrides.json"), "w", encoding="utf-8"), indent=1)
print("written regions/fleur_overrides.json")
