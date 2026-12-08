"""Reference numbers from vanilla EU5's map (read only), to compare Kingdom of the Dawn against.

Usage: python vanilla_ref.py      -> source/vanilla_ref.json (+ prints a summary)

Per location: area, centroid, perimeter, neighbours, kind (land / sea / lake / impassable / non-ownable), coastal.
City centroids (Paris, Cairo ...) give where Europe and Egypt sit on vanilla's 16384 x 8192 map.
"""
import json, os, re, sys
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__))
G = "C:/Program Files (x86)/Steam/steamapps/common/Europa Universalis V/game/in_game/map_data"

names, cols = [], []
for line in open(os.path.join(G, "named_locations", "00_default.txt"), encoding="utf-8-sig"):
    m = re.match(r"\s*([A-Za-z0-9_\-']+)\s*=\s*([0-9a-fA-F]{1,6})\b", line)
    if m:
        names.append(m.group(1)); cols.append(int(m.group(2), 16))
cols = np.array(cols, np.int64)
order = np.argsort(cols); cols_s = cols[order]
print("named locations", len(names))

dm = open(os.path.join(G, "default.map"), encoding="utf-8-sig").read()
def block(key):
    m = re.search(key + r"\s*=\s*\{(.*?)\}", dm, re.S)
    txt = re.sub(r"#[^\n]*", "", m.group(1))
    return set(txt.split())
SEA, LAKE, IMP, NONOWN = block("sea_zones"), block("lakes"), block("impassable_mountains"), block("non_ownable")
print("sea", len(SEA), "lakes", len(LAKE), "impassable", len(IMP), "non-ownable", len(NONOWN))

im = np.array(Image.open(os.path.join(G, "locations.png")).convert("RGB"))
H, W = im.shape[:2]
packed = (im[..., 0].astype(np.int32) << 16) | (im[..., 1].astype(np.int32) << 8) | im[..., 2].astype(np.int32)
del im
pos = np.searchsorted(cols_s, packed)
pos = np.clip(pos, 0, len(cols_s) - 1)
ok = cols_s[pos] == packed
lab = np.where(ok, order[pos] + 1, 0).astype(np.int32)          # 1-based index into names; 0 = unnamed colour
del packed, pos
print("pixels without a named colour:", int((~ok).sum())); del ok
N = len(names)
area = np.bincount(lab.ravel(), minlength=N + 1)
ys = np.bincount(lab.ravel(), np.repeat(np.arange(H, dtype=np.float64), W), minlength=N + 1)
xs = np.bincount(lab.ravel(), np.tile(np.arange(W, dtype=np.float64), H), minlength=N + 1)
# borders and neighbours (wrap_x: the right edge touches the left)
pairs = []
perim = np.zeros(N + 1, np.int64)
for a, b in ((lab[:, :-1], lab[:, 1:]), (lab[:-1], lab[1:]), (lab[:, -1:], lab[:, :1])):
    d = a != b
    aa, bb = a[d].astype(np.int64), b[d].astype(np.int64)
    perim += np.bincount(aa, minlength=N + 1) + np.bincount(bb, minlength=N + 1)
    lo, hi = np.minimum(aa, bb), np.maximum(aa, bb)
    pairs.append(np.unique(lo * 100000 + hi))
pairs = np.unique(np.concatenate(pairs))
pa, pb = pairs // 100000, pairs % 100000
kind = ["land"] * (N + 1)
for i, n in enumerate(names, 1):
    kind[i] = "sea" if n in SEA else "lake" if n in LAKE else "impassable" if n in IMP else "non_ownable" if n in NONOWN else "land"
kind[0] = "none"
isw = np.array([k in ("sea",) for k in kind])
nb = [set() for _ in range(N + 1)]
for a, b in zip(pa.tolist(), pb.tolist()):
    if a and b:
        nb[a].add(b); nb[b].add(a)
locs = {}
for i, n in enumerate(names, 1):
    if area[i] == 0:
        continue
    locs[n] = dict(kind=kind[i], area=int(area[i]), cx=round(xs[i] / area[i], 1), cy=round(ys[i] / area[i], 1),
                   perim=int(perim[i]), nb=len(nb[i]), coastal=bool(any(isw[j] for j in nb[i])) if kind[i] == "land" else None)
CITIES = ["lisbon", "paris", "london", "berlin", "vienna", "krakow", "moscow", "stockholm", "rome", "constantinople",
          "alexandria", "cairo"]
json.dump(dict(size=[W, H], equator_y=3340, cities={c: [locs[c]["cx"], locs[c]["cy"]] for c in CITIES if c in locs}, locations=locs),
          open(os.path.join(HERE, "source", "vanilla_ref.json"), "w", encoding="utf-8"))
for c in CITIES:
    if c in locs:
        print(f"{c:15s} x {locs[c]['cx']:8.0f}  y {locs[c]['cy']:7.0f}")
