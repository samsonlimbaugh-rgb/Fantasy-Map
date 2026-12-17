"""Region pass 1, the Kingdom of the Dawn: edits to the frozen base map (base/labels.npz, base/locations.json).

  python tools/map/regions/dawn_edit.py

1. The dark blobs on the drawing become sea lochs (narrow bays cut to the nearest coast) or, when small and far
   inland, lakes (new keys after the last one).
2. The northern arm (the Forefinger's long island) is cut into ~25 locations instead of 68: neighbouring locations
   merge; each merged location keeps the key of its largest part.
Surviving locations keep their keys. Ids are renumbered to stay contiguous (keys are what the game sees).
Refuses to run twice (locations.json records the pass). Undo with git.
"""
import json, os, sys
from collections import deque
import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(HERE, "..", "base")
J = json.load(open(os.path.join(B, "locations.json"), encoding="utf-8"))
if "dawn_1" in J.get("passes", []):
    sys.exit("pass dawn_1 is already in base/ (undo with git to run it again)")
L = J["locations"]; MI = J["mi_per_picture_px"]
lab = np.load(os.path.join(B, "labels.npz"))["lab"].astype(np.int32)
H, W = lab.shape
kind = {l["id"]: l["kind"] for l in L}
LANDK = {"land", "volcanic", "mountains", "wasteland"}
FX0, FY0, FX1, FY1 = 4300, 250, 5480, 1860      # the archipelago frame


def karr():
    a = np.array(["-"] + [l["kind"] for l in L] + ["lake"] * 64, dtype=object)
    return a


# ------------------------------------------------------------------ 1. blobs -> sea lochs and lakes
src = np.array(Image.open(os.path.join(HERE, "..", "source", "image0.jpg")).convert("RGB")).astype(int)
black = (src[..., 0] < 70) & (src[..., 1] < 70) & (src[..., 2] < 70)
blue = (src[..., 2] > 180) & (src[..., 0] < 120)
core = black & (ndimage.distance_transform_edt(~blue) > 6)
cl, n = ndimage.label(core)
# box pixel -> picture pixel
yy, xx = np.mgrid[FY0:FY1, FX0:FX1]
px = np.clip(((xx - 160) / MI).astype(int), 0, src.shape[1] - 1)
py = np.clip(((yy - 160) / MI).astype(int), 0, src.shape[0] - 1)
BAYS = {(5293, 524), (5131, 529), (5147, 582), (4991, 642), (4927, 682), (5052, 688), (5329, 729), (5131, 766),
        (5261, 802), (4929, 953)}
LAKES = {(5318, 525), (5312, 574), (5144, 702), (5168, 711)}
rng = np.random.default_rng(7)
sub = lab[FY0:FY1, FX0:FX1]
K = np.vectorize(lambda i: kind.get(int(i), "-"))(sub)
sea = K == "sea"
dsea, (iy, ix) = ndimage.distance_transform_edt(~sea, return_indices=True)
next_id = max(l["id"] for l in L) + 1
next_key = max(int(l["key"].split("_")[1]) for l in L) + 1
made = {"bay": 0, "lake": 0}
for c in range(1, n + 1):
    ys, xs = np.where(cl == c)
    X, Y = int((160 + xs * MI).mean()), int((160 + ys * MI).mean())
    hit = next((p for p in BAYS | LAKES if abs(p[0] - X) <= 2 and abs(p[1] - Y) <= 2), None)
    if hit is None:
        continue
    # the blob's full black shape: the core plus the black around it, not into the outline (which touches the sea)
    m_pic = ndimage.binary_dilation(cl == c, iterations=2) & black & (ndimage.distance_transform_edt(~blue) > 4)
    m = m_pic[py, px]
    m = ndimage.binary_closing(m, iterations=2)
    m &= np.isin(K, list(LANDK))
    if hit in BAYS:
        # channel from the blob to the nearest sea, wobbling a little, narrowing towards the mouth
        bys, bxs = np.where(m)
        j = dsea[bys, bxs].argmin()
        y0, x0 = bys[j], bxs[j]
        y1, x1 = iy[y0, x0], ix[y0, x0]
        steps = int(max(abs(y1 - y0), abs(x1 - x0))) + 1
        ch = np.zeros_like(m)
        nx, ny = -(y1 - y0), (x1 - x0)
        nn = max(1e-6, np.hypot(nx, ny)); nx, ny = nx / nn, ny / nn
        wob = np.cumsum(rng.normal(0, 0.6, steps)); wob -= np.linspace(wob[0], wob[-1], steps)
        for s in range(steps):
            t = s / max(1, steps - 1)
            cy_ = y0 + (y1 - y0) * t + ny * wob[s]; cx_ = x0 + (x1 - x0) * t + nx * wob[s]
            r = 2.6 - 0.8 * t
            yl, yh = int(cy_ - r) - 1, int(cy_ + r) + 2
            xl, xh = int(cx_ - r) - 1, int(cx_ + r) + 2
            gy, gx = np.mgrid[yl:yh, xl:xh]
            ok = (gy - cy_) ** 2 + (gx - cx_) ** 2 <= r * r
            gy, gx = gy[ok], gx[ok]
            inb = (gy >= 0) & (gy < ch.shape[0]) & (gx >= 0) & (gx < ch.shape[1])
            ch[gy[inb], gx[inb]] = True
        cut = (m | ch) & np.isin(K, list(LANDK))
        sea_id = sub[y1, x1]
        # the loch joins the sea zone at its mouth
        sub[cut] = sea_id; K[cut] = "sea"
        made["bay"] += 1
    else:
        sub[m] = next_id; K[m] = "lake"
        L.append({"id": next_id, "kind": "lake", "area": 0, "density": 0, "cx": 0, "cy": 0, "key": f"kotd_{next_key:05d}"})
        kind[next_id] = "lake"
        next_id += 1; next_key += 1
        made["lake"] += 1
lab[FY0:FY1, FX0:FX1] = sub
print("sea lochs", made["bay"], "lakes", made["lake"])

# land locations cut in pieces by a loch: small pieces join the neighbour they share most border with
def fix_fragments(lab, ids):
    for i in ids:
        m = lab == i
        if not m.any():
            continue
        c, k = ndimage.label(m)
        if k <= 1:
            continue
        sizes = ndimage.sum(m, c, range(1, k + 1))
        keep = int(np.argmax(sizes)) + 1
        for f in range(1, k + 1):
            if f == keep:
                continue
            fm = c == f
            ring = ndimage.binary_dilation(fm) & ~fm
            nb = lab[ring]
            nb = nb[np.isin(nb, [j for j in np.unique(nb) if kind.get(int(j)) in LANDK and j != i])]
            if len(nb):
                lab[fm] = np.bincount(nb).argmax()
            # else: an islet left alone; it stays part of i (an exclave is allowed)


touched = [int(i) for i in np.unique(lab[FY0:FY1, FX0:FX1]) if kind.get(int(i)) in LANDK]
fix_fragments(lab, touched)

# ------------------------------------------------------------------ 2. the northern arm: 68 -> ~25 locations
sub = lab[FY0:FY1, FX0:FX1]
landm = np.isin(sub, [i for i in np.unique(sub) if kind.get(int(i)) in LANDK])
cc, nc = ndimage.label(landm)
sizes = ndimage.sum(landm, cc, range(1, nc + 1))
edge = set(np.unique(np.concatenate([cc[0], cc[:, 0]]))) - {0}
order = [int(c) + 1 for c in np.argsort(-sizes) if int(c) + 1 not in edge]
arm_comp = order[1]                                   # second-largest island = the northern arm
arm_ids = sorted(int(i) for i in np.unique(sub[cc == arm_comp]))
area0 = {int(i): int(a) for i, a in zip(*np.unique(sub[cc == arm_comp], return_counts=True))}
cent = {i: np.argwhere(sub == i).mean(0) for i in arm_ids}
# neighbours inside the arm
a = np.concatenate([sub[:, :-1].ravel(), sub[:-1].ravel()]); b = np.concatenate([sub[:, 1:].ravel(), sub[1:].ravel()])
pr = np.unique(np.stack([a, b], 1), axis=0)
S = set(arm_ids)
nb = {i: set() for i in arm_ids}
for p, q in pr:
    p, q = int(p), int(q)
    if p != q and p in S and q in S:
        nb[p].add(q); nb[q].add(p)
TARGET = 25
pts = np.array([cent[i] for i in arm_ids]); w = np.array([area0[i] for i in arm_ids], float)
r = np.random.default_rng(3)
cen = pts[r.choice(len(pts), TARGET, replace=False)]
for _ in range(25):
    idx = ((pts[:, None] - cen[None]) ** 2).sum(-1).argmin(1)
    for k in range(TARGET):
        if (idx == k).any():
            cen[k] = np.average(pts[idx == k], axis=0, weights=w[idx == k])
seeds = []
for k in range(TARGET):
    mem = [arm_ids[j] for j in np.where(idx == k)[0]]
    if mem:
        seeds.append(max(mem, key=lambda i: area0[i]))
owner = {s: s for s in seeds}
dq = deque(seeds)
while dq:
    i = dq.popleft()
    for j in sorted(nb[i]):
        if j not in owner:
            owner[j] = owner[i]; dq.append(j)
for i in arm_ids:
    owner.setdefault(i, i)
# each group keeps the key of its largest member
groups = {}
for i, o in owner.items():
    groups.setdefault(o, []).append(i)
remap = {}
for o, mem in groups.items():
    big = max(mem, key=lambda i: area0[i])
    for i in mem:
        remap[i] = big
for i, j in remap.items():
    if i != j:
        sub[sub == i] = j
lab[FY0:FY1, FX0:FX1] = sub
print("northern arm:", len(arm_ids), "->", len(groups), "locations")

# ------------------------------------------------------------------ recount, drop empty, renumber ids
present = np.unique(lab)
cnt = np.bincount(lab.ravel(), minlength=max(next_id, int(present.max()) + 1))
sy = ndimage.sum(np.mgrid[0:H, 0:W][0], lab, present)
sx = ndimage.sum(np.mgrid[0:H, 0:W][1], lab, present)
pos = {int(i): (sx[n_] / cnt[i], sy[n_] / cnt[i]) for n_, i in enumerate(present)}
newL, old2new = [], np.zeros(len(cnt) + 1, np.int32)
dropped = []
for l in L:
    i = l["id"]
    if i >= len(cnt) or cnt[i] == 0:
        dropped.append(l["key"]); continue
    nid = len(newL) + 1
    old2new[i] = nid
    l = dict(l, id=nid, area=int(cnt[i]), cx=round(float(pos[i][0]), 1), cy=round(float(pos[i][1]), 1))
    newL.append(l)
lab = old2new[lab]
assert lab.min() >= 1
J["locations"] = newL
J.setdefault("passes", []).append("dawn_1")
J.setdefault("dropped_keys", []).extend(dropped)
np.savez_compressed(os.path.join(B, "labels.npz"), lab=lab.astype(np.int32))
json.dump(J, open(os.path.join(B, "locations.json"), "w", encoding="utf-8"), indent=0)
print("locations:", len(L), "->", len(newL), "| dropped", len(dropped), "keys (merged into neighbours)")
