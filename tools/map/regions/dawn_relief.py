"""Region pass 1, the Kingdom of the Dawn: relief of the archipelago and the Drowned Lands (edits base/terrain.npz).

  python tools/map/regions/dawn_relief.py [--preview]

- The islands are what is left of the old highlands: steep coasts, a dark-rock spine down each large island,
  true mountains on the great island's backbone, the highest peak under the Tower of the Dawn on the eastern cape.
- Low, gentle ground round the lakes (the slave-worked fields that feed the living).
- The sea lochs and the sea round the islands get their shelf again from the new coast.
- The Drowned Lands (the old peninsula): a wide, very shallow sea of shoals and banks.
Only the archipelago frame and the Drowned Lands change; elsewhere `h` stays as it is. Then the topography of the
locations there is recomputed (base/terrain_topo.json) with the same rule as terrain_base.py.
Rerunnable: it always starts from the base relief saved before this pass (base/terrain_pre_dawn.npz).
"""
import json, os, shutil, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(HERE, "..", "base")
PRE = os.path.join(B, "terrain_pre_dawn.npz")
if not os.path.exists(PRE):
    shutil.copy(os.path.join(B, "terrain.npz"), PRE)
h0 = np.load(PRE)["h"].astype(np.float32)
lab = np.load(os.path.join(B, "labels.npz"))["lab"]
J = json.load(open(os.path.join(B, "locations.json"), encoding="utf-8")); L = J["locations"]
PLAN = json.load(open(os.path.join(HERE, "dawn_plan.json"), encoding="utf-8"))
H, W = lab.shape
SEA = 5466.0
KINDS = ["land", "volcanic", "mountains", "wasteland", "impassable forest", "impassable ridge", "edge wall", "lake", "sea"]
K = np.array([0] + [KINDS.index(l["kind"]) for l in L], np.int8)[lab]
X0, Y0, X1, Y1 = 4300, 250, 5480, 1860
part_of = {l["id"]: PLAN["parts"].get(l["key"]) for l in L}

# work on a padded window round the frame and the Drowned Lands
WX0, WY0, WX1, WY1 = 4000, 0, 5600, 1950
lab_w = lab[WY0:WY1, WX0:WX1]; K_w = K[WY0:WY1, WX0:WX1]; h_w = h0[WY0:WY1, WX0:WX1].copy()
hh, ww = lab_w.shape
yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
yy += WY0; xx += WX0


def _hash(i, j, seed):
    v = np.sin(i * 127.1 + j * 311.7 + seed * 74.7) * 43758.5453
    return v - np.floor(v)


def vnoise(x, y, freq, seed):
    X, Y = x * freq, y * freq
    i, j = np.floor(X), np.floor(Y)
    fx, fy = X - i, Y - j
    ux, uy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a = _hash(i, j, seed); b = _hash(i + 1, j, seed); c = _hash(i, j + 1, seed); d = _hash(i + 1, j + 1, seed)
    return (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uy


WXp = xx + 18 * (2 * vnoise(xx, yy, 1 / 60, 501) - 1)
WYp = yy + 18 * (2 * vnoise(xx, yy, 1 / 60, 502) - 1)


def fbm(lam, seed, octaves=4, warp=True):
    x, y = (WXp, WYp) if warp else (xx, yy)
    s, amp, tot = 0.0, 1.0, 0.0
    for o in range(octaves):
        s = s + amp * vnoise(x, y, 2 ** o / lam, seed + 17 * o); tot += amp; amp *= 0.5
    return (s / tot).astype(np.float32)


def ridged(lam, seed, octaves=4):
    return (1 - np.abs(2 * fbm(lam, seed, octaves) - 1)) ** 2


def smoothstep(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ masks
isl_ids = np.array([i for i, p in part_of.items() if p in ("Crown", "Middle", "Thumb", "Forefinger", "Ring", "Little", "Outer Isles")])
isl = np.isin(lab_w, isl_ids) & (K_w <= 3)
water = (K_w == 7) | (K_w == 8)
lake = K_w == 7
sdf = ndimage.distance_transform_edt(~water) - ndimage.distance_transform_edt(water)
sdf = ndimage.gaussian_filter(sdf.astype(np.float32), 1.2)
dw = np.maximum(sdf, 0); dl = np.maximum(-sdf, 0)
# each island's own size: the spine rises to the middle of every island, mountains only on the big ones
cc, nc = ndimage.label(isl)
dmax = np.concatenate([[1.0], np.atleast_1d(ndimage.maximum(dw, cc, np.arange(1, nc + 1)))])
dn = np.clip(dw / np.maximum(dmax[cc], 1.0), 0, 1)            # 0 at the coast, 1 on the island's spine
big = np.clip((dmax[cc] - 6) / 18, 0, 1)                        # 0 for islets, 1 for islands 24+ miles deep
crown = np.isin(lab_w, [i for i, p in part_of.items() if p == "Crown"])

# ------------------------------------------------------------------ the islands
cliff = 2600 * (1 - np.exp(-dw / 3.5))                          # steep coasts: up fast from the shore
spine = 7600 * dn ** 1.25 * (0.55 + 0.45 * fbm(40, 611)) * (0.35 + 0.65 * big)
rock = 2400 * ridged(9, 612) * smoothstep(0, 5, dw) * (0.5 + 0.5 * fbm(30, 613))
backbone = 7500 * smoothstep(0.55, 0.95, dn) * big ** 1.5 * (0.35 + 0.65 * ridged(14, 614, 3))
h_isl = 5620 + cliff + spine + rock + backbone
# low gentle ground round the lakes (fields)
d_lake = ndimage.distance_transform_edt(~lake).astype(np.float32)
basin = np.exp(-(d_lake / 16.0) ** 2) * smoothstep(0, 1, dw)
h_isl = h_isl * (1 - 0.95 * basin) + (5850 + 250 * fbm(12, 615)) * 0.95 * basin
# the Tower of the Dawn: the easternmost high point of the Crown
cys, cxs = np.where(crown & isl)
e = np.argmax(cxs)
tx, ty = cxs[e] - 9, cys[e]                                      # a little inland of the cape
dtw = np.hypot(xx - (tx + WX0), yy - (ty + WY0))
h_isl += 16000 * np.exp(-(dtw / 7.0) ** 1.6) * smoothstep(0, 3, dw)
h_isl = np.where(h_isl > 26000, 26000 + (h_isl - 26000) * 0.4, h_isl)

# ------------------------------------------------------------------ water: the shelf from the new coast, the Drowned Lands
poly = Image.new("L", (ww, hh), 0)
ImageDraw.Draw(poly).polygon([(x - WX0, y - WY0) for x, y in PLAN["drowned_polygon"]], fill=255)
drown = np.array(poly) > 0
# shallow inside the southern islands only: full ~8 mi in from the line between them, nothing outside (user: "bounded
# by islands, which mark its borders, they dont go on the other side")
d_in = ndimage.distance_transform_edt(drown).astype(np.float32) - ndimage.distance_transform_edt(~drown).astype(np.float32)
d_in += 70 * (fbm(22, 641) - 0.5) + 18 * (fbm(6, 642) - 0.5)      # a ragged edge, not straight lines between islands
w_drown = smoothstep(0, 9, d_in)
# the old peninsula's lighter water: dawn_ghost.py (after keep, below)
sea_d = SEA - 300 - np.minimum(dl * 28 * (0.7 + 0.6 * fbm(90, 31, 3, warp=False)), 3600)
shoal = SEA - 70 - 520 * fbm(25, 621) ** 1.4 - 180 * ridged(8, 622)  # banks and shoals, some just under the surface
sea_d = sea_d * (1 - w_drown) + np.maximum(sea_d, shoal) * w_drown
lake_d = SEA - 250 - np.minimum(dl * 40, 900)

# ------------------------------------------------------------------ write back inside the region only
frame = np.zeros((hh, ww), bool)
frame[Y0 - WY0:Y1 - WY0, X0 - WX0:X1 - WX0] = True
region_water = water & (frame | (w_drown > 0.01))
h_new = h_w.copy()
h_new = np.where(isl, np.maximum(h_isl, SEA + 90), h_new)
h_new = np.where(region_water & (K_w == 8), sea_d, h_new)
h_new = np.where(region_water & lake, lake_d, h_new)
# soften the seam where the frame's water meets the untouched sea
seam = ndimage.gaussian_filter(region_water.astype(np.float32), 6)
h_new = np.where(water & ~region_water, h_w * (1 - seam) + np.minimum(h_w, h_new) * seam, h_new)
# erosion on the islands (user, 2026-12-09: "the noise on the mountains is still bad"): running water carves valleys
# and gullies into the noise relief and leaves fans at the feet of the slopes; flow and deposit go to the tile builder,
# which paints from them
sys.path.insert(0, os.path.join(HERE, ".."))
import erosion  # noqa
np.savez_compressed(os.path.join(B, "dawn_pre_erosion.npz"), h=h_new.astype(np.float32), isl=isl,
                    origin=np.array([WX0, WY0]))                      # for tuning erosion.py without rerunning this
h_new, e_flow, e_dep = erosion.erode(h_new, isl, seed=7)
h = h0.copy()
h[WY0:WY1, WX0:WX1] = h_new
flow_full = np.zeros((H, W), np.uint8); flow_full[WY0:WY1, WX0:WX1] = np.round(e_flow * 255).astype(np.uint8)
dep_full = np.zeros((H, W), np.uint8); dep_full[WY0:WY1, WX0:WX1] = np.round(e_dep * 255).astype(np.uint8)
eroded = np.zeros((H, W), np.uint8); eroded[WY0:WY1, WX0:WX1] = isl.astype(np.uint8) * 255
# where the sea keeps these heights in terrain_build.py (which otherwise deepens every sea to vanilla's shelf): the
# Drowned Lands' shoals, 0-255
keep = np.zeros((H, W), np.uint8)
keep[WY0:WY1, WX0:WX1] = np.round(np.clip(w_drown, 0, 1) * 255 * water).astype(np.uint8)
sys.path.insert(0, HERE)
import dawn_ghost  # noqa
ghost = dawn_ghost.ghost(lab, np.array(["none"] + [l["kind"] for l in L]), keep)   # the old peninsula, lighter water
# the keep's level summit and the shoulder towards Agarzal (dawn_summit.py), on the relief after erosion
np.savez_compressed(os.path.join(B, "terrain_pre_summit.npz"), h=np.clip(h, 0, 65535).astype(np.uint16))
import dawn_summit  # noqa
h = dawn_summit.summit(h, lab)[0]
np.savez_compressed(os.path.join(B, "terrain.npz"), h=np.clip(h, 0, 65535).astype(np.uint16), keep=keep,
                    flow=flow_full, dep=dep_full, eroded=eroded, ghost=ghost)
print("islands", int(h_new[isl].min()), "-", int(h_new[isl].max()), "median", int(np.median(h_new[isl])),
      "| Drowned Lands depth", int(SEA - h_new[drown & (K_w == 8)].max()), "-", int(SEA - h_new[drown & (K_w == 8)].min()),
      "| Tower at box", tx + WX0, ty + WY0)

# ------------------------------------------------------------------ topography (same rule as terrain_base.py)
basin_full = np.zeros((H, W), np.float32); basin_full[WY0:WY1, WX0:WX1] = basin * isl
hf = np.load(os.path.join(B, "terrain.npz"))["h"].astype(np.float32)
gy, gx = np.gradient(ndimage.gaussian_filter(hf, 1.0))
slope = np.hypot(gx, gy)
idx = np.arange(1, len(L) + 1)
mean_h = ndimage.mean(hf, lab, idx); mean_s = ndimage.mean(slope, lab, idx)
mean_b = ndimage.mean(basin_full, lab, idx)                       # share of the location in the low lake basins
own = [i for i in idx if L[i - 1]["kind"] in ("land", "volcanic")]
s_hi = np.quantile([mean_s[i - 1] for i in own], 0.86)
TP = os.path.join(B, "terrain_topo.json")
TOPO = json.load(open(TP, encoding="utf-8"))
keys = {l["key"] for l in L}
TOPO = {k: v for k, v in TOPO.items() if k in keys}               # drop keys merged away
cnt = {}
for i in isl_ids:
    l = L[i - 1]
    if l["kind"] == "mountains":
        t = "mountains"
    elif l["kind"] in ("land", "volcanic"):
        s, m = mean_s[i - 1], mean_h[i - 1]
        t = ("flatland" if mean_b[i - 1] > 0.45 else
             "mountains" if m > 13000 else "hills" if (s > s_hi or m > 9000) else "plateau" if m > 7600 else "flatland")
    else:
        continue
    TOPO[l["key"]] = t; cnt[t] = cnt.get(t, 0) + 1
json.dump(TOPO, open(TP, "w", encoding="utf-8"), indent=0)
print("archipelago topography:", cnt)
json.dump({"tower_box": [int(tx + WX0), int(ty + WY0)]}, open(os.path.join(HERE, "dawn_relief.json"), "w"))
