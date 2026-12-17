"""Region pass 1, the Kingdom of the Dawn: rivers on the islands, traced from the eroded relief (a PROPOSAL + preview).

  python tools/map/regions/dawn_rivers.py

Writes tools/map/regions/dawn_rivers.json (river pixels in canvas coordinates, the rivers.png values) and
Desktop/Kingdom of the Dawn/preview/rivers/01_rivers.png (+ close-ups). build_game.py does not read the json until
the user approves the rivers.

Method: water runs downhill over the eroded relief (base/terrain.npz) after depressions are filled; a river is drawn
where enough land drains through a pixel. Rivers end in the sea or a lake. A river's main stem is the branch that
drains the most land; tributaries join it. rivers.png format (vanilla): 1-pixel 4-connected lines, 0 = source,
1 = where a tributary joins its parent (on the tributary's last pixel), 3-15 = width (vanilla mostly 4 and 5;
11 and 15 for great rivers), 254 = sea and lakes, 255 = land.
"""
import heapq, json, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(HERE, "..", "base")
OUT = os.path.join(os.path.expanduser("~"), "Desktop", "Kingdom of the Dawn", "preview", "rivers")
os.makedirs(OUT, exist_ok=True)
SEA = 5466.0
J = json.load(open(os.path.join(B, "locations.json"), encoding="utf-8")); L = J["locations"]
BX, BY = J["box"][0], J["box"][1]
PLAN = json.load(open(os.path.join(HERE, "dawn_plan.json"), encoding="utf-8"))
ISLAND_PARTS = {"Crown", "Middle", "Thumb", "Forefinger", "Ring", "Little", "Outer Isles"}
X0, Y0, X1, Y1 = 4300, 250, 5480, 1860                  # the archipelago frame (box miles)

lab = np.load(os.path.join(B, "labels.npz"))["lab"][Y0:Y1, X0:X1]
h = np.load(os.path.join(B, "terrain.npz"))["h"][Y0:Y1, X0:X1].astype(np.float32)
kind = np.array(["none"] + [l["kind"] for l in L])
part = np.array([None] + [PLAN["parts"].get(l["key"]) for l in L], object)
isl = np.isin(part[lab], list(ISLAND_PARTS)) & np.isin(kind[lab], ("land", "volcanic", "mountains"))
_c, _n = ndimage.label(isl)                                 # the main (great) island only (user, 2026-12-09: "none
isl = _c == 1 + int(np.argmax(ndimage.sum(isl, _c, range(1, _n + 1))))   # outside of the main island")
water = np.isin(kind[lab], ("sea", "lake"))
lake = kind[lab] == "lake"
hh, ww = lab.shape

# ------------------------------------------------------------------ settings (the proposal)
A_RIVER = 40         # sq mi draining through a pixel before a river shows
A_MAJOR = 250        # a river whose whole basin is at least this is a main river (width 5, 11 lower down)
A_WIDE = 1e9         # drained area where a main river widens to 11
MIN_LEN = 16         # shorter main rivers are dropped (mi); tributaries need half
SMOOTH = 2.0
MIN_SEP = 9          # tributaries closer than this to another river at their source are dropped

# ------------------------------------------------------------------ flow: priority-flood fill, then steepest descent
z = ndimage.gaussian_filter(h, SMOOTH)     # big valleys, not every fold in the noise
z[~isl] = -1e9                                            # outlets: everything that isn't island land
filled = np.where(isl, np.inf, z).astype(np.float64)       # float64: the 1e-3 steps across flats must survive
done = ~isl
heap = []
# seed the queue with the outlet cells next to land
seed = (~isl) & ndimage.binary_dilation(isl, structure=np.ones((3, 3)))
for y, x in zip(*np.nonzero(seed)):
    heapq.heappush(heap, (float(z[y, x]), int(y), int(x)))
down = np.full((hh, ww, 2), -1, np.int32)                  # where each land cell drains to
N8 = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
while heap:
    v, y, x = heapq.heappop(heap)
    for dy, dx in N8:
        ny, nx = y + dy, x + dx
        if 0 <= ny < hh and 0 <= nx < ww and not done[ny, nx]:
            done[ny, nx] = True
            nv = max(float(z[ny, nx]), v + 1e-3)
            filled[ny, nx] = nv
            down[ny, nx] = (y, x)                           # drains towards the cell that reached it (on the filled surface)
            heapq.heappush(heap, (nv, ny, nx))
# accumulation: visit cells from high to low
ys, xs = np.nonzero(isl)
order = np.argsort(-filled[ys, xs])
acc = np.zeros((hh, ww), np.float32); acc[isl] = 1.0
for k in order:
    y, x = ys[k], xs[k]
    dy, dx = down[y, x]
    if dy >= 0 and isl[dy, dx]:
        acc[dy, dx] += acc[y, x]

# ------------------------------------------------------------------ the Tower's river (user, 2026-12-09): from the lake,
# through Agarzal (the flat farmland), to the sea at the foot of the Tower; a main ("blue") river
KEYID = {l["key"]: l["id"] for l in L}


def nearest(mask, x, y):
    ys_, xs_ = np.nonzero(mask)
    i = np.argmin((xs_ - (x - X0)) ** 2 + (ys_ - (y - Y0)) ** 2)
    return int(ys_[i]), int(xs_[i])


N4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
rng = np.random.default_rng(91)
wig = ndimage.gaussian_filter(rng.random((hh, ww)).astype(np.float32), 3.5); wig = (wig - wig.min()) / (wig.max() - wig.min())
d_wat = ndimage.distance_transform_edt(~water)
COST = (1.0 + np.maximum(ndimage.gaussian_filter(h, 2.0) - SEA, 0) / 1200.0 + 7.0 * wig ** 2   # low ground, gentle bends
        + 10.0 * np.exp(-d_wat / 4.0))                                                        # inland, not along a shore
lake_t = lab == KEYID["kotd_15782"]
sea_t = lab == KEYID["kotd_16147"]
shore_lake = isl & ndimage.binary_dilation(lake_t, structure=ndimage.generate_binary_structure(2, 1))
shore_sea = isl & ndimage.binary_dilation(sea_t, structure=ndimage.generate_binary_structure(2, 1))
agar = lab == KEYID["kotd_01222"]


def route(a, goal, avoid):
    """cheapest 4-connected path over island land from cell a to any cell of the goal mask"""
    dist = {a: 0.0}; prev = {}; pq = [(0.0, a)]
    while pq:
        d, c = heapq.heappop(pq)
        if goal[c]:
            p = [c]
            while p[-1] != a:
                p.append(prev[p[-1]])
            return p[::-1]
        if d > dist[c]:
            continue
        for dy, dx in N4:
            n = (c[0] + dy, c[1] + dx)
            if 0 <= n[0] < hh and 0 <= n[1] < ww and isl[n] and not avoid[n]:
                nd = d + COST[n]
                if nd < dist.get(n, 1e18):
                    dist[n] = nd; prev[n] = c; heapq.heappush(pq, (nd, n))
    raise SystemExit("no route for the Tower's river")


ax, ay = np.mean(np.nonzero(agar)[1]) + X0, np.mean(np.nonzero(agar)[0]) + Y0
# it rises at the Tower (user, 2026-12-09: "make sure the river comes from the tower"): the source is the Tower's
# location, as far from the sea as it gets; it flows west through Agarzal into the lake
twr = (lab == KEYID["kotd_01041"]) & isl
src = max(zip(*np.nonzero(twr & (d_wat >= 3))), key=lambda c: h[c]); src = (int(src[0]), int(src[1]))   # at the peak
mid = nearest(agar & ~ndimage.binary_dilation(~agar, iterations=3), ax - 6, ay)   # well inside Agarzal
shore_any = d_wat <= 1.0                                   # beside any water: only the mouth may be
leg1 = route(src, (np.arange(hh)[:, None] == mid[0]) & (np.arange(ww)[None, :] == mid[1]), shore_any)
leg2 = route(mid, shore_lake, shore_any & ~shore_lake)
tower = leg1 + leg2[1:]
# no pixel may touch the lake except the source, nor the sea except the mouth
assert len(set(tower)) == len(tower), "the Tower's river crosses itself"
tower_mask = np.zeros((hh, ww), bool)
for c in tower:
    tower_mask[c] = True
print(f"the Tower's river: {len(tower)} mi, from the Tower at box {src[1] + X0},{src[0] + Y0} through Agarzal "
      f"({int(sum(agar[c] for c in tower))} mi inside it) to the lake at {tower[-1][1] + X0},{tower[-1][0] + Y0}")

# ------------------------------------------------------------------ the other rivers: trace each from its source down
chan = isl & (acc >= A_RIVER)
# a channel cell's upstream channel neighbours
ups = {}
for y, x in zip(*np.nonzero(chan)):
    dy, dx = down[y, x]
    ups.setdefault((int(dy), int(dx)), []).append((int(y), int(x)))
mouths = [(int(y), int(x)) for y, x in zip(*np.nonzero(chan)) if not isl[down[y, x][0], down[y, x][1]]]


def trace(cell):
    """the river ending at `cell`: its main stem (upstream along the biggest branch), and its tributaries."""
    stem = [cell]
    while True:
        u = ups.get(stem[-1], [])
        if not u:
            break
        u = sorted(u, key=lambda c: -acc[c])
        stem.append(u[0])
    stem.reverse()                                          # source -> mouth
    tribs = []
    for c in stem:
        for t in sorted(ups.get(c, []), key=lambda c: -acc[c])[1:]:
            tribs.append(t)
    return stem, tribs


rivers = []                                                 # (cells source->mouth, basin, parent index or None)
queue = [(m, None) for m in mouths]
while queue:
    m, parent = queue.pop()
    stem, tribs = trace(m)
    rivers.append((stem, float(acc[m]), parent))
    me = len(rivers) - 1
    queue += [(t, me) for t in tribs]


def to4(cells):
    """8-connected steps -> 4-connected: a diagonal step gets an extra pixel, on island land where it can be"""
    out = [cells[0]]
    for (y0, x0), (y1, x1) in zip(cells, cells[1:]):
        if y0 != y1 and x0 != x1:
            a, b = (y0, x1), (y1, x0)
            ca = [c for c in (a, b) if isl[c]] or [a]
            out.append(min(ca, key=lambda c: filled[c]))
        out.append((y1, x1))
    return out


def simplify(cells):
    """cut out loops: where the line comes back beside itself, jump straight there (no pixel touches 3 others)"""
    pos = {c: i for i, c in enumerate(cells)}
    out, i = [], 0
    while i < len(cells):
        c = cells[i]; out.append(c)
        j = max([pos.get((c[0] + dy, c[1] + dx), -1) for dy, dx in N4] + [i + 1])
        i = j
    return out


def line4(p, q):
    """4-connected pixels from p to q (both (y, x))"""
    (y0, x0), (y1, x1) = p, q
    out = [p]
    n = max(abs(y1 - y0), abs(x1 - x0))
    for k in range(1, n + 1):
        c = (int(round(y0 + (y1 - y0) * k / n)), int(round(x0 + (x1 - x0) * k / n)))
        if c[0] != out[-1][0] and c[1] != out[-1][1]:
            out.append((out[-1][0], c[1]))
        if c != out[-1]:
            out.append(c)
    return out


def meander(cells, seed, amp=3.2):
    """natural bends: smooth the course, swing it from side to side (two wavelengths, tapered to nothing at both
    ends so source and mouth stay put), back to 4-connected pixels. Falls back to gentler bends, then none, if a bend
    would leave the island or touch water before the mouth."""
    if len(cells) < 10:
        return cells
    P = np.array(cells, np.float64)
    for _ in range(3):                                      # smooth away the pixel steps
        P[1:-1] = 0.25 * P[:-2] + 0.5 * P[1:-1] + 0.25 * P[2:]
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    t = np.gradient(P, axis=0); t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-6)[:, None]
    nrm = np.stack([-t[:, 1], t[:, 0]], 1)
    r = np.random.default_rng(seed)
    l1, l2, f1, f2 = r.uniform(16, 26), r.uniform(6, 9), r.uniform(0, 6.3), r.uniform(0, 6.3)
    taper = np.minimum(1, np.minimum(seg, seg[-1] - seg) / 8.0)
    for a in (amp, amp * 0.6, amp * 0.3):
        off = a * taper * (0.75 * np.sin(2 * np.pi * seg / l1 + f1) + 0.35 * np.sin(2 * np.pi * seg / l2 + f2))
        Q = np.round(P + nrm * off[:, None]).astype(int)
        Q[0], Q[-1] = cells[0], cells[-1]
        out = [tuple(Q[0])]
        for q in Q[1:]:
            out += line4(out[-1], tuple(q))[1:]
        out = simplify(out)
        inner = out[1:-1]
        if all(isl[c] for c in out) and not any(d_wat[c] <= 1.0 for c in inner[1:-1]):
            return out
    return cells


def touches(cells, allowed_end):
    """does the line touch another river anywhere but (for a tributary) its last pixel?"""
    for k, c in enumerate(cells):
        if k == len(cells) - 1 and allowed_end:
            if sum((c[0] + dy, c[1] + dx) in px for dy, dx in N4) != 1 or c in px:
                return True                                 # the junction must touch its parent at one pixel only
            continue
        if any((c[0] + dy, c[1] + dx) in px for dy, dx in N4) or c in px:
            return True
    return False


# keep: long enough, clear of the Tower's river, the longest MAX_MAINS mains; tributaries whose source isn't crowded
MAX_MAINS = 16
near_tower = ndimage.binary_dilation(tower_mask, iterations=6)
keep = [False] * len(rivers)
taken = tower_mask.copy()
mains = 0
for i in sorted(range(len(rivers)), key=lambda i: (rivers[i][2] is not None, -len(rivers[i][0]))):
    stem, basin, parent = rivers[i]
    if parent is not None and not keep[parent]:
        continue
    if len(stem) < (MIN_LEN if parent is None else MIN_LEN // 2):
        continue
    if any(near_tower[c] for c in stem):
        continue
    if parent is None:
        if mains >= MAX_MAINS:
            continue
    else:
        y0, x0 = stem[0]
        win = taken[max(0, y0 - MIN_SEP):y0 + MIN_SEP + 1, max(0, x0 - MIN_SEP):x0 + MIN_SEP + 1]
        if win.any():
            continue
    keep[i] = True
    mains += parent is None
    for c in stem:
        taken[c] = True

px = {}                                                     # (y, x) -> value
info = []
tower = meander(simplify(tower), 7, amp=3.6)
for k, c in enumerate(tower):                              # the widest river sizes (vanilla's great rivers): 11, then 15
    px[c] = 11 if k < len(tower) // 2 else 15
px[tower[0]] = 0
info.append(dict(id=1, name="the Tower's river", major=True, main=True, length=len(tower), basin=0,
                 mouth=(tower[-1][1] + X0, tower[-1][0] + Y0), into="lake"))
for i, (stem, basin, parent) in enumerate(rivers):
    if not keep[i]:
        continue
    root = i
    while rivers[root][2] is not None:
        root = rivers[root][2]
    major = rivers[root][1] >= A_MAJOR
    end = tuple(int(v) for v in down[stem[-1]])             # the water or the parent's cell it runs into
    cells = simplify(to4(stem + [end]))[:-1]
    while cells and not isl[cells[-1]]:
        cells.pop()
    cells = meander(cells, 100 + i)
    if len(cells) < 2 or touches(cells, parent is not None):
        continue
    vals = [5 if (major and (parent is None or acc[c] >= A_MAJOR)) else 4 for c in cells]
    vals[0] = 0
    if parent is not None:
        vals[-1] = 1
    for c, v in zip(cells, vals):
        px[c] = v
    info.append(dict(id=len(info) + 1, major=major, main=parent is None, length=len(cells), basin=int(basin),
                     mouth=(cells[-1][1] + X0, cells[-1][0] + Y0),
                     into="lake" if lake[end] else ("sea" if parent is None else "river")))

# Agarzal's city on the west bank of the Tower's river (user, 2026-12-09), 3-5 mi from the water, inside the location
_riv = np.zeros((hh, ww), bool)
for c in tower:
    _riv[c] = True
_d_riv = ndimage.distance_transform_edt(~_riv)
_d_edge = ndimage.distance_transform_edt(agar)
_east = {}
for (y_, x_) in tower:
    if agar[y_, x_]:
        _east[y_] = max(_east.get(y_, -1), x_)
_cand = [(y_, x_) for y_, x_ in zip(*np.nonzero(agar & (_d_riv >= 3) & (_d_riv <= 5) & (_d_edge >= 2)))
         if y_ in _east and x_ < _east[y_]]
assert _cand, "no room for Agarzal's city west of the river"
cy_, cx_ = max(_cand, key=lambda c: (_d_edge[c], -abs(_d_riv[c] - 3.5)))
CITY = {"kotd_01222": [int(cx_ + X0 + BX), int(cy_ + Y0 + BY)]}
json.dump(CITY, open(os.path.join(HERE, "dawn_city_positions.json"), "w"))
print("Agarzal's city at box", cx_ + X0, cy_ + Y0, f"({_d_riv[cy_, cx_]:.1f} mi from the river)")

json.dump({"frame": [X0, Y0, X1, Y1],
           "pixels": [[int(x + X0 + BX), int(y + Y0 + BY), int(v)] for (y, x), v in px.items()],
           "rivers": info}, open(os.path.join(HERE, "dawn_rivers.json"), "w"), indent=0)

# ------------------------------------------------------------------ preview (colour-blind safe: blues and white on grey)
hs = ndimage.gaussian_filter(h, 1.2)
gy, gx = np.gradient(hs)
shade = np.clip(0.75 + (gx - gy) / 900.0, 0.35, 1.25)
img = np.zeros((hh, ww, 3), np.float32)
img[:] = (30, 52, 96)
lk = lake
img[isl] = (np.array([212, 205, 188]) * shade[isl, None])
img[lk] = (70, 110, 170)
other_land = ~isl & ~water
img[other_land] = (150, 145, 135)
bd = np.zeros(lab.shape, bool); bd[:, 1:] |= lab[:, 1:] != lab[:, :-1]; bd[1:] |= lab[1:] != lab[:-1]
img[bd & isl] *= 0.82
COLV = {0: (255, 255, 255), 1: (255, 255, 255), 4: (60, 150, 230), 5: (10, 70, 200), 11: (0, 20, 110)}
big = np.zeros((hh, ww), np.uint8)
for (y, x), v in px.items():
    big[y, x] = 11 if v == 11 else 5 if v == 5 else 4
for v in (4, 5, 11):                                        # draw thicker in the preview so the lines read
    m = ndimage.binary_dilation(big == v, iterations=1 if v == 4 else 2 if v == 5 else 3)
    img[m & ~water] = COLV[v]
for (y, x), v in px.items():
    if v == 0:
        img[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = (255, 255, 255)
ag_edge = agar & ndimage.binary_dilation(~agar)
img[ag_edge] = (255, 220, 0)                                # Agarzal's border, yellow
im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
_d = ImageDraw.Draw(im)
_tw = lab == KEYID["kotd_01041"]; _ty, _tx = np.nonzero(_tw)
_d.regular_polygon((float(_tx.mean()), float(_ty.mean()), 6), 5, fill=(255, 255, 255), outline=(0, 0, 0))
S = 2
im2 = im.resize((ww * S // 2, hh * S // 2), Image.LANCZOS) if S != 2 else im
F = ImageFont.truetype("arial.ttf", 18)
lines = [f"Proposed rivers on the main island, traced downhill over the relief. {sum(r['main'] for r in info)} rivers reach the sea or a lake, "
         f"{sum(not r['main'] for r in info)} tributaries; {sum(r['length'] for r in info)} miles in all.",
         "Dark blue = main rivers. Light blue = streams. White dot = source. Star = the Tower; yellow outline = Agarzal.",
         "Draw on this to move, add or remove rivers. Nothing is in the mod yet."]
band = Image.new("RGB", (im.width, 20 + 26 * len(lines)), (255, 255, 255)); db = ImageDraw.Draw(band)
for k, t in enumerate(lines):
    db.text((10, 8 + 26 * k), t, fill=(0, 0, 0), font=F)
out = Image.new("RGB", (im.width, band.height + im.height)); out.paste(band, (0, 0)); out.paste(im, (0, band.height))
out.save(os.path.join(OUT, "01_rivers.png"))
im.crop((4560 - X0, 250 - Y0, 5440 - X0, 960 - Y0)).resize((1320, 1065), Image.LANCZOS).save(os.path.join(OUT, "02_crown_isles_close.png"))
tot_land = int(isl.sum())
print(f"rivers: {sum(r['main'] for r in info)} mains, {sum(not r['main'] for r in info)} tributaries, "
      f"{sum(r['length'] for r in info)} mi on {tot_land} sq mi of island land = "
      f"{1000 * sum(r['length'] for r in info) / tot_land:.0f} mi per 1000 sq mi (vanilla France ~22)")
