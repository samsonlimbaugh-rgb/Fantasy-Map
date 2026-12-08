"""RETIRED 2026-12-08: the map it made is frozen in base/ (freeze.py). Kept for reference; never rerun it for the whole map.

Kingdom of the Dawn, map step 2: the ground and the locations at 1 px per mile, from source/parsed.npz.

Usage: python gen.py [--out DIR] [--stage ground|all]      (default out: world/)

User, 2026-12-07: "locations should be 1pxl per mile like vanilla ... similar locations sizes to europe"; the central
landmass is 2,700 miles coast to coast (drawn on sheet 01: 3.695 mi per picture px); "do mountains like we did lotr,
impassible mountains with passes"; the volcano land is "harsh but playable"; densities, impassable land, wasteland and
the picture's edges as drawn on sheets 01-03 (parse.py).

Ground: the world sits in the middle of the 16384x8192 map. The picture's coast is upscaled through its signed
distance field and a noise warp, so coasts wander at the scale of miles instead of following the picture's pixels.
Beyond the picture's edge: a band of sea where the user drew "open sea", an impassable wall where the user drew
"mountain wall" or "land, fill in later" (the wall is a placeholder there). Enclosed water is a lake.
Mountain ranges (the black loops round the drawn ranges): an impassable ridge down the middle with passes through it,
passable mountain locations on both sides. The black loop round the western forest is impassable as a whole.
Locations: blue-noise seeds at each zone's size, every pixel to its nearest seed in warped space (borders wander);
each kind of ground is cut separately so no location mixes kinds; every location is one piece.
"""
import collections, json, math, os, sys, time
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.join(HERE, "world")
STAGE = sys.argv[sys.argv.index("--stage") + 1] if "--stage" in sys.argv else "all"
if os.path.abspath(OUT) == os.path.join(HERE, "base"):
    sys.exit("base/ is the frozen map (2026-12-08): gen.py may not write it. Region passes edit base/ instead.")
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
FOUR = ndimage.generate_binary_structure(2, 1)


def log(*a):
    print("[%5.0fs]" % (time.time() - T0), *a, flush=True)


P = np.load(os.path.join(HERE, "source", "parsed.npz"))
MI = float(P["mi_per_px"])
EDGES = json.loads(str(P["edges"]))
H, W = P["land"].shape
CANVAS = (8192, 16384)
WF, HF = int(round(W * MI)), int(round(H * MI))
# placement (user, 2026-12-07: the iron cross / eagle core "where it should be on the globe", the dense south-east
# about Egypt). The two are 2,180 mi apart here but Vienna-Cairo is ~1,190 px on vanilla's map, so both can't hold:
# the core (picture 930, 260) goes to Berlin's height on vanilla's map (y 1737) and central Europe's x (8400);
# the dense south-east then lies at the height of Nubia / the Red Sea (vanilla y ~3900).
CORE_PIC, CORE_CANVAS = (930, 260), (8400, 1737)
X0 = int(round(CORE_CANVAS[0] - (CORE_PIC[0] + 0.5) * MI)); Y0 = int(round(CORE_CANVAS[1] - (CORE_PIC[1] + 0.5) * MI))
M = 160                                                        # band beyond the picture's edge (mi = px)
BW, BH = WF + 2 * M, HF + 2 * M
log(f"picture {W}x{H}, {MI:.3f} mi/px -> world {WF}x{HF} mi; box {BW}x{BH} at canvas ({X0 - M},{Y0 - M})")
rng = np.random.default_rng(7001)


# ------------------------------------------------------------------ noise (value noise, as the Ages of Middle Earth tools)
def _hash(i, j, seed):
    v = np.sin(i * 127.1 + j * 311.7 + seed * 74.7) * 43758.5453
    return v - np.floor(v)


def vnoise(x, y, freq, seed):
    X, Y = x * freq, y * freq
    i, j = np.floor(X), np.floor(Y)
    fx, fy = X - i, Y - j
    ux, uy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a = _hash(i, j, seed); b = _hash(i + 1, j, seed)
    c = _hash(i, j + 1, seed); d = _hash(i + 1, j + 1, seed)
    return (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uy


def fbm(x, y, lam, seed, octaves=4):
    s, amp, tot = 0.0, 1.0, 0.0
    for o in range(octaves):
        s = s + amp * vnoise(x, y, 2 ** o / lam, seed + 17 * o)
        tot += amp; amp *= 0.5
    return s / tot


def sn(x, y, lam, seed, octaves=4):                           # signed noise, about -1..1
    return 2 * fbm(x, y, lam, seed, octaves) - 1


# ------------------------------------------------------------------ picture fields
land_p = P["land"]
sdf = ndimage.distance_transform_edt(land_p) - ndimage.distance_transform_edt(~land_p)
sdf = ndimage.gaussian_filter(sdf.astype(np.float32), 0.6)
# small islands: the picture's black outline makes them fat; trim ~2.6 mi off islands under ~20,000 sq mi
comp_p, comp_area_p = P["comp"], P["comp_area"].astype(np.float32)
sdf -= np.where(comp_area_p < 1500, 0.7, 0.0).astype(np.float32)
# roughness of the coast: full in the west, none on the eastern ocean (the user: "the coast of the eastern ocean is
# good, the west could you make a little more natural looking"); scaled down on tiny islands so they survive
rough_x = np.clip((950 - np.arange(W)) / 250.0, 0, 1).astype(np.float32)
rough_p = rough_x[None, :] * np.clip(np.sqrt(comp_area_p / np.pi) / 6.0, 0.35, 1.0)
imp = P["impassable"] & land_p
lb_imp, n_imp = ndimage.label(imp)
sizes = np.bincount(lb_imp.ravel()); sizes[0] = 0
# the western forest is the big piece at the left edge; the others are mountain ranges
left_ids = set(np.unique(lb_imp[:, :3]).tolist()) - {0}
forest_ids = [i for i in left_ids if sizes[i] > 2000]
range_ids = [i for i in range(1, n_imp + 1) if i not in forest_ids and sizes[i] > 50]
forest_p = np.isin(lb_imp, forest_ids)
range_lab_p = np.zeros_like(lb_imp)
for k, i in enumerate(range_ids, 1):
    range_lab_p[lb_imp == i] = k
log("forest px", int(forest_p.sum()), "ranges", len(range_ids), [int(sizes[i]) for i in range_ids])
dcode_p = np.zeros((H, W), np.int8)                            # 0 normal, 1 dense, 2 sparse, 3 very sparse
dcode_p[P["dense"]] = 1; dcode_p[P["sparse"]] = 2; dcode_p[P["very_sparse"]] = 3
FIELDS = {"forest": forest_p, "waste": P["wasteland"], "tan": P["tan"], "volc": P["volcanic"],
          "d1": dcode_p == 1, "d2": dcode_p == 2, "d3": dcode_p == 3}
for k in range(1, len(range_ids) + 1):
    FIELDS[f"r{k}"] = range_lab_p == k
FIELDS = {k: ndimage.gaussian_filter(v.astype(np.float32), 0.7) for k, v in FIELDS.items()}


def edge_code(side, pos):
    arr = EDGES[side]
    return arr[int(np.clip(pos // 8, 0, len(arr) - 1))]


CODE = {"sea": 0, "wall": 1, "later": 2}
edge_tab = {s: np.array([CODE[c] for c in EDGES[s]], np.int8) for s in EDGES}

# ------------------------------------------------------------------ the ground, chunk by chunk
# kinds: 0 flat land, 1 volcanic, 2 mountain flank (passable), 3 wasteland, 4 impassable forest, 5 impassable ridge,
#        6 edge wall (impassable), 7 lake, 8 sea, 9 void (outside the box)
KIND_NAMES = ["land", "volcanic", "mountains", "wasteland", "impassable forest", "impassable ridge", "edge wall",
              "lake", "sea"]
ground = np.zeros((BH, BW), np.int8)
dens = np.zeros((BH, BW), np.int8)
tanm = np.zeros((BH, BW), bool)
rng_lab = np.zeros((BH, BW), np.int8)
cid = np.zeros((BH, BW), np.int32)
CH = 384
for y0 in range(0, BH, CH):
    y1 = min(y0 + CH, BH)
    yy, xx = np.mgrid[y0:y1, 0:BW].astype(np.float64)
    u = (xx + 0.5 - M) / MI - 0.5; v = (yy + 0.5 - M) / MI - 0.5
    # coast
    wu = 1.0 * sn(xx, yy, 25, 101) + 0.35 * sn(xx, yy, 8, 103, 3)
    wv = 1.0 * sn(xx, yy, 25, 102) + 0.35 * sn(xx, yy, 8, 104, 3)
    rf = ndimage.map_coordinates(rough_p, [v, u], order=1, mode="nearest")
    wu += rf * (1.4 * sn(xx, yy, 40, 115) + 0.6 * sn(xx, yy, 12, 117, 3))
    wv += rf * (1.4 * sn(xx, yy, 40, 116) + 0.6 * sn(xx, yy, 12, 118, 3))
    lf = ndimage.map_coordinates(sdf, [v + wv, u + wu], order=1, mode="nearest")
    lf += 0.45 * sn(xx, yy, 6, 105) * 0.5 + 0.2 * sn(xx, yy, 2, 106, 3) * 0.5
    lf += rf * (0.9 * sn(xx, yy, 15, 121) + 0.4 * sn(xx, yy, 4, 122, 3))
    cid[y0:y1] = ndimage.map_coordinates(comp_p, [v + wv, u + wu], order=0, mode="nearest")
    # beyond the picture's edge: which side, and what the user drew there (the cut line wanders)
    o_l, o_r, o_t, o_b = -u, u - (W - 1), -v, v - (H - 1)
    O = np.stack([o_l, o_r, o_t, o_b])
    side = np.argmax(O, 0); o = O.max(0) + 2.0 * sn(xx, yy, 20, 107, 3)
    code = np.zeros(u.shape, np.int8)
    for si, sname in enumerate(("left", "right", "top", "bottom")):
        sel = side == si
        pos = (v[sel] if sname in ("left", "right") else u[sel])
        tab = edge_tab[sname]
        code[sel] = tab[np.clip((pos // 8).astype(int), 0, len(tab) - 1)]
    sea_edge = code == 0
    lf[sea_edge] -= np.maximum(0, o[sea_edge] + 4) * 0.8      # the coast bends in before an open-sea edge
    land = lf > 0
    wall = (~sea_edge) & (o > 0)
    land &= ~(sea_edge & (o > 0))
    # zones: a stronger warp, so their edges wander
    cu = 1.6 * sn(xx, yy, 35, 111) + 0.6 * sn(xx, yy, 10, 113, 3)
    cv = 1.6 * sn(xx, yy, 35, 112) + 0.6 * sn(xx, yy, 10, 114, 3)
    smp = lambda k, du=cu, dv=cv: ndimage.map_coordinates(FIELDS[k], [v + dv, u + du], order=1, mode="nearest") > 0.5
    g = np.full(u.shape, 8, np.int8)
    g[land] = 0
    vol = smp("volc") & land; g[vol] = 1
    wst = smp("waste") & land; g[wst] = 3
    frs = smp("forest") & land; g[frs] = 4
    # ranges: a gentler warp, the ridges are cut afterwards
    ru, rv = 0.6 * cu, 0.6 * cv
    for k in range(1, len(range_ids) + 1):
        rk = smp(f"r{k}", ru, rv) & land
        g[rk] = 2
        rng_lab[y0:y1][rk] = k
    g[wall] = 6
    ground[y0:y1] = g
    d = np.zeros(u.shape, np.int8)
    for k in (1, 2, 3):
        d[smp(f"d{k}")] = k
    dens[y0:y1] = d
    tanm[y0:y1] = smp("tan") & land
log("ground sampled")
# straits the picture draws too thin (loops.json water_channels): carved again at full size, ~10 mi wide
from PIL import ImageDraw
_ch = Image.new("1", (BW, BH), 0); _d = ImageDraw.Draw(_ch)
for seg in json.load(open(os.path.join(HERE, "loops.json"), encoding="utf-8")).get("water_channels", []):
    _d.line([(M + (x + 0.5) * MI, M + (y + 0.5) * MI) for x, y in seg], fill=1, width=10)
ground[np.array(_ch, bool)] = 8

# ridges: the middle of each range, with passes
# islands stay apart: where land of two different pieces of the picture comes within ~3 mi, open the sea between
landlike = (ground <= 5)
cl = np.where(landlike, cid, 0)
mx = ndimage.maximum_filter(cl, size=7)
mn = ndimage.minimum_filter(np.where(landlike, cid, np.iinfo(np.int32).max), size=7)
barrier = landlike & ((mx != cl) | (mn != cl))
ground[barrier] = 8
log("sea opened between pieces that touched:", int(barrier.sum()), "px")
del cl, mx, mn, barrier
ridge = np.zeros((BH, BW), bool)
passes = []
for k in range(1, len(range_ids) + 1):
    m = rng_lab == k
    sl = ndimage.find_objects(m.astype(np.int8))[0]
    sl = (slice(max(sl[0].start - 2, 0), sl[0].stop + 2), slice(max(sl[1].start - 2, 0), sl[1].stop + 2))
    sub = m[sl]
    dt = ndimage.distance_transform_edt(sub)
    ys, xs = np.nonzero(sub)
    c = np.array([ys.mean(), xs.mean()])
    cov = np.cov(np.c_[ys, xs].T); ev, evec = np.linalg.eigh(cov); ax = evec[:, 1]
    t = (ys - c[0]) * ax[0] + (xs - c[1]) * ax[1]
    tmin, tmax = t.min(), t.max(); length = tmax - tmin
    yy, xx = np.mgrid[sl[0], sl[1]].astype(np.float64)
    wob = sn(xx, yy, 18, 200 + k, 3)
    r = dt >= np.maximum(0.40 * dt.max(), 6) * (1 + 0.25 * wob)    # the ridge narrows toward the range's ends
    # passes: one per ~350 mi of range, at least one
    npass = max(1, int(round(length / 350)))
    tt = (yy - sl[0].start - c[0]) * ax[0] + (xx - sl[1].start - c[1]) * ax[1]     # c is in the box's own coordinates
    for j in range(npass):
        tp = tmin + length * (j + 1) / (npass + 1) + rng.uniform(-0.08, 0.08) * length
        gap = np.abs(tt - tp) < 11 + 4 * sn(xx, yy, 9, 300 + 7 * k + j, 2)
        r &= ~gap
        passes.append((k, float(tp - tmin), float(length)))
        log(f"    pass {j + 1}: {int((gap & sub).sum())} px of range opened")
    r &= sub
    ridge[sl] |= r
    log(f"range {k}: {length:.0f} mi long, {npass} pass(es), ridge {int(r.sum())} px of {int(sub.sum())}")
ground[ridge & (ground == 2)] = 5

# hairline water (under ~5 mi wide: the picture's black lines read as water) becomes land; the carved straits are 10 mi
water = ground == 8
thin = water & ~ndimage.binary_opening(water, iterations=2)
idx = ndimage.distance_transform_edt(thin | water, return_distances=False, return_indices=True)
ground[thin] = ground[idx[0][thin], idx[1][thin]]
log("hairline water filled:", int(thin.sum()), "px")
# water: joined to the box edge or the open-sea band = sea; enclosed = lake
water = ground == 8
wl, n = ndimage.label(water, FOUR)
edge_ids = set(np.unique(np.r_[wl[0], wl[-1], wl[:, 0], wl[:, -1]]).tolist()) - {0}
wsz = np.bincount(wl.ravel())
lake = water & ~np.isin(wl, list(edge_ids))
big = [(int(wsz[i]), i) for i in range(1, n + 1) if i not in edge_ids and wsz[i] > 15000]
log("enclosed water bodies over 15,000 sq mi:", sorted(big, reverse=True)[:5])
ground[lake] = 7
# lake slivers caught against the edge wall are leftovers of the picture's frame: land
ll, nl = ndimage.label(lake, FOUR)
touch = np.unique(ll[ndimage.binary_dilation(ground == 6, iterations=2) & lake])
touch = touch[touch > 0]
ground[np.isin(ll, touch)] = 0
log("lake slivers against the edge wall turned to land:", len(touch))
iy, ix = int(M + 470.5 * MI), int(M + 900.5 * MI)
log("inland sea:", "sea" if ground[iy, ix] == 8 else "LAKE (closed off)" if ground[iy, ix] == 7 else "not water?")
# land crumbs (under 40 px) in the water are dropped; water specks (under 40 px) in the land are filled with land
for is_land in (True, False):
    m = (ground <= 6) if is_land else (ground >= 7)
    lb, n = ndimage.label(m, FOUR); sz = np.bincount(lb.ravel()); sz[0] = 1 << 30
    ground[(sz[lb] < 40) & m] = 8 if is_land else 0
counts = np.bincount(ground.ravel(), minlength=10)
log("ground px:", {KIND_NAMES[i]: int(counts[i]) for i in range(9)})
np.savez_compressed(os.path.join(OUT, "ground.npz"), ground=ground, dens=dens, tan=tanm, box=np.array([X0 - M, Y0 - M, BW, BH]),
                    passes=np.array(passes))
if STAGE == "ground":
    sys.exit(0)

# ------------------------------------------------------------------ locations
D4 = 4


def down(m):
    return m[D4 // 2::D4, D4 // 2::D4]


def darts(cand_y, cand_x, radius, n_cand):
    order = rng.permutation(len(cand_y))[:n_cand]
    cy, cx, rr = cand_y[order], cand_x[order], radius[order]
    cell = max(float(rr.min()), 8.0)
    grid = collections.defaultdict(list)
    out = []
    for y, x, r in zip(cy.tolist(), cx.tolist(), rr.tolist()):
        gy, gx = int(y // cell), int(x // cell); k = int(math.ceil(r / cell))
        ok = True
        for j in range(gy - k, gy + k + 1):
            for i in range(gx - k, gx + k + 1):
                for (yy2, xx2) in grid.get((j, i), ()):
                    if (yy2 - y) ** 2 + (xx2 - x) ** 2 < r * r:
                        ok = False; break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            grid[(gy, gx)].append((y, x)); out.append((y, x))
    return np.array(out, float).reshape(-1, 2)


def seeds_for(mask, target_px):
    m4 = down(mask)
    ys, xs = np.nonzero(m4)
    if len(ys) == 0:
        return np.zeros((0, 2))
    tg = down(target_px)[ys, xs] if np.ndim(target_px) else np.full(len(ys), float(target_px))
    fy = ys * D4 + D4 // 2 + rng.random(len(ys)) * D4 - D4 / 2
    fx = xs * D4 + D4 // 2 + rng.random(len(ys)) * D4 - D4 / 2
    expected = float((D4 * D4 / tg).sum())
    keep = rng.random(len(ys)) < (tg.min() / tg)
    S = darts(fy[keep], fx[keep], 0.82 * np.sqrt(tg[keep]), min(int(keep.sum()), int(40 * expected) + 1000))
    P4 = np.c_[ys * D4 + 2.0, xs * D4 + 2.0]
    for _ in range(2):
        _, a = cKDTree(S).query(P4, workers=-1)
        cnt = np.bincount(a, minlength=len(S)); ok = cnt > 0
        S[ok, 0] = np.bincount(a, P4[:, 0], len(S))[ok] / cnt[ok]
        S[ok, 1] = np.bincount(a, P4[:, 1], len(S))[ok] / cnt[ok]
        S = S[ok]
    log(f"  seeds {len(S)} (expected ~{expected:.0f})")
    return S


def warp(fy, fx, octs, seed):
    wx = np.zeros(fx.shape, np.float32); wy = np.zeros(fx.shape, np.float32)
    for j, (amp, lam) in enumerate(octs):
        wx += amp * (fbm(fx, fy, lam, seed + 2 * j) - 0.5)
        wy += amp * (fbm(fx, fy, lam, seed + 1 + 2 * j) - 0.5)
    return wy, wx


OCT_LAND = ((20.0, 16.0), (9.0, 5.0), (2.6, 1.5))
OCT_BIG = ((40.0, 40.0), (14.0, 10.0), (3.0, 2.5))
lab = np.zeros((BH, BW), np.int32)
kinds = []


def assign(mask, S, kind, octs, seed):
    base = len(kinds)
    kinds.extend([kind] * len(S))
    sy, sx = warp(S[:, 0], S[:, 1], octs, seed)
    T = cKDTree(np.c_[S[:, 0] + sy, S[:, 1] + sx])
    for y0 in range(0, BH, 512):
        ys, xs = np.nonzero(mask[y0:y0 + 512])
        if not len(ys):
            continue
        fy, fx = (ys + y0 + .5).astype(np.float64), (xs + .5).astype(np.float64)
        wy, wx = warp(fy, fx, octs, seed)
        _, a = T.query(np.c_[fy + wy, fx + wx], workers=-1)
        lab[ys + y0, xs] = base + 1 + a


# location size (sq mi) by drawn density: dense ~ Western Europe, normal ~ Europe's average
SIZE = {1: 380.0, 0: 520.0, 2: 1000.0, 3: 2500.0}
tgt = np.vectorize(SIZE.get)(dens).astype(np.float32)
# the drawn blocks blend over ~100 mi instead of stepping at the line, vary +-15% over ~150 mi, and are ~12% finer
# within 25 mi of the sea (coasts were busier); small islands get few, larger locations (user: islands of "5-8
# locations when they should only be a few")
lt = ndimage.gaussian_filter(np.log(tgt), 45)
yy, xx = np.mgrid[0:BH:8, 0:BW:8].astype(np.float64)
vary = ndimage.zoom(0.15 * sn(xx, yy, 150, 401, 3), 8, order=1)[:BH, :BW]
tgt = np.exp(lt + vary).astype(np.float32)
del lt, vary, yy, xx
dsea = ndimage.distance_transform_edt(ground != 8)
tgt[dsea < 25] *= 0.88
del dsea
ll, nll = ndimage.label(ground <= 5, FOUR)
lsz = np.bincount(ll.ravel()); lsz[0] = 0
small_isle = (lsz < 12000)[ll] & (ll > 0)
tgt[small_isle] = np.maximum(tgt[small_isle], 1400)
log("small islands (under 12,000 sq mi):", int(((lsz > 0) & (lsz < 12000)).sum()), "- their locations ~1,400 sq mi")
del ll, small_isle
dland = ndimage.distance_transform_edt(ground >= 7).astype(np.float32)
PLAN = [  # kind, mask, size, warp
    (0, ground == 0, tgt, OCT_LAND),
    (1, ground == 1, np.maximum(tgt * 1.5, 900), OCT_LAND),
    (2, ground == 2, np.maximum(tgt * 1.6, 900), OCT_LAND),
    (3, ground == 3, 4000.0, OCT_BIG),
    (4, ground == 4, 6000.0, OCT_BIG),
    (5, ground == 5, 3000.0, OCT_LAND),
    (6, ground == 6, 9000.0, OCT_BIG),
    (7, ground == 7, 1500.0, OCT_LAND),
    (8, ground == 8, 3200.0 + np.clip((dland - 60) / 340, 0, 1) * 16800.0, OCT_BIG),   # ~3,200 sq mi within 60 mi of land (vanilla Europe's median: 3,274), up to ~20,000 in open ocean
]
for kind, mask, size, octs in PLAN:
    log("seeding", KIND_NAMES[kind], int(mask.sum()), "px")
    S = seeds_for(mask, size)
    if len(S) == 0:
        # small areas with no seed (a lone lake, a narrow strip): one seed at their deepest point
        lb, n = ndimage.label(mask, FOUR)
        S = np.array([np.unravel_index(np.argmax(ndimage.distance_transform_edt(lb == i)), lb.shape) for i in range(1, n + 1)], float)
    assign(mask, S, kind, octs, 7100 + 10 * kind)
del dland, tgt
MINSIZE = {0: 100, 1: 300, 2: 250, 3: 1000, 4: 1500, 5: 500, 6: 2000, 7: 120, 8: 1500}


def onepiece(passes=3):
    for ps in range(passes):
        karr = np.array(kinds, np.int8)
        moved = 0
        for v, sl in enumerate(ndimage.find_objects(lab), start=1):
            if sl is None:
                continue
            sl = (slice(max(sl[0].start - 1, 0), min(sl[0].stop + 1, BH)), slice(max(sl[1].start - 1, 0), min(sl[1].stop + 1, BW)))
            sub = lab[sl]; m = sub == v
            lb, n = ndimage.label(m, FOUR)
            if n < 2:
                continue
            sz = np.bincount(lb.ravel(), minlength=n + 1); sz[0] = 0
            big = int(np.argmax(sz))
            for c in range(1, n + 1):
                if c == big:
                    continue
                pcm = lb == c
                ring = ndimage.binary_dilation(pcm, FOUR) & ~pcm
                nb = sub[ring]; nb = nb[(nb > 0) & (nb != v)]
                if len(nb) and nb.max() > len(karr):       # a piece made its own location earlier in this pass
                    karr = np.array(kinds, np.int8)
                same = nb[karr[nb - 1] == karr[v - 1]]
                if len(same):
                    sub[pcm] = collections.Counter(same.tolist()).most_common(1)[0][0]; moved += 1
                elif sz[c] >= 60 or not len(nb):         # an island of its own
                    kinds.append(int(karr[v - 1])); sub[pcm] = len(kinds); moved += 1
                else:                                     # a crumb: joins its neighbour (and takes its kind)
                    sub[pcm] = collections.Counter(nb.tolist()).most_common(1)[0][0]; moved += 1
        log(f"  one-piece pass {ps}: {moved} pieces moved")
        if not moved:
            break


def merge_small():
    karr = np.array(kinds, np.int8)
    cnt = np.bincount(lab.ravel(), minlength=len(kinds) + 1)
    objs = ndimage.find_objects(lab)
    moved = 0
    for v in np.argsort(cnt[1:]) + 1:
        v = int(v)
        if cnt[v] == 0 or cnt[v] >= MINSIZE[int(karr[v - 1])] or objs[v - 1] is None:
            continue
        sl = objs[v - 1]
        sl = (slice(max(sl[0].start - 1, 0), min(sl[0].stop + 1, BH)), slice(max(sl[1].start - 1, 0), min(sl[1].stop + 1, BW)))
        sub = lab[sl]; m = sub == v
        ring = ndimage.binary_dilation(m, FOUR) & ~m
        nb = sub[ring]; nb = nb[(nb > 0) & (nb != v)]
        nb = nb[karr[nb - 1] == karr[v - 1]]
        if len(nb):
            u2 = collections.Counter(nb.tolist()).most_common(1)[0][0]
            sub[m] = u2; cnt[u2] += cnt[v]; cnt[v] = 0; moved += 1
    log("  small locations merged:", moved)


log("clean-up")
onepiece()
merge_small()
onepiece(passes=2)
# renumber
cnt = np.bincount(lab.ravel(), minlength=len(kinds) + 1)
present = np.nonzero(cnt[1:] > 0)[0] + 1
remap = np.zeros(len(kinds) + 1, np.int32); remap[present] = np.arange(1, len(present) + 1)
lab = remap[lab]
kinds = np.array(kinds, np.int8)[present - 1]
N = len(kinds)
area = np.bincount(lab.ravel(), minlength=N + 1)[1:]
idx = np.arange(1, N + 1)
ys_sum = ndimage.sum(np.broadcast_to(np.arange(BH)[:, None], (BH, BW)), lab, idx)
xs_sum = ndimage.sum(np.broadcast_to(np.arange(BW)[None, :], (BH, BW)), lab, idx)
dmode = ndimage.median(dens, lab, idx)
locs = [dict(id=int(i + 1), kind=KIND_NAMES[int(kinds[i])], area=int(area[i]), density=int(dmode[i]),
             cx=round(float(xs_sum[i] / area[i]), 1), cy=round(float(ys_sum[i] / area[i]), 1)) for i in range(N)]
json.dump(dict(box=[int(X0 - M), int(Y0 - M), int(BW), int(BH)], mi_per_picture_px=MI, locations=locs),
          open(os.path.join(OUT, "locations.json"), "w", encoding="utf-8"), indent=0)
np.savez_compressed(os.path.join(OUT, "labels.npz"), lab=lab)
log("locations", N)
by = collections.defaultdict(list)
for l in locs:
    key = l["kind"] + ("" if l["kind"] not in ("land", "volcanic", "mountains") else " / " + ["normal", "dense", "sparse", "very sparse"][l["density"]])
    by[key].append(l["area"])
for k in sorted(by):
    a = np.array(by[k])
    log(f"  {k:32s} {len(a):6d}  median {np.median(a):7.0f} sq mi  (10%-90%: {np.percentile(a, 10):.0f}-{np.percentile(a, 90):.0f})")
