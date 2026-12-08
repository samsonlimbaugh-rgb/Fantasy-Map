"""Kingdom of the Dawn: trees, grass, reeds and rocks from each location's template (after build_game.py and
locators.py). Adapted from Ages of Middle Earth's genveg.py (densities measured there against vanilla's own bins).

Usage: python vegetation.py [MOD_ROOT]

Bin format: float32 x10 per instance: x, y(0), z, qx, qy, qz, qw, sx, sy, sz; x = map px, z = 8192 - map py.
The vegetation of a location (forest, woods, grasslands, farmland, sparse, desert) and its climate decide the trees;
the impassable western forest is planted as the densest old forest. Seeded: the same templates give the same trees.
No bake needed: the game reads these files directly.
"""
import json, os, re, sys
import numpy as np
from scipy import ndimage
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__))
MOD = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(MOD, "in_game", "gfx", "map", "map_objects")
J = json.load(open(os.path.join(HERE, "base", "locations.json"), encoding="utf-8"))
BX, BY, BW, BH = J["box"]
L = J["locations"]
lab = np.load(os.path.join(HERE, "base", "labels.npz"))["lab"]
H, W = lab.shape
tpl = open(os.path.join(MOD, "in_game", "map_data", "location_templates.txt"), encoding="utf-8-sig").read()
T = {}
for m in re.finditer(r"^([a-z0-9_]+) = \{([^}]*)\}", tpl, re.M):
    T[m.group(1)] = dict(re.findall(r"(\w+) = (\w+)", m.group(2)))
rng = np.random.default_rng(1337)


def per_loc(fn):
    return np.array([0.0] + [fn(l, T.get(l["key"], {})) for l in L], np.float32)[lab]


OWN = ("land", "volcanic", "mountains")
veg = lambda *v: per_loc(lambda l, t: 1.0 if l["kind"] in OWN and t.get("vegetation") in v else 0.0)
clim = lambda *c: per_loc(lambda l, t: 1.0 if t.get("climate") in c else 0.0)
topo = lambda *v: per_loc(lambda l, t: 1.0 if t.get("topography") in v else 0.0)
land = per_loc(lambda l, t: 1.0 if l["kind"] not in ("sea", "lake") else 0.0)
waste = per_loc(lambda l, t: 1.0 if l["kind"] in ("wasteland", "impassable ridge", "edge wall") else 0.0)
great = per_loc(lambda l, t: 1.0 if l["kind"] == "impassable forest" else 0.0)
volc = per_loc(lambda l, t: 1.0 if l["kind"] == "volcanic" else 0.0)
cold = clim("subpolar")
warm = clim("continental", "oceanic", "mediterranean", "subtropical")
arct = clim("arctic")
mount, hills, wet = topo("mountains", "mountain_wasteland"), topo("hills"), topo("wetlands")
# exclusions: shores and towns
shore = ndimage.distance_transform_edt(land > 0) < 2.5
city = np.zeros((H, W), bool)
for m in re.finditer(r"position=\{ ([\d.]+) [\d.]+ ([\d.]+) \}", open(os.path.join(OUT, "generated_locators_city.txt")).read()):
    px, py = int(float(m.group(1))) - BX, int(8192 - float(m.group(2))) - BY
    if 0 <= px < W and 0 <= py < H:
        city[py, px] = True
near_city = ndimage.distance_transform_edt(~city) < 4
ok = (land > 0) & ~shore & ~near_city


def _hash(i, j, seed):
    v = np.sin(i * 127.1 + j * 311.7 + seed * 74.7) * 43758.5453
    return v - np.floor(v)


def fbm(lam, seed, octaves=4):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    s, amp, tot = 0.0, 1.0, 0.0
    for o in range(octaves):
        f = 2 ** o / lam
        X, Y = xx * f, yy * f
        i, j = np.floor(X), np.floor(Y)
        fx, fy = X - i, Y - j
        ux, uy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
        a = _hash(i, j, seed + 17 * o); b = _hash(i + 1, j, seed + 17 * o)
        c = _hash(i, j + 1, seed + 17 * o); d = _hash(i + 1, j + 1, seed + 17 * o)
        s = s + amp * ((a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uy)
        tot += amp; amp *= 0.5
    return (s / tot).astype(np.float32)


clump = np.clip(0.85 + 1.2 * (fbm(5, 901) - 0.5), 0.5, 1.2)       # closed canopy, thinned here and there
glade = np.clip(0.80 + 1.6 * (fbm(2.5, 902) - 0.5), 0.25, 1.3)


def smooth(a, s=3.0):
    return ndimage.gaussian_filter(a.astype(np.float32), s)


alt = np.clip(1.15 - 0.85 * mount - 0.25 * hills, 0.15, 1.2)
gboost = 1 + 0.35 * smooth(great, 3.0)
GF = great * 1.3 * 1.35                                              # the great forest: forest density x the old-forest boost
D = {
    "pine": smooth((veg("forest") * 1.3 + GF) * (0.10 * cold + 0.05 * warm + 0.035 * arct)
                   + veg("woods") * 1.6 * (0.045 * cold + 0.012 * warm + 0.012 * arct)
                   + veg("sparse") * (0.012 * cold + 0.003 * arct + 0.004 * warm)) * alt * clump * gboost,
    "forest": smooth((veg("forest") * 1.3 + GF) * 0.05 * warm + veg("woods") * 1.6 * 0.006 * warm) * alt * clump * gboost,
    "woods": smooth(veg("woods") * 1.6 * (0.014 * warm + 0.004 * cold) + veg("grasslands") * 0.0025 * warm
                    + veg("farmland") * 0.002) * alt * glade,
    "grass": smooth(veg("grasslands") * 0.05 + veg("farmland") * 0.02 + veg("sparse") * 0.03 * (1 - arct)
                    + veg("woods") * 0.01, 7) * glade * 0.5,
    "farmlands_vegetation": smooth(veg("farmland") * 0.03, 7) * glade * 0.5,
    "reeds": smooth(wet * 0.006, 7),
    "decal": smooth(mount * 0.006 + hills * 0.0015 + waste * 0.01 + volc * 0.006 + veg("sparse", "desert") * 0.001, 7),
    "generic_rock": smooth(mount * 0.0015 + waste * 0.003 + volc * 0.002, 7),
}
for k in D:
    D[k] = np.where(ok, D[k], 0)
SCALE = {"pine": (0.68, 0.82), "forest": (0.76, 0.82), "woods": (0.76, 0.82), "grass": (0.48, 1.26),
         "farmlands_vegetation": (0.39, 1.06), "reeds": (1.03, 1.22), "decal": (0.45, 0.65), "generic_rock": (0.43, 1.33)}
NBINS = {"pine": 4, "forest": 4, "woods": 4, "grass": 3, "farmlands_vegetation": 3, "reeds": 2, "decal": 5, "generic_rock": 1}
ACCENT = {"grass": [1.0, 0.01, 0.01], "farmlands_vegetation": [1.0, 0.012, 0.012], "reeds": [1.0, 0.5]}
LOD = {"high": 1.0, "medium": 0.5, "low": 0.5}
FAR = np.array([[2.0, 0, 8190.0, 0, 0, 0, 1, 0.01, 0.01, 0.01]], "<f4")


def sample(dens, smin, smax):
    n = rng.poisson(dens)
    ys, xs = np.nonzero(n)
    c = n[ys, xs]
    ys = np.repeat(ys, c); xs = np.repeat(xs, c)
    x = BX + xs + rng.random(len(xs)); z = 8192 - (BY + ys + rng.random(len(ys)))
    th = rng.random(len(xs)) * 2 * np.pi
    s = rng.uniform(smin, smax, len(xs))
    a = np.zeros((len(xs), 10), "<f4")
    a[:, 0], a[:, 2], a[:, 4], a[:, 6] = x, z, np.sin(th / 2), np.cos(th / 2)
    a[:, 7] = a[:, 8] = a[:, 9] = s
    return a


names = {"pine": "pine_generator_%s_%d", "forest": "forest_generator_%s_%d", "woods": "woods_generator_%s_%d",
         "grass": "grass_generator_%s_%d", "farmlands_vegetation": "farmlands_vegetation_generator_%s_%d",
         "reeds": "reeds_generator_%s_%d", "decal": "decal_generator_%s_%d", "generic_rock": "generic_rock_generator_%s_%d"}
total = {}
for fam, pat in names.items():
    for lod, f in LOD.items():
        for b in range(NBINS[fam]):
            a = sample(D[fam] * f * ACCENT.get(fam, [1.0] * NBINS[fam])[b], *SCALE[fam])
            if len(a) == 0:
                a = FAR
            a.tofile(os.path.join(OUT, (pat % (lod, b)) + ".bin"))
            if lod == "high":
                total[fam] = total.get(fam, 0) + len(a)
print("instances (high detail):", total)
