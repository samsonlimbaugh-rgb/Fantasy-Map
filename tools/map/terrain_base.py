"""Kingdom of the Dawn: the base relief of the whole world, made once and saved like the locations (2026-12-08).

Usage: python terrain_base.py [--preview DIR]     (refuses to overwrite base/terrain.npz; delete it to remake)

Writes base/terrain.npz: `h`, the ground height at 1 px = 1 mile over the map box, in the game's height units
(sea level 5,466; vanilla's lowlands ~5,600-6,500, hills ~8,000-12,000, high mountains 15,000-38,000), and
base/terrain_topo.json: each ownable location's topography as the relief shows it (build_game.py uses it, so the
game's terrain rules and the ground agree).

Heights come from the coast and the ridges, never from location shapes: re-cutting locations changes nothing here.
- sea and lakes: a shelf that deepens away from the land
- lowland rising gently inland, broad uplands, rolling ground, hill country, foothills round the ranges
- passable mountains (kind 2) as high flanks; the impassable ridges and the edge walls as tall crests; the passes are
  the flank ground cut through the crest, so they stay low saddles
- the volcanic land as a raised, broken ash plateau round the volcano's cone
Region passes edit `h` in their own region (hills, valleys, river beds) and leave the rest as it is.
"""
import json, os, sys
import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(HERE, "base")
OUT = os.path.join(B, "terrain.npz")
if os.path.exists(OUT) and "--force" not in sys.argv:
    sys.exit("base/terrain.npz exists: the base relief is saved. Edit it with region passes (or pass --force to remake).")
J = json.load(open(os.path.join(B, "locations.json"), encoding="utf-8"))
L = J["locations"]
MI = J["mi_per_picture_px"]
lab = np.load(os.path.join(B, "labels.npz"))["lab"]
H, W = lab.shape
KINDS = ["land", "volcanic", "mountains", "wasteland", "impassable forest", "impassable ridge", "edge wall", "lake", "sea"]
kid = np.array([0] + [KINDS.index(l["kind"]) for l in L], np.int8)
K = kid[lab]
SEA = 5466.0
M = 160                                   # box margin beyond the picture (miles)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)


# ------------------------------------------------------------------ noise (value noise, seeded: same result every run)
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


def fbm(lam, seed, octaves=4, warp=False):
    x, y = (WX, WY) if warp else (xx, yy)
    s, amp, tot = 0.0, 1.0, 0.0
    for o in range(octaves):
        s = s + amp * vnoise(x, y, 2 ** o / lam, seed + 17 * o)
        tot += amp; amp *= 0.5
    return (s / tot).astype(np.float32)


def ridged(lam, seed, octaves=4, warp=False):
    """sharp crests: 1 at the crest lines, 0 in the troughs"""
    return (1 - np.abs(2 * fbm(lam, seed, octaves, warp) - 1)) ** 2


# domain warp: bends the noise so hills and uplands come out as long, irregular country, not round patches
WX = xx + 90 * (2 * fbm(220, 901, 3) - 1) + 25 * (2 * fbm(45, 903, 3) - 1)
WY = yy + 90 * (2 * fbm(220, 902, 3) - 1) + 25 * (2 * fbm(45, 904, 3) - 1)


def smoothstep(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ distances (smooth coast from the water mask)
water = (K == 7) | (K == 8)
sdf = ndimage.distance_transform_edt(~water) - ndimage.distance_transform_edt(water)
sdf = ndimage.gaussian_filter(sdf.astype(np.float32), 1.5)
dw = np.maximum(sdf, 0)                   # miles to the water, on land
dl = np.maximum(-sdf, 0)                  # miles to the land, in the water
crest = (K == 5) | (K == 6)               # impassable ridges and edge walls
flank = K == 2                            # passable mountains (and the passes)
mtn = crest | flank
d_mtn = ndimage.distance_transform_edt(~mtn).astype(np.float32)
d_in_crest = ndimage.distance_transform_edt(crest).astype(np.float32)
inland = smoothstep(0, 25, dw)

# ------------------------------------------------------------------ land
h = 5560 + 650 * (1 - np.exp(-dw / 45))                                        # lowland rising inland
up = smoothstep(0.42, 0.80, fbm(300, 11, 3, warp=True))                        # broad uplands, fading in over ~100 mi
h += 2000 * up ** 1.6 * inland
h += (380 * (2 * fbm(40, 12, warp=True) - 1) + 140 * (2 * fbm(10, 13, 3) - 1)) * inland   # rolling ground
hillf = fbm(170, 14, 3, warp=True)
hilly = smoothstep(np.quantile(hillf, 0.62), np.quantile(hillf, 0.95), hillf) ** 1.5    # hill country, grading in
texture = 0.30 + 0.70 * ridged(18, 15, warp=True) * (0.6 + 0.4 * fbm(60, 25))
h += 3800 * hilly * texture * inland
foot = np.exp(-d_mtn / 45) * (0.40 + 0.60 * ridged(22, 16, warp=True))         # foothills round the ranges
h += 2800 * foot * smoothstep(0, 12, dw)

# volcanic land: a raised, broken ash plateau and the volcano's cone (the drawing's volcano at picture 100, 890)
volc = K == 1
vx, vy = M + 100 * MI, M + 890 * MI
dv = np.hypot(xx - vx, yy - vy)
volc_w = ndimage.gaussian_filter(volc.astype(np.float32), 4)
h += volc_w * (1500 + 1400 * ridged(7, 17) + 600 * fbm(30, 18))
cone = 22000 * np.exp(-(dv / 26) ** 1.3) - 4000 * np.exp(-(dv / 4.0) ** 2)   # the cone with its crater
h += cone * smoothstep(0, 6, dw)

# wasteland: dry broken upland for now (the user will decide what it is)
h += ndimage.gaussian_filter((K == 3).astype(np.float32), 5) * (700 + 900 * ridged(12, 19))

# mountains. The crest rises to a spine along the middle of each ridge (peaks and cols along it); the flanks climb
# towards the crest, so the passes (flank ground cut through the crest) are saddles well below the peaks.
d_crest = ndimage.distance_transform_edt(~crest).astype(np.float32)
clab, nc = ndimage.label(crest)
cmax = np.concatenate([[1.0], np.atleast_1d(ndimage.maximum(d_in_crest, clab, np.arange(1, nc + 1)))])
spine = np.clip(d_in_crest / np.maximum(cmax[clab], 1.0), 0, 1) ** 0.85       # 0 at the foot, 1 on the spine of each ridge
spine = np.where(K == 6, smoothstep(0, 45, d_in_crest) ** 0.8, spine)       # the edge walls rise over ~45 miles
peaks = (0.45 + 0.55 * fbm(16, 24, 3)) * (0.75 + 0.25 * ridged(5, 23, 3))      # summits and cols along it, rough faces
foot_h = np.where(K == 6, 7000.0, 12500.0)                                    # walls start from the land, ridges from their flanks
h_crest = foot_h + (33500 - foot_h) * spine * peaks + 1200 * (2 * fbm(20, 26) - 1)
h_flank = 7800 + 5200 * np.exp(-d_crest / 9) + 2600 * ridged(10, 21) * (0.5 + 0.5 * fbm(25, 22))
w_mtn = np.clip(ndimage.gaussian_filter(mtn.astype(np.float32), 2.5) * 1.5, 0, 1)
w_crest = np.clip(ndimage.gaussian_filter(crest.astype(np.float32), 1.5) * 1.3, 0, 1)
h = h * (1 - w_mtn) + np.maximum(h, h_flank) * w_mtn
h = h * (1 - w_crest) + np.maximum(h, h_crest) * w_crest
h = np.where(h > 33000, 33000 + (h - 33000) * 0.5, h)                          # ease the very tops

# ------------------------------------------------------------------ water
sea_d = SEA - 300 - np.minimum(dl * 28 * (0.7 + 0.6 * fbm(90, 31, 3)), 3600)   # shelf width varies along the coast
lake_d = SEA - 250 - np.minimum(dl * 40, 900)
h = np.where(K == 8, sea_d, h)
h = np.where(K == 7, lake_d, h)
land = ~water
h = np.where(land, np.maximum(h, SEA + 90), h)                                 # land stays above the water line
h = np.clip(h, 0, 65535).astype(np.uint16)
np.savez_compressed(OUT, h=h)
print("saved base/terrain.npz", h.shape, "land", int(h[land].min()), "-", int(h[land].max()),
      "median", int(np.median(h[land])), "| sea floor to", int(h[K == 8].min()))

# ------------------------------------------------------------------ topography per ownable location, from the relief
hf = h.astype(np.float32)
gy, gx = np.gradient(ndimage.gaussian_filter(hf, 1.0))
slope = np.hypot(gx, gy)
n = len(L) + 1
idx = np.arange(1, n)
mean_h = ndimage.mean(hf, lab, idx)
mean_s = ndimage.mean(slope, lab, idx)
own = [i for i in range(1, n) if L[i - 1]["kind"] in ("land", "volcanic")]
s_hi = np.quantile([mean_s[i - 1] for i in own], 0.86)
TOPO = {}
for i in range(1, n):
    k = L[i - 1]["kind"]
    if k == "mountains":
        TOPO[L[i - 1]["key"]] = "mountains"
    elif k in ("land", "volcanic"):
        s, m = mean_s[i - 1], mean_h[i - 1]
        TOPO[L[i - 1]["key"]] = ("mountains" if m > 13000 else "hills" if (s > s_hi or m > 9000) else
                                 "plateau" if m > 7600 else "flatland")
json.dump(TOPO, open(os.path.join(B, "terrain_topo.json"), "w", encoding="utf-8"), indent=0)
c = {}
for v in TOPO.values():
    c[v] = c.get(v, 0) + 1
print("topography from the relief:", c)

# ------------------------------------------------------------------ preview (colour-blind safe: blues for water; beige, tan, brown, grey, white)
if "--preview" in sys.argv:
    from PIL import Image
    P = sys.argv[sys.argv.index("--preview") + 1]
    os.makedirs(P, exist_ok=True)
    stops = [(5466, (226, 214, 172)), (6400, (214, 192, 140)), (8000, (190, 160, 110)), (11000, (150, 118, 82)),
             (16000, (128, 112, 100)), (24000, (175, 170, 165)), (32000, (245, 245, 245))]
    rgb = np.zeros((H, W, 3), np.float32)
    for c_ in range(3):
        rgb[..., c_] = np.interp(hf, [s for s, _ in stops], [col[c_] for _, col in stops])
    wd = np.clip((SEA - hf) / 3900, 0, 1)
    for c_, (a, b) in enumerate(((120, 30), (165, 60), (205, 110))):
        rgb[..., c_] = np.where(water, a + (b - a) * wd, rgb[..., c_])
    shade = np.clip(1 + (gx - gy) / 900.0, 0.55, 1.35)                         # light from the north-west
    rgb[land] *= shade[land, None]
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    img.resize((W // 4, H // 4), Image.LANCZOS).save(os.path.join(P, "20_relief_overview.png"))
    for fn, (x0, y0, x1, y1) in {"21_relief_central_ranges": (500, 170, 1000, 560),
                                 "22_relief_volcano_and_forest": (0, 560, 380, 992),
                                 "23_relief_south_east_ridge": (850, 520, 1150, 760),
                                 "24_relief_germanic_north": (640, 0, 1210, 330)}.items():
        X0, Y0 = int(M + x0 * MI) if x0 else 0, int(M + y0 * MI) if y0 else 0
        X1, Y1 = int(M + x1 * MI), min(H, int(M + y1 * MI)) if y1 < 992 else H
        img.crop((X0, Y0, X1, Y1)).save(os.path.join(P, fn + ".png"))
    print("previews ->", P)
