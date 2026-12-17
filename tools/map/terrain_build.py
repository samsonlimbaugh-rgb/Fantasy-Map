"""Kingdom of the Dawn: the saved relief (base/terrain.npz) -> the game's 16 terrain tiles, the mountain stamps and the
legacy heightmap. Run from anywhere after build_game.py (it reads the mod's locations.png, templates and rivers.png).

Usage: python terrain_build.py [MOD_ROOT] [--workers N] [--tiles 3,7]

EU5 covers the 16,384 x 8,192 map with 16 tiles of 8,192 x 4,096 decal px (2 per map px); tile N = col*4 + row + 1.
Each tile gets a height PNG and 17 masks (as vanilla and Ages of Middle Earth):
  0-4  coast band by topography (flatland, hills, plateau, mountains, wetlands)   5  behind the beach
  6    river banks and lake shores        7-9  rock patches by steepness and height    10-15  variation    16  rare
The ground texture itself (the biome) comes from each location's template through materials.txt, so it always matches
the game's terrain rules. Heights and masks reach the game only through the editor bake ("Reprocess decals to USER
dir"): this script keeps a manifest of what each tile held, and lists only the tiles that changed as "needs bake".

Differences from Ages of Middle Earth's terrain.py (agreed with the user, 2026-12-08): heights are read from the saved
relief, not recomputed (fast, identical every run); the shore is smoothed from the water at decal resolution, not
taken from the location pixels; untouched tiles keep their files, so a region pass needs only its own tiles baked.
"""
import hashlib, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import ndimage
from scipy.special import ndtri, ndtr
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__))
args = [a for a in sys.argv[1:]]
MOD = os.path.abspath(args[0]) if args and not args[0].startswith("--") else os.path.abspath(os.path.join(HERE, "..", ".."))
CW, CH = 16384, 8192
TW, TH = 8192, 4096                      # tile size, decal px
SEA = 5466.0
NMASK = 17
COAST_PX = 4
MARGIN = 48                              # map px of context round each tile (> every reach used below / 2)
DEC = os.path.join(MOD, "in_game", "gfx", "terrain2", "decals")
MANIFEST = os.path.join(HERE, "base", "terrain_manifest.json")
G = None
TILE_VERSION = "2"        # raise when tile() or the masks change, so every tile is rebuilt
# (2026-12-09, version kept: these changes act only where a region pass has eroded the relief, so other tiles stay
#   byte-identical and need no new bake: "water entrances to the bays are too shallow", "the noise on the mountains is still bad"): the sea
#   drops faster in its first miles (narrow bay mouths and sounds are a mile or two from land on both sides, so they
#   stayed shallow); where a region pass has eroded the relief (base/terrain.npz "eroded", "flow", "dep") the ground is
#   painted from it - sediment fans, gully floors, rock on steep faces and crests, snow by height - instead of
#   noise speckles, and the fine height noise is mostly left off (the erosion made the detail).
# 2 (2026-12-08, the user's screenshots: "water too shallow at every coast", "lakes blocky, towns in them", "sand lines
#   too thick and blocky", "noise texturing bad on the mountains"): the sea deepens as vanilla's does (measured on its
#   heightmap: ~1,350 down 5 mi out, the floor by ~40 mi), lakes deeper; the shore is smoothed both ways (lakes more)
#   with a wobble, so the location pixels' steps and corners don't show; the land rises faster from the water; the
#   coast masks follow that smoothed shore and are narrower; rock lies on steep faces and ridges, soft-edged; the
#   noise is rotated per octave (the value-noise grid made square blotches).


# ------------------------------------------------------------------ shared data (loaded once per process)
def load():
    global G
    if G is not None:
        return G
    J = json.load(open(os.path.join(HERE, "base", "locations.json"), encoding="utf-8"))
    BX, BY, BW, BH = J["box"]
    T = np.load(os.path.join(HERE, "base", "terrain.npz"))
    hb = T["h"].astype(np.float32)
    keep = np.zeros((CH, CW), np.uint8)               # seas whose saved heights stay (a region pass's shoals)
    if "keep" in T:
        keep[BY:BY + BH, BX:BX + BW] = T["keep"]
    ero = {}                                          # a region pass's erosion: where, water flow, deposit (0-255)
    for k in ("eroded", "flow", "dep"):
        if k in T:
            a = np.zeros((CH, CW), np.uint8); a[BY:BY + BH, BX:BX + BW] = T[k]; ero[k] = a
    # canvas heights at 1 px/mi: the box from the saved relief; outside it, each edge carries on and sinks into the
    # ocean over ~90 miles (the void is impassable, so this is only scenery: sea beyond sea edges, mountains sinking
    # into the sea beyond the walls)
    yy = np.clip(np.arange(CH) - BY, 0, BH - 1)
    xx = np.clip(np.arange(CW) - BX, 0, BW - 1)
    edge = ndimage.gaussian_filter(hb, 12)[yy][:, xx]           # smoothed, so the edge does not stretch into streaks
    edge[BY:BY + BH, BX:BX + BW] = hb
    dy = np.maximum(np.maximum(BY - np.arange(CH), np.arange(CH) - (BY + BH - 1)), 0)[:, None]
    dx = np.maximum(np.maximum(BX - np.arange(CW), np.arange(CW) - (BX + BW - 1)), 0)[None, :]
    d = np.hypot(dx, dy).astype(np.float32)
    t = np.clip(d / 90.0, 0, 1)
    t = t * t * (3 - 2 * t)
    hc = edge * (1 - t) + (SEA - 3600) * t
    del edge, d
    # location index map and per-location attributes from the built mod (so the masks follow the game's own data)
    md = os.path.join(MOD, "in_game", "map_data")
    import re
    keys, cols = [], []
    for line in open(os.path.join(md, "named_locations", "00_default.txt"), encoding="utf-8-sig"):
        m = re.match(r"\s*([a-z0-9_]+)\s*=\s*([0-9a-fA-F]{6})", line)
        if m:
            keys.append(m.group(1)); cols.append(int(m.group(2), 16))
    a = np.asarray(Image.open(os.path.join(md, "locations.png")).convert("RGB"))
    packed = (a[..., 0].astype(np.uint32) << 16) | (a[..., 1].astype(np.uint32) << 8) | a[..., 2]
    del a
    cols = np.array(cols, np.uint32); order = np.argsort(cols); sc = cols[order]
    idx = np.searchsorted(sc, packed); idx[idx >= len(sc)] = 0
    assert (sc[idx] == packed).all(), "locations.png has colours not in named_locations"
    lab = order[idx].astype(np.int16)
    del packed, idx
    tpl = open(os.path.join(md, "location_templates.txt"), encoding="utf-8-sig").read()
    topo = dict(re.findall(r"^([a-z0-9_]+) = \{ topography = (\w+)", tpl, re.M))
    dm = open(os.path.join(md, "default.map"), encoding="utf-8-sig").read()

    def block(name):
        m = re.search(name + r"\s*=\s*\{(.*?)\n\}", dm, re.S)
        return set(re.findall(r"\b[a-z][a-z0-9_]*\b", re.sub(r"#[^\n]*", "", m.group(1)))) if m else set()
    seas, lakes = block("sea_zones"), block("lakes")
    TOPO_COAST = {"flatland": 0, "hills": 1, "plateau": 2, "mountains": 3, "mountain_wasteland": 3, "wetlands": 4}
    cls = np.array([2 if k in seas else 3 if k in lakes else 0 for k in keys], np.int8)
    tix = np.array([TOPO_COAST.get(topo.get(k, ""), 0) for k in keys], np.int8)
    void = np.array([k.startswith("kotd_void") for k in keys])
    riv = np.asarray(Image.open(os.path.join(md, "rivers.png"))) <= 16
    # miles from the nearest land, for every water pixel, at half resolution (the deep shelf reaches ~100 mi, more than
    # a tile's margin)
    wat = (cls[lab] >= 2) | (void[lab] & (hc < SEA))
    wd = ndimage.distance_transform_edt(wat[::2, ::2]) * 2.0
    wd = np.clip(wd, 0, 250).astype(np.uint8)
    del wat
    G = dict(hc=hc, lab=lab, cls=cls, tix=tix, void=void, riv=riv, col=cols, keep=keep, wd=wd, ero=ero)
    return G


# ------------------------------------------------------------------ noise in miles (decal px / 2), seeded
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


def fbm(mx, my, freq, seed, octaves=4):
    """value noise, each octave turned by its own angle so the lattice never lines up (axis-aligned octaves gave
    square blotches)"""
    s, amp, tot = 0.0, 1.0, 0.0
    for o in range(octaves):
        a = 0.61 + 1.37 * o + 0.29 * seed
        ca, sa = np.float32(np.cos(a)), np.float32(np.sin(a))
        s = s + amp * vnoise(mx * ca - my * sa, mx * sa + my * ca, freq * 2 ** o, seed + 17 * o)
        tot += amp; amp *= 0.5
    return (s / tot).astype(np.float32)


def edt(a):
    if a.all():
        return np.full(a.shape, np.inf, np.float32)
    return ndimage.distance_transform_edt(a).astype(np.float32)


# ------------------------------------------------------------------ one tile
def tile(n):
    col, row = (n - 1) // 4, (n - 1) % 4
    h, m = build(col * TW // 2, row * TH // 2, TW // 2, TH // 2)
    return n, h, m


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def build(cx0, cy0, cw, ch):
    """heights and masks for the map px window [cx0, cx0+cw) x [cy0, cy0+ch), at decal resolution (2 per map px)"""
    g = load()
    x0, y0 = max(cx0 - MARGIN, 0), max(cy0 - MARGIN, 0)
    x1, y1 = min(cx0 + cw + MARGIN, CW), min(cy0 + ch + MARGIN, CH)
    up = lambda a: np.repeat(np.repeat(a, 2, 0), 2, 1)
    lab2 = up(g["lab"][y0:y1, x0:x1])
    CL2 = g["cls"][lab2]
    sea2, lake2 = CL2 == 2, CL2 == 3
    water2 = sea2 | lake2
    void2 = g["void"][lab2]
    RH, RW = lab2.shape
    # heights: the saved relief upsampled smoothly, plus fine detail that grows with height and roughness
    h = ndimage.zoom(g["hc"][y0:y1, x0:x1], 2, order=3, mode="nearest").astype(np.float32)[:RH, :RW]
    ys, xs = np.mgrid[0:RH, 0:RW].astype(np.float32)
    mx, my = (2 * x0 + xs + 0.5) / 2.0, (2 * y0 + ys + 0.5) / 2.0    # miles on the canvas
    del xs, ys
    gy, gx = np.gradient(h)
    rough = np.clip(np.hypot(gx, gy) / 400.0, 0, 1)
    hi = np.clip((h - 7000) / 12000, 0, 1)
    det = 2 * fbm(mx, my, 1 / 1.6, 401, 3) - 1
    E = {k: ndimage.zoom(g["ero"][k][y0:y1, x0:x1].astype(np.float32) / 255.0, 2, order=1)[:RH, :RW]
         for k in g["ero"]} if g["ero"] else {}
    er_w = ndimage.gaussian_filter(E["eroded"], 3.0) if "eroded" in E else np.zeros((RH, RW), np.float32)
    h += det * (35 + 260 * hi + 380 * rough * hi) * (1 - 0.75 * er_w)
    del gy, gx, rough, hi, det
    # ---------------------------------------------------------------- the shore
    # A signed distance to the water (decal px, + on land), smoothed both ways - more round the lakes, whose outlines
    # are the location pixels' polygons - and wobbled, so neither the 1-mile pixel steps nor polygon corners show.
    # Water deeper than 5 px inside and land more than 5 px inside never flip, so straits and islets survive.
    # The void outside the map is scenery: it keeps its own heights, and counts as water below sea level.
    h_void = h.copy()
    wmask = water2 | (void2 & (h < SEA))
    out_d, in_d = edt(~wmask), edt(wmask)
    sdf = np.clip(out_d - in_d, -40, 40)
    dlake = edt(~lake2)
    wl = smoothstep(24, 8, dlake)                                       # 1 near lakes, 0 from 24 px away
    sdf = ndimage.gaussian_filter(sdf, 3.5) * (1 - wl) + ndimage.gaussian_filter(sdf, 6.0) * wl
    sdf += 2.4 * (2 * fbm(mx, my, 1 / 5.0, 431, 3) - 1) + 0.9 * (2 * fbm(mx, my, 1 / 1.4, 432, 2) - 1)
    wet = ((sdf <= 0) | (wmask & (in_d >= 5))) & ~(~wmask & (out_d >= 5))
    il, n_il = ndimage.label(~wmask)                                    # islets (< ~75 sq mi) stay whole
    if n_il:
        small = np.concatenate([[False], ndimage.sum(np.ones_like(il), il, np.arange(1, n_il + 1)) < 300])
        wet &= ~small[il]
    del il
    sdf = np.where(wet, np.minimum(sdf, -0.5), np.maximum(sdf, 0.5))   # the sign always agrees with wet
    del out_d, in_d
    # river mouths (2026-12-09, the user's screenshot: "the rivers don't reach the lakes"): the smoothed shore and its
    # shallows left 1-4 mi of rim and sand between each river's last pixel and open water. A channel ~1.5 mi wide now
    # runs from each mouth to the nearest water 1 mi from the shore, and the river's last miles are cut down to the water.
    rmap = g["riv"][y0:y1, x0:x1]
    d_mouth = None
    if rmap.any():
        wloc = g["cls"][g["lab"][y0:y1, x0:x1]] >= 2
        pad = np.pad(rmap, 1)
        nb = pad[:-2, 1:-1].astype(np.int8) + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:]
        mouths = rmap & (nb == 1) & ndimage.binary_dilation(wloc, structure=ndimage.generate_binary_structure(2, 1))
        if mouths.any():
            deep = wet & (sdf <= -2)
            _, (iy_, ix_) = ndimage.distance_transform_edt(~deep, return_indices=True)
            _, (jy_, jx_) = ndimage.distance_transform_edt(~wet, return_indices=True)     # small, shallow lakes
            chan = np.zeros((RH, RW), bool)
            mpts = np.zeros((RH, RW), bool)
            for py_, px_ in zip(*np.nonzero(mouths)):
                ay_, ax_ = 2 * py_ + 1, 2 * px_ + 1
                mpts[ay_, ax_] = True
                by_, bx_ = iy_[ay_, ax_], ix_[ay_, ax_]
                n_ = int(max(abs(by_ - ay_), abs(bx_ - ax_))) + 1
                if n_ > 20:
                    by_, bx_ = jy_[ay_, ax_], jx_[ay_, ax_]
                    n_ = int(max(abs(by_ - ay_), abs(bx_ - ax_))) + 3
                    by_, bx_ = by_ + np.sign(by_ - ay_) * 2, bx_ + np.sign(bx_ - ax_) * 2      # a mile into it
                if n_ > 20:                                             # no deep water within 10 mi: leave it
                    continue
                for t_ in np.linspace(0, 1, 2 * n_ + 1):
                    chan[int(round(ay_ + (by_ - ay_) * t_)), int(round(ax_ + (bx_ - ax_) * t_))] = True
            chan = ndimage.binary_dilation(chan, structure=np.hypot(*np.mgrid[-2:3, -2:3]) <= 1.6) & ~void2
            wet |= chan
            sdf = np.where(chan, np.minimum(sdf, -1.5), sdf)
            d_mouth = edt(~mpts)
            d_rv = edt(~up(rmap))
            del chan, mpts, deep, iy_, ix_, jy_, jx_
    dsea = edt(~sea2)
    lakeish = dlake < dsea                                              # the nearer water is a lake
    # water: vanilla's shelf. Its seas drop ~330 a mile out, ~1,350 at 5 mi, ~2,600 at 12 mi and reach the floor by
    # ~40 mi: 5,400 * (1 - exp(-d / 18)) fits it. The shelf's width wanders +-25%. Lakes: ~700 down a mile out, ~2,400
    # in the middle of the big ones. Seas a region pass keeps (the Drowned Lands' shoals) blend to their saved heights.
    d_near = np.maximum(-sdf, 0) / 2.0                                  # miles, good to ~18
    far = ndimage.zoom(g["wd"][y0 // 2:(y1 + 1) // 2, x0 // 2:(x1 + 1) // 2].astype(np.float32), 4, order=1)
    far = far[(y0 % 2) * 2:, (x0 % 2) * 2:][:RH, :RW]
    if far.shape != (RH, RW):
        far = np.pad(far, ((0, RH - far.shape[0]), (0, RW - far.shape[1])), mode="edge")
    wf = smoothstep(9, 17, d_near)
    d_mi = d_near * (1 - wf) + np.maximum(far, d_near) * wf
    del far, wf
    shelf = 0.75 + 0.5 * fbm(mx, my, 1 / 70.0, 441, 3)
    near_er = smoothstep(0.0, 0.05, ndimage.gaussian_filter(E["eroded"], 12.0)) if "eroded" in E else 0.0
    sea_h = SEA - 40 - 5400 * (1 - np.exp(-d_mi * shelf / 18.0)) - 650 * (1 - np.exp(-d_mi / 0.8)) * near_er
    lake_h = SEA - 40 - 2500 * (1 - np.exp(-d_mi / 4.0))
    keep = up(g["keep"][y0:y1, x0:x1]).astype(np.float32) / 255.0
    keep = ndimage.gaussian_filter(keep, 2.0)
    sea_h = sea_h * (1 - keep) + np.maximum(sea_h, np.minimum(h, SEA - 60)) * keep
    water_h = np.where(lakeish, lake_h, sea_h)
    del sea_h, lake_h, keep, shelf, d_mi
    # land: rises from just above the water over ~3 mi (it used to ease over ~6 mi, a broad flat rim that the water's
    # soft edge spread over: "towns in the lakes")
    ramp = smoothstep(0, 6.0, sdf) ** 0.75
    land_h = SEA + 70 + (np.maximum(h, SEA + 70) - SEA - 70) * ramp
    if d_mouth is not None:                                             # the river's last ~6 mi cut down to the water
        w_ = smoothstep(4.0, 1.0, d_rv) * smoothstep(14.0, 9.0, d_mouth)
        land_h = land_h * (1 - w_) + np.minimum(land_h, SEA + 30 + 110 * d_mouth) * w_
        del w_, d_rv, d_mouth
    h = np.where(wet, water_h, land_h)
    h = np.where(void2, h_void, h)
    h = np.clip(h, 0, 65535)
    del h_void, water_h, land_h, ramp
    # ---------------------------------------------------------------- masks
    masks = np.zeros((NMASK, RH, RW), np.uint8)
    land = ~wet & ~void2
    ground = land
    # coast band by topography: ~1.3 mi (wandering 0.7-2) of beach on the land side of the smoothed shore, and the
    # same material under the shallow water (vanilla puts half its band over the water); then "behind the beach"
    _, (iy, ix) = ndimage.distance_transform_edt(water2, return_indices=True)
    TI = g["tix"][lab2]
    TIc = np.where(water2, TI[iy, ix], TI)
    del iy, ix
    bw = 2.6 + 1.3 * (2 * fbm(mx, my, 1 / 3.0, 451, 3) - 1)
    seaside = ~lakeish & ~void2
    band = seaside & (sdf <= bw) & (sdf > -5)
    for k in range(5):
        masks[k][band & (TIc == k)] = 255
    masks[5][land & ~lakeish & (sdf > bw) & (sdf <= bw + 5)] = 255
    rv = ndimage.binary_dilation(up(g["riv"][y0:y1, x0:x1]), iterations=2)
    masks[6][rv | (land & lakeish & (sdf <= bw + 1))] = 255
    del band, rv, TIc
    for j, (freq, seed, thr) in enumerate([(1 / 6, 201, .60), (1 / 11, 202, .58), (1 / 3, 203, .62),
                                           (1 / 8, 204, .58), (1 / 15, 205, .60), (1 / 4, 206, .61)]):
        nz = fbm(mx, my, freq, seed, 5) + 0.08 * fbm(mx, my, freq * 6, seed + 50, 2)
        out = (np.clip((nz - thr) / 0.14, 0, 1) ** 1.5 * 255).astype(np.uint8)
        masks[10 + j] = np.where(ground, ndimage.gaussian_filter(out, 1.5), 0)
    # rock (7-9): on steep faces and ridge crests, not scattered by noise alone. "Rockiness" = steepness + convexity
    # (+ height for 8 and 9); noise only breaks its edges, which are soft. Cover on level ground stays ~1-2% as
    # vanilla's; the island hills, far steeper than vanilla's, no longer turn into grey blotches.
    hs = ndimage.gaussian_filter(h.astype(np.float32), 1.5)
    gy, gx = np.gradient(hs)
    slope = np.hypot(gx, gy) * 2.0
    del gy, gx
    lap = ndimage.gaussian_laplace(hs, 4.0)                            # < 0 on crests
    del hs
    crest = np.clip(-lap / 60.0, 0, 1)
    crest_keep = crest.copy() if er_w.any() else None
    del lap
    s_ = smoothstep(300, 1500, slope)
    hi_ = np.clip((h - 13000.0) / 15000.0, 0, 1)
    rocky = {7: 0.28 + 0.6 * s_ + 0.4 * crest * smoothstep(200, 900, slope),
             8: (0.55 * s_ + 0.55 * crest) * (0.3 + 0.7 * hi_) * smoothstep(0.05, 0.3, hi_),
             9: (0.7 * s_ + 0.4 * crest) * hi_}
    for k, (freq, seed, thr) in {7: (1 / 2.2, 211, 0.52), 8: (1 / 3.0, 212, 0.5), 9: (1 / 1.8, 213, 0.5)}.items():
        nz = fbm(mx, my, freq, seed, 4) + 0.35 * fbm(mx, my, freq * 4, seed + 60, 2)
        v = rocky[k] + 1.0 * (nz / 1.35 - 0.5)
        out = (smoothstep(thr - 0.08, thr + 0.08, v) * 255).astype(np.uint8)
        masks[k] = np.where(ground, ndimage.gaussian_filter(out, 0.8), 0)
    del rocky, crest, s_
    nz = fbm(mx, my, 1 / 5.0, 214, 4)
    thr16 = 0.5 + 0.132 * ndtri(1 - 0.007)
    masks[16] = np.where(ground, ndimage.gaussian_filter((np.clip((nz - thr16) / 0.03 + 0.5, 0, 1) * 255).astype(np.uint8), 1.0), 0)
    del nz
    masks = mountain_variation(masks, h, slope, (TI == 3) & ground, mx, my)
    if er_w.any():
        masks = eroded_paint(masks, h, slope, crest_keep, E, er_w, ground, TI, mx, my)
    for k in range(7):
        masks[k] = ndimage.gaussian_filter(masks[k], 1.2)
    # crop the margin away
    ox, oy = 2 * (cx0 - x0), 2 * (cy0 - y0)
    return h[oy:oy + 2 * ch, ox:ox + 2 * cw], masks[:, oy:oy + 2 * ch, ox:ox + 2 * cw]


SNOWLINE, SNOW_BAND = 24000, 3000
VAR_SLOTS = (7, 8, 9, 10, 11, 12, 13, 14, 15)


def mountain_variation(masks, h, slope, mtn, mx, my):
    """Ages of Middle Earth's mountain ground (terrain.py, 2026-12-01): snow by height with a wandering, north-lowered
    snowline; ice/rock flecks inside the snow; small exclusive rock speckles below it."""
    if not mtn.any():
        return masks
    nf1, nf2, nsl = fbm(mx, my, 1 / 0.9, 221, 3), fbm(mx, my, 1 / 1.1, 222, 3), fbm(mx, my, 1 / 12.0, 223, 3)
    north = np.clip(-np.gradient(h, axis=0) * 2.0 / 900.0, -1, 1)
    line = SNOWLINE + 8000 * (nsl - 0.5) - 1500 * np.maximum(north, 0)
    cov = np.clip((h - line) / SNOW_BAND + 0.5, 0, 1) * (1 - 0.6 * np.clip((slope - 1100.0) / 1500.0, 0, 1))
    sd = 0.12
    thr = 0.5 + sd * ndtri(1 - np.clip(cov, 1e-4, 1 - 1e-4))
    snow = nf1 > thr
    fleck = snow & (nf2 > 0.5 + sd * ndtri(1 - 0.10))
    bare = ~snow
    u = ndtr((nf2 - 0.5) / sd)
    hi = np.clip((h - 13000.0) / 15000.0, 0, 1)
    new = {k: np.zeros(h.shape, bool) for k in VAR_SLOTS}
    new[10] = snow & ~fleck
    new[11] = fleck & (nf1 > thr + 0.04)
    new[13] = fleck & ~new[11]
    for k, (a, b) in {7: (0.00, 0.05), 12: (0.05, 0.09), 14: (0.09, 0.13), 15: (0.13, 0.17), 8: (0.17, 0.21), 9: (0.21, 0.25)}.items():
        sel = bare & (u >= a) & (u < b)
        if k in (8, 9):
            sel &= nf1 < 0.5 + sd * ndtri(1 - 0.02 - 0.9 * hi)
        new[k] = sel
    wm = np.clip(ndimage.gaussian_filter(mtn.astype(np.float32), 3.0) * 2.0 - 0.5, 0, 1) * mtn
    for k in VAR_SLOTS:
        nk = ndimage.gaussian_filter(new[k].astype(np.float32) * 255, 0.6)
        masks[k] = np.round(wm * nk + (1 - wm) * masks[k]).astype(np.uint8)
    return masks


def eroded_paint(masks, h, slope, crest, E, er_w, ground, TI, mx, my):
    """(2026-12-09) the ground where the relief was eroded, from the erosion itself: what each slot paints comes from
    the biome (materials.txt): on mountains 7/13 dark dirt, 8/9/11/12 rock, 10 snow; on hills 7-10 dirt, 11 sediment.
      7   deposit: fans and flats at the feet of slopes and on valley floors
      11  gully floors (strong flow on a slope)
      8/9 rock on steep faces and crests (9 only high up)
      12  a second rock on the steepest faces of the mountains
      10  snow by height on mountains, lower on north faces, none in steep faces; 13 rock flecks in the snow
      14/15 left empty there (they were noise speckles)
    Noise only frays the edges. The old masks blend in over ~3 px at the edge of the eroded region."""
    flow, dep = E.get("flow", 0 * h), E.get("dep", 0 * h)
    fr = 2 * fbm(mx, my, 1 / 1.2, 461, 3) - 1                       # edge fraying, +-1
    st = smoothstep(500, 1700, slope)
    hi = np.clip((h - 13000.0) / 15000.0, 0, 1)
    mtn = (TI == 3) & ground
    new = {}
    new[7] = smoothstep(0.4, 0.8, dep + 0.08 * fr) * (1 - st)
    new[11] = smoothstep(0.55, 0.85, flow + 0.06 * fr) * smoothstep(250, 800, slope)
    new[8] = smoothstep(0.5, 0.8, 0.8 * st + 0.5 * crest + 0.1 * fr)
    new[9] = smoothstep(0.5, 0.8, (0.7 * st + 0.5 * crest + 0.1 * fr) * (0.4 + 0.6 * hi)) * (hi > 0.05)
    new[12] = smoothstep(0.75, 0.95, st + 0.08 * fr) * mtn
    north = np.clip(-np.gradient(h, axis=0) * 2.0 / 900.0, -1, 1)
    line = SNOWLINE - 1500 * np.maximum(north, 0) + 1200 * fr
    snow = smoothstep(-SNOW_BAND / 2, SNOW_BAND / 2, h - line) * (1 - smoothstep(1300, 2600, slope)) * mtn
    new[10] = snow
    new[13] = snow * smoothstep(0.6, 0.9, crest + 0.15 * fr)
    new[14] = 0 * h; new[15] = 0 * h
    for k, v in new.items():
        nv = np.where(ground, v, 0) * 255
        masks[k] = np.round(er_w * nv + (1 - er_w) * masks[k]).astype(np.uint8)
    return masks


def digest(h, m):
    return hashlib.md5(np.round(h).astype(np.uint16).tobytes() + m.tobytes()).hexdigest()


def tile_input(n):
    """digest of everything a tile is made from (relief, locations, their topography and water, rivers, this script)"""
    g = load()
    col, row = (n - 1) // 4, (n - 1) % 4
    cx0, cy0 = col * TW // 2, row * TH // 2
    x0, y0 = max(cx0 - MARGIN, 0), max(cy0 - MARGIN, 0)
    x1, y1 = min(cx0 + TW // 2 + MARGIN, CW), min(cy0 + TH // 2 + MARGIN, CH)
    lab = g["lab"][y0:y1, x0:x1]
    m = hashlib.md5(TILE_VERSION.encode())
    # locations by their colour (fixed by the key), not by their index, which shifts when locations are added or merged
    extra = [a for a in [g["ero"][k][y0:y1, x0:x1] for k in sorted(g["ero"])] + [g["keep"][y0:y1, x0:x1]] if a.any()]
    for a in [g["hc"][y0:y1, x0:x1], g["col"][lab], g["cls"][lab], g["tix"][lab], g["void"][lab], g["riv"][y0:y1, x0:x1]] + extra:
        m.update(np.ascontiguousarray(a).tobytes())
    return m.hexdigest()


def run(n):
    n, h, m = tile(n)
    dg = digest(h, m)
    d = os.path.join(DEC, f"heightmap_{n}_16")
    os.makedirs(d, exist_ok=True)
    Image.fromarray(np.round(h).astype(np.uint16)).save(os.path.join(d, f"heightmap_{n}_16_height.png"))
    for k in range(NMASK):
        Image.fromarray(m[k]).save(os.path.join(d, f"heightmap_{n}_16_mask_{k:02d}.png"), optimize=True)
    return n, dg


# ------------------------------------------------------------------ mountain stamps (vanilla's craggy relief decals)
def stamps():
    g = load()
    J = json.load(open(os.path.join(HERE, "base", "locations.json"), encoding="utf-8"))
    BX, BY, BW, BH = J["box"]
    lab = np.load(os.path.join(HERE, "base", "labels.npz"))["lab"]
    kinds = np.array(["-"] + [l["kind"] for l in J["locations"]], dtype=object)
    crest = np.isin(kinds[lab], ["impassable ridge", "edge wall"])
    van = json.load(open(r"C:\Program Files (x86)\Steam\steamapps\common\Europa Universalis V\game\in_game\gfx\terrain2"
                         r"\terrain_cache\ingame_decals.json", encoding="utf-8-sig"))
    tiles = [t for t in van if t["decal_name"].startswith("heightmap_")]
    assert len(tiles) == 16
    rng = np.random.default_rng(1337)
    din = ndimage.distance_transform_edt(crest)
    out = []
    wall = kinds[lab] == "edge wall"
    for step, sel in ((9, crest & ~wall), (16, wall & (din < 50))):     # ~1,200 on the ridges, ~2,000 along the walls
      for y in range(0, BH, step):
        for x in range(0, BW, step):
            jx, jy = x + int(rng.integers(step)), y + int(rng.integers(step))
            if jy >= BH or jx >= BW or not sel[jy, jx]:
                continue
            core = min(1.0, din[jy, jx] / 8.0)
            s = 0.05 + 0.07 * core * rng.random()
            name = str(rng.choice(["mountain_01", "mountain_01", "mountain_02", "mountain_03"]))
            out.append((name, (BX + jx) * 4, (CH - (BY + jy)) * 4, float(rng.uniform(0, 360)), s, s * rng.uniform(0.6, 1.0),
                        (0.08 + 0.12 * core) * rng.uniform(0.75, 1.1)))
    # the volcano
    MI = J["mi_per_picture_px"]
    out.append(("volcano_01", (BX + 160 + 100 * MI) * 4, (CH - (BY + 160 + 890 * MI)) * 4, 0.0, 0.12, 0.12, 0.35))
    D = []
    for i, (name, x, y, rot, sx, sy, st) in enumerate(out):
        D.append({"decal_name": name, "decal_tags": [],
                  "decal_transform": {"position": {"x": int(round(x)), "y": int(round(y))}, "rotation": round(rot, 3),
                                      "scale": {"x": round(sx, 3), "y": round(sy, 3)}},
                  "decal_params": {"strength": round(st, 3), "fade_margin": 0, "heightblendmode": "add",
                                   "materialblendmode": "min", "curvatureblendmode": "addsub", "curvature_strength": 1,
                                   "depth_priority": 17 + i, "groundlevel": 0},
                  "decal_size": {"x": 1024, "y": 1024}})
    p = os.path.join(MOD, "in_game", "gfx", "terrain2", "terrain_cache", "ingame_decals.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w", encoding="utf-8-sig").write(json.dumps(tiles + D, indent="\t"))
    return len(D)


def main():
    workers = int(args[args.index("--workers") + 1]) if "--workers" in args else 4
    only = [int(t) for t in args[args.index("--tiles") + 1].split(",")] if "--tiles" in args else list(range(1, 17))
    g = load()
    # legacy half-resolution heightmap (vanilla keeps one; Earth's otherwise)
    hp = os.path.join(MOD, "in_game", "gfx", "terrain2", "heightmap.png")
    os.makedirs(os.path.dirname(hp), exist_ok=True)
    Image.fromarray(np.clip(g["hc"][::2, ::2], 0, 65535).astype(np.uint16)).save(hp)
    print("stamps:", stamps())
    old = json.load(open(MANIFEST)) if os.path.exists(MANIFEST) else {}
    new = {k: dict(v) for k, v in old.items() if isinstance(v, dict)}
    todo, prev = [], {}
    for n in only:
        inp = tile_input(n)
        done = os.path.exists(os.path.join(DEC, f"heightmap_{n}_16", f"heightmap_{n}_16_mask_16.png"))
        e = new.get(str(n), {})
        if e.get("input") == inp and "output" in e and done and "--force" not in args:   # finished with these inputs
            print(f"tile {n:2d} unchanged, skipped")
        else:
            prev[n] = e.get("output")                                      # compared with the new output
            todo.append(n); new[str(n)] = {"input": inp}                      # "output" only once the tile is written
    bake = []
    if todo:
        print(f"building {len(todo)} tiles with {min(workers, len(todo))} workers ...", flush=True)
        with ProcessPoolExecutor(min(workers, len(todo))) as ex:
            for n, dg in ex.map(run, todo):
                if prev.get(n) != dg:
                    bake.append(n)
                new[str(n)]["output"] = dg
                print(f"tile {n:2d} written", "(changed)" if n in bake else "(same as before)", flush=True)
                json.dump(new, open(MANIFEST, "w"), indent=1)
    json.dump(new, open(MANIFEST, "w"), indent=1)
    bake.sort()
    print("needs editor bake:", ", ".join(f"heightmap_{n}_16" for n in bake) if bake else "none")


if __name__ == "__main__":
    main()
