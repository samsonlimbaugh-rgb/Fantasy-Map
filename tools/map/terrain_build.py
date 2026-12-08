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
TILE_VERSION = "1"        # raise when tile() or the masks change, so every tile is rebuilt


# ------------------------------------------------------------------ shared data (loaded once per process)
def load():
    global G
    if G is not None:
        return G
    J = json.load(open(os.path.join(HERE, "base", "locations.json"), encoding="utf-8"))
    BX, BY, BW, BH = J["box"]
    hb = np.load(os.path.join(HERE, "base", "terrain.npz"))["h"].astype(np.float32)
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
    G = dict(hc=hc, lab=lab, cls=cls, tix=tix, void=void, riv=riv)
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
    s, amp, tot = 0.0, 1.0, 0.0
    for o in range(octaves):
        s = s + amp * vnoise(mx, my, freq * 2 ** o, seed + 17 * o)
        tot += amp; amp *= 0.5
    return (s / tot).astype(np.float32)


def edt(a):
    if a.all():
        return np.full(a.shape, np.inf, np.float32)
    return ndimage.distance_transform_edt(a).astype(np.float32)


# ------------------------------------------------------------------ one tile
def tile(n):
    g = load()
    col, row = (n - 1) // 4, (n - 1) % 4
    cx0, cy0 = col * TW // 2, row * TH // 2                    # tile origin, map px
    x0, y0 = max(cx0 - MARGIN, 0), max(cy0 - MARGIN, 0)
    x1, y1 = min(cx0 + TW // 2 + MARGIN, CW), min(cy0 + TH // 2 + MARGIN, CH)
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
    gy, gx = np.gradient(h)
    rough = np.clip(np.hypot(gx, gy) / 400.0, 0, 1)
    hi = np.clip((h - 7000) / 12000, 0, 1)
    det = 2 * fbm(mx, my, 1 / 1.6, 401, 3) - 1
    h += det * (35 + 260 * hi + 380 * rough * hi)
    # the shore from the water at decal resolution (smooth, never land over real water). The void outside the map is
    # scenery: it keeps its own heights (sea beyond the sea edges), and counts as water where it lies below sea level.
    h_void = h.copy()
    wmask = water2 | (void2 & (h < SEA))
    sdf = edt(~wmask) - edt(wmask)
    sdf = ndimage.gaussian_filter(np.clip(sdf, -40, 40), 3.0)
    wet = (sdf <= 0) | wmask
    dist_water = np.maximum(sdf, 0) + (~wet) * 0.5
    dist_land = np.maximum(-sdf, 0) + wet * 0.5
    ramp = np.clip(dist_water / 12.0, 0, 1)
    land_h = SEA + 120 + (np.maximum(h, SEA + 120) - SEA - 120) * ramp
    h = np.where(wet, np.minimum(h, SEA - 60 - dist_land * 14), land_h)
    h = np.where(void2, h_void, h)
    h = np.clip(h, 0, 65535)
    # ---------------------------------------------------------------- masks
    masks = np.zeros((NMASK, RH, RW), np.uint8)
    land = ~water2
    dsea = edt(~sea2)
    dland_sea, (iy, ix) = ndimage.distance_transform_edt(sea2, return_indices=True)
    TI = g["tix"][lab2]
    TIc = np.where(sea2, TI[iy, ix], TI)
    band = (land & ~void2 & (dsea <= COAST_PX)) | (sea2 & (dland_sea <= COAST_PX) & ~void2[iy, ix])
    for k in range(5):
        masks[k][band & (TIc == k)] = 255
    masks[5][land & (dsea > COAST_PX) & (dsea <= 12)] = 255
    rv = ndimage.binary_dilation(up(g["riv"][y0:y1, x0:x1]), iterations=2)
    masks[6][rv | (land & (edt(~lake2) <= 8))] = 255
    ground = land & ~void2
    for j, (freq, seed, thr) in enumerate([(1 / 6, 201, .60), (1 / 11, 202, .58), (1 / 3, 203, .62),
                                           (1 / 8, 204, .58), (1 / 15, 205, .60), (1 / 4, 206, .61)]):
        nz = fbm(mx, my, freq, seed, 5) + 0.08 * fbm(mx, my, freq * 6, seed + 50, 2)
        out = (np.clip((nz - thr) / 0.14, 0, 1) ** 1.5 * 255).astype(np.uint8)
        masks[10 + j] = np.where(ground, ndimage.gaussian_filter(out, 1.5), 0)
    gy, gx = np.gradient(h.astype(np.float32))
    slope = np.hypot(gx, gy) * 2.0
    s_ = np.clip(slope / 900.0, 0, 1)
    hi_ = np.clip((h - 13000.0) / 15000.0, 0, 1)
    cover = {7: 0.02 + 0.11 * s_, 8: 0.01 + 0.09 * hi_ * (0.4 + 0.6 * s_), 9: 0.12 * hi_ * (0.3 + 0.7 * s_),
             16: np.full(h.shape, 0.007, np.float32)}
    for k, (freq, seed) in {7: (1 / 3.0, 211), 8: (1 / 4.0, 212), 9: (1 / 2.5, 213), 16: (1 / 5.0, 214)}.items():
        nz = fbm(mx, my, freq, seed, 4)
        thr = 0.5 + 0.132 * ndtri(1 - np.clip(cover[k], 1e-4, 0.5))
        out = (np.clip((nz - thr) / 0.03 + 0.5, 0, 1) * 255).astype(np.uint8)
        masks[k] = np.where(ground, ndimage.gaussian_filter(out, 1.0), 0)
    masks = mountain_variation(masks, h, slope, (TI == 3) & ground, mx, my)
    for k in range(7):
        masks[k] = ndimage.gaussian_filter(masks[k], 2.0)
    # crop the margin away
    ox, oy = 2 * (cx0 - x0), 2 * (cy0 - y0)
    return n, h[oy:oy + TH, ox:ox + TW], masks[:, oy:oy + TH, ox:ox + TW]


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
    for a in (g["hc"][y0:y1, x0:x1], lab, g["cls"][lab], g["tix"][lab], g["void"][lab], g["riv"][y0:y1, x0:x1]):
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
    todo = []
    for n in only:
        inp = tile_input(n)
        done = os.path.exists(os.path.join(DEC, f"heightmap_{n}_16", f"heightmap_{n}_16_mask_16.png"))
        e = new.get(str(n), {})
        if e.get("input") == inp and "output" in e and done and "--force" not in args:   # finished with these inputs
            print(f"tile {n:2d} unchanged, skipped")
        else:
            todo.append(n); new[str(n)] = {"input": inp}                      # "output" only once the tile is written
    bake = []
    if todo:
        print(f"building {len(todo)} tiles with {min(workers, len(todo))} workers ...", flush=True)
        with ProcessPoolExecutor(min(workers, len(todo))) as ex:
            for n, dg in ex.map(run, todo):
                if new[str(n)].get("output") != dg:
                    bake.append(n)
                new[str(n)]["output"] = dg
                print(f"tile {n:2d} written", "(changed)" if n in bake else "(same as before)", flush=True)
                json.dump(new, open(MANIFEST, "w"), indent=1)
    json.dump(new, open(MANIFEST, "w"), indent=1)
    bake.sort()
    print("needs editor bake:", ", ".join(f"heightmap_{n}_16" for n in bake) if bake else "none")


if __name__ == "__main__":
    main()
