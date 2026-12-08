"""Kingdom of the Dawn, map step 1: read the user's picture and drawn sheets into masks at picture resolution.

Usage: python parse.py [--debug DIR]      -> source/parsed.npz

Inputs (source/): image0.jpg (the user's map, 1586x992) and the drawing sheets 01-03 (2x copies with a 330-px key
band on top: sheet x = 2*pic x, sheet y = 330 + 2*pic y).
- Coast: the thick black line between green land and blue water; black pixels take the class of the nearest
  non-black pixel, so the coast runs down the middle of the line.
- Water without a black outline is the user's drawn rivers/lakes (light lines on the land): lakes if they are wide
  enough, rivers (kept as hints) otherwise.
- Sheets: the user drew closed loops (outlines, not fills). Each colour's strokes split the picture into pieces;
  the pieces that are "inside" are chosen by the seed points in LOOPS below (picture px), read off the sheets by eye.
"""
import json, os, sys
import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "source")
DEBUG = sys.argv[sys.argv.index("--debug") + 1] if "--debug" in sys.argv else None
FOUR = ndimage.generate_binary_structure(2, 1)

im = np.array(Image.open(os.path.join(SRC, "image0.jpg")).convert("RGB")).astype(np.int16)
H, W = im.shape[:2]
r, g, b = im[..., 0], im[..., 1], im[..., 2]
mx, mn = im.max(2), im.min(2)
black = mx < 70
blue = (b > 170) & (b > r + 70) & (b > g + 25)                     # sea and lake blue, the whirlpool
green = (g > 150) & (g > r + 50) & (g > b + 50)
tan = (r > 170) & (g > 170) & (b < 140) & (abs(r - g) < 40)
volc = (mx < 90) & (mx - mn < 18) & (mx > 35)                        # the dark-grey volcanic land
# the volcanic land is drawn dark grey: open it so the thin black lines don't count as volcanic ground
volc = ndimage.binary_opening(volc, iterations=3)

# water with no black line near it but land green beside it: the drawn rivers and lakes
near_black = ndimage.binary_dilation(black, iterations=1)
near_green = ndimage.binary_dilation(green, iterations=2)
fresh = blue & near_green & ~near_black
fresh = ndimage.binary_propagation(fresh, mask=blue & ~near_black)  # whole drawn lake
lake = ndimage.binary_opening(fresh, iterations=2)                   # wide enough to stay water
lake = ndimage.binary_dilation(lake, iterations=2) & fresh                # the lake's own edge back, not the rivers
river = fresh & ~lake
water = blue & ~river
# every other non-black pixel is land (green, tan, volcanic grey, symbols, forest and mountain drawings)
known = ~black
cls = np.where(water, 1, 0).astype(np.uint8)                         # 0 land, 1 water
idx = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
cls = cls[idx[0], idx[1]]
cls[river] = 0
land = cls == 0
# specks: land pieces under 6 px and water pieces under 6 px that are enclosed by land are dropped
lb, n = ndimage.label(land, FOUR); sz = np.bincount(lb.ravel()); land[(sz[lb] < 6) & land] = False
lb, n = ndimage.label(~land, FOUR); sz = np.bincount(lb.ravel()); land[(sz[lb] < 6) & ~land] = True
# straits too thin to survive in the picture (loops.json)
from PIL import ImageDraw as _D
_ch = Image.new("1", (W, H), 0); _d = _D.Draw(_ch)
for seg in json.load(open(os.path.join(HERE, "loops.json"), encoding="utf-8")).get("water_channels", []):
    _d.line([tuple(p) for p in seg], fill=1, width=3)
land &= ~np.array(_ch, bool)
# navy land pieces with no green in them are sea symbols (the whirlpool), not islands
lb, n = ndimage.label(land, FOUR)
gfrac = ndimage.mean(green | tan | volc, lb, np.arange(1, n + 1))
szs = np.bincount(lb.ravel(), minlength=n + 1)[1:]
navy = (b > r + 40) & (b > 50)                                       # the whirlpool is dark navy; tiny islands are black
nfrac = ndimage.mean(navy, lb, np.arange(1, n + 1))
symbol = np.nonzero((gfrac < 0.02) & (nfrac > 0.5) & (szs < 5000))[0] + 1
land[np.isin(lb, symbol)] = False
print("sea symbols turned to water:", len(symbol), "pieces,", int(szs[symbol - 1].sum()), "px")
# water: joined to the picture's edge = sea; enclosed = lake
wl, n = ndimage.label(~land, FOUR)
edge_ids = set(np.unique(np.r_[wl[0], wl[-1], wl[:, 0], wl[:, -1]]).tolist()) - {0}
sea = np.isin(wl, list(edge_ids))
lakes = ~land & ~sea
print("picture", W, H, "land %.1f%%" % (100 * land.mean()), "lake px", int(lakes.sum()), "river px", int(river.sum()))

# islands: pieces of land inside the thick coast lines (the thin internal lines don't split them). An island whose
# outline touches the mainland's is one piece of land in the picture but its own piece here. Pieces that don't face the
# sea (enclosed by thick lines inside the land), or are slivers, join the biggest piece of their land.
thick = ndimage.binary_opening(black, structure=np.ones((3, 3)))
cl, ncl = ndimage.label(land & ~thick, FOUR)
csz = np.bincount(cl.ravel(), minlength=ncl + 1); csz[0] = 0
cl[csz[cl] < 12] = 0
ll, nll = ndimage.label(land, FOUR)
near_water = ndimage.binary_dilation(~land, iterations=6)
for i in range(1, nll + 1):
    m = ll == i
    ids = np.unique(cl[m]); ids = ids[ids > 0]
    if len(ids) < 2:
        continue
    biggest = ids[np.argmax(csz[ids])]
    for j in ids:
        # slivers under ~20 mi thick are pinched-off bits of the coast, not islands
        if j != biggest and (not (near_water & (cl == j)).any() or ndimage.distance_transform_edt(cl == j).max() < 3.0):
            cl[cl == j] = biggest
csz = np.bincount(cl.ravel(), minlength=ncl + 1)
idx = ndimage.distance_transform_edt(cl == 0, return_distances=False, return_indices=True)
comp = cl[idx[0], idx[1]]                                               # nearest piece, for land and water alike
comp_area = csz[comp].astype(np.int32)                                  # picture px of that piece
print("land pieces (islands and mainlands):", len(np.unique(cl)) - 1)

# fill the tan and volcanic zones across the internal lines drawn through them
def zone(m, close):
    m = ndimage.binary_closing(m, iterations=close) & land
    lb, n = ndimage.label(m); sz = np.bincount(lb.ravel()); sz[0] = 0
    return np.isin(lb, np.nonzero(sz > 300)[0])
tanz, volcz = zone(tan, 3), zone(volc, 4)
volcz = ndimage.binary_fill_holes(volcz) & land                         # the volcano drawing in the middle
print("tan zone px", int(tanz.sum()), "volcanic px", int(volcz.sum()))


# ------------------------------------------------------------------ the sheets
def sheet(name):
    s = np.array(Image.open(os.path.join(SRC, name + ".png")).convert("RGB")).astype(np.int16)[330:330 + 2 * H, :2 * W]
    return s


def strokes(s, col, grow=2):
    rr, gg, bb = s[..., 0], s[..., 1], s[..., 2]
    if col == "black":
        m = s.max(2) <= 20                                            # pure black only (the sheet's own lines are grey)
    elif col == "red":                                               # soft brush edges included
        m = (rr > 170) & (rr - gg > 70) & (abs(gg - bb) < 30)
    elif col == "yellow":
        m = (rr > 190) & (gg > 170) & (rr - bb > 110)
    elif col == "blue":
        m = (bb > 170) & (bb - rr > 110) & (bb - gg > 60)
    m = m.reshape(H, 2, W, 2).any(axis=(1, 3))                       # to picture px
    return ndimage.binary_dilation(m, iterations=grow)


def closed(st):
    """strokes as boundaries: close gaps, and carry loose ends near the picture's edge out to the edge"""
    st = ndimage.binary_closing(np.pad(st, 8), iterations=5)[8:-8, 8:-8] | st
    B = 30
    cols = np.nonzero(st[:B].any(0))[0]
    for x in cols: st[:np.nonzero(st[:B, x])[0].max() + 1, x] = True
    cols = np.nonzero(st[-B:].any(0))[0]
    for x in cols: st[H - B + np.nonzero(st[-B:, x])[0].min():, x] = True
    rows = np.nonzero(st[:, :B].any(1))[0]
    for y in rows: st[y, :np.nonzero(st[y, :B])[0].max() + 1] = True
    rows = np.nonzero(st[:, -B:].any(1))[0]
    for y in rows: st[y, W - B + np.nonzero(st[y, -B:])[0].min():] = True
    return st


# seed points (picture px x, y) inside each drawn area, read off the sheets; extra stroke segments where a leak needs closing
LOOPS = json.load(open(os.path.join(HERE, "loops.json"), encoding="utf-8"))

out = dict(land=land, sea=sea, lakes=lakes, river=river, tan=tanz, volcanic=volcz)
S2, S3, S1 = sheet("02_impassable_and_wasteland"), sheet("03_location_density"), sheet("01_scale_and_edges")
dbg = {}
from PIL import ImageDraw
for sname, sh, cols, keys in (("02", S2, ("black", "red"), ("impassable", "wasteland")),
                              ("03", S3, ("yellow", "blue", "red"), ("dense", "sparse", "very_sparse"))):
    st = np.zeros((H, W), bool)
    for c in cols:
        st |= strokes(sh, c)
    extra = Image.new("1", (W, H), 0); d = ImageDraw.Draw(extra)
    for seg in LOOPS.get("bridges_" + sname, []):
        d.line([tuple(p) for p in seg], fill=1, width=3)
    st = closed(st | np.array(extra, bool))
    lb, n = ndimage.label(~st, FOUR)
    taken = np.zeros((H, W), bool)
    for key in keys:
        sel = np.zeros((H, W), bool)
        for x, y in LOOPS.get(key, []):
            v = lb[y, x]
            assert v > 0, (key, x, y, "seed on a stroke")
            sel |= lb == v
        sel &= ~taken
        taken |= sel
        out[key] = sel
        print(key, "chosen px", int(sel.sum()), "on land", int((sel & land).sum()))
    # stroke pixels go to the piece nearest them
    idx = ndimage.distance_transform_edt(st, return_distances=False, return_indices=True)
    for key in keys:
        out[key] = out[key][idx[0], idx[1]]
    if sname == "02" and LOOPS.get("wasteland_top_strip"):
        # the north wasteland strip is thinner than the edge band: the land above the red line counts as wasteland
        red = strokes(sh, "red")
        for x in np.nonzero(red[:30].any(0))[0]:
            out["wasteland"][:np.nonzero(red[:30, x])[0].max() + 1, x] = True
    dbg[sname] = (st, lb, n, [out[k] for k in keys])
    print("sheet", sname, "pieces", n)

# 2,700-mile line: the longest black stroke on sheet 01
lb1, n1 = ndimage.label(strokes(S1, "black"), np.ones((3, 3)))
best = None
for v, sl in enumerate(ndimage.find_objects(lb1), 1):
    span_x = sl[1].stop - sl[1].start
    if best is None or span_x > best[0]:
        best = (span_x, v)
ys, xs = np.nonzero(lb1 == best[1])
i0, i1 = np.argmin(xs), np.argmax(xs)
p0, p1 = (int(xs[i0]), int(ys[i0])), (int(xs[i1]), int(ys[i1]))
span = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])) - 4                # the stroke's dilation at each end
print("2700-mi line", p0, p1, "length %.1f px -> %.3f mi per picture px" % (span, 2700 / span))
# edges: the colour drawn along each stretch of the picture's border (per 8-px step)
EDGE = {}
for col in ("red", "yellow", "blue"):
    st = strokes(S1, col)
    EDGE[col] = st
band = 14
def edge_code(y, x):
    for c, code in (("red", "wall"), ("yellow", "later"), ("blue", "sea")):
        y0, y1 = max(y - band, 0), min(y + band, H); x0, x1 = max(x - band, 0), min(x + band, W)
        if EDGE[c][y0:y1, x0:x1].any():
            return code
    return "none"
edges = {"top": [edge_code(0, x) for x in range(0, W, 8)], "bottom": [edge_code(H - 1, x) for x in range(0, W, 8)],
         "left": [edge_code(y, 0) for y in range(0, H, 8)], "right": [edge_code(y, W - 1) for y in range(0, H, 8)]}
for k, v in edges.items():
    for i in range(len(v)):
        if v[i] == "none":
            j = min((j for j in range(len(v)) if v[j] != "none"), key=lambda j: abs(j - i))
            v[i] = v[j]
    runs, last = [], None
    for i, c in enumerate(v):
        if c != last:
            runs.append([c, i * 8]); last = c
    print("edge", k, runs)

np.savez_compressed(os.path.join(SRC, "parsed.npz"), mi_per_px=2700 / span, line=np.array([p0, p1]), comp=comp.astype(np.int32),
                    comp_area=comp_area,
                    edges=json.dumps(edges), **out)

if DEBUG:
    os.makedirs(DEBUG, exist_ok=True)
    base = np.zeros((H, W, 3), np.uint8); base[land] = (235, 235, 225); base[sea] = (150, 170, 200)
    base[lakes] = (60, 110, 200); base[river] = (0, 80, 255); base[tanz] = (230, 210, 140); base[volcz] = (110, 110, 110)
    Image.fromarray(base).save(os.path.join(DEBUG, "parsed_ground.png"))
    rng = np.random.default_rng(1)
    tint = [np.array(c) for c in ((255, 215, 0), (0, 80, 255), (230, 0, 0))]
    for sname, (st, lb, n, sels) in dbg.items():
        pal = rng.integers(90, 200, (n + 1, 3)).astype(np.uint8); pal[0] = 0
        img = pal[lb]
        if sname == "02":
            order = [tint[0], tint[2]]
        else:
            order = tint
        for sel, t in zip(sels, order):
            img[sel] = (img[sel] * 0.3 + t * 0.7).astype(np.uint8)
        img[~land & (img.sum(2) > 0)] = (img[~land & (img.sum(2) > 0)] * 0.6).astype(np.uint8)
        img[st] = 0
        im2 = Image.fromarray(img); d = ImageDraw.Draw(im2)
        for v, sl in enumerate(ndimage.find_objects(lb), 1):
            if sl is None:
                continue
            m = lb[sl] == v
            if m.sum() < 150:
                continue
            dt = ndimage.distance_transform_edt(m)
            yy, xx = np.unravel_index(np.argmax(dt), dt.shape)
            d.text((int(xx + sl[1].start) - 4, int(yy + sl[0].start) - 5), str(v), fill=(255, 255, 255))
        im2.save(os.path.join(DEBUG, f"pieces_{sname}.png"))
