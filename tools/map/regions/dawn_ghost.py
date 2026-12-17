"""Region pass 1, the Kingdom of the Dawn: the drowned peninsula's lighter water ("ghost").

  python tools/map/regions/dawn_ghost.py        (then python tools/map/water.py .)

The islands, the Drowned Lands and the sea joining them to the mainland were once one peninsula of the mainland. The
sea over it stays deep (only the Drowned Lands inside the southern islands are shallow), but its old outline shows as
lighter water, as Earth's continents did in vanilla's water colour. The user drew the outline on the previews in
Desktop/Kingdom of the Dawn/preview/light_area_and_straits/ (01, 03); 07 is this shape.

Rewrites only the "ghost" array of base/terrain.npz (0-255), which only water.py reads: the tiles don't change, so no
editor bake. dawn_relief.py calls ghost() too, so rerunning it keeps the same shape.
"""
import json, os
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(HERE, "..", "base")
X0, Y0, X1, Y1 = 4050, 200, 5550, 2120          # window (box miles); the noise depends on it, keep it fixed
LANDK = ("land", "volcanic", "mountains", "wasteland")

# the outline, from the user's red lines (box miles), clockwise from the north-west
PEN = [(4830, 330), (4920, 290), (5030, 285), (5180, 330), (5275, 390), (5330, 470), (5335, 600),
       (5345, 766), (5335, 796), (5320, 886), (5280, 966), (5255, 1036), (5235, 1096), (5225, 1156), (5200, 1231),  # east line
       (5200, 1336), (5180, 1396), (5110, 1496), (5050, 1596), (4980, 1676), (4915, 1751),                         # the Drowned's east
       (4800, 1811), (4700, 1851), (4605, 1896), (4530, 1951), (4450, 1981), (4375, 1996),                         # south line
       (4270, 2005), (4270, 1600), (4240, 1570), (4080, 1560), (4080, 1340), (4180, 1320), (4265, 1285),           # inside the mainland,
       (4300, 1250), (4420, 1255), (4500, 1255),                                                                   # round the whole bay
       (4515, 1246), (4565, 1246), (4590, 1231), (4630, 1201), (4670, 1171), (4700, 1151), (4720, 1116),           # north-west line,
       (4740, 1096), (4760, 1061), (4835, 996),                                                                    # to the cape
       (4892, 865), (4885, 770), (4868, 700), (4862, 600), (4838, 450)]
# big shapes, so the coast isn't straight or parallel-sided: (x, y, radius, amount); + = cape, - = bay
BUMPS = [(4885, 545, 60, -115),   # deep bay on the head's west side, between the northern isles and the great island
         (5110, 300, 45, -45),    # bay in the head's north coast
         (4815, 325, 55, 20),     # north-west cape
         (4605, 1335, 85, -60),   # broad bay on the Drowned Lands' west coast
         (4740, 1080, 45, 25),    # headland north of it
         (5290, 1050, 55, 60),    # cape bulging out of the east coast below the Tower
         (5215, 1330, 60, -40),   # bay south of that cape
         (4990, 1760, 60, 30),    # south-east cape
         (4560, 1215, 40, 22)]    # round off the corner at the cape


def ghost(lab, kind, keep):
    """lab: box labels; kind: location kinds by id; keep: box Drowned Lands shoals 0-255 -> box ghost 0-255 (uint8)."""
    lb = lab[Y0:Y1, X0:X1]
    kp = keep[Y0:Y1, X0:X1].astype(np.float32) / 255.0
    land = np.isin(kind[lb], LANDK)
    lake = kind[lb] == "lake"
    hh, ww = lb.shape

    def fbm(scale, seed, oct=4):
        rng = np.random.default_rng(seed); out = np.zeros((hh, ww), np.float32); a = 1.0; tot = 0
        for o in range(oct):
            s = max(scale / 2 ** o, 1.0)
            n = rng.random((int(hh / s) + 3, int(ww / s) + 3)).astype(np.float32)
            out += a * ndimage.zoom(n, s, order=3)[:hh, :ww]; tot += a; a *= 0.5
        return out / tot

    im = Image.new("L", (ww, hh), 0); ImageDraw.Draw(im).polygon([(x - X0, y - Y0) for x, y in PEN], fill=255)
    m = np.array(im) > 0
    sd = ndimage.distance_transform_edt(m) - ndimage.distance_transform_edt(~m)
    sd = ndimage.gaussian_filter(sd.astype(np.float32), 10)                      # no sharp corners
    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
    for x, y, r, a in BUMPS:
        sd += a * np.exp(-(((xx - (x - X0)) ** 2 + (yy - (y - Y0)) ** 2) / (r * r)))
    sd += 34 * (fbm(220, 650, 2) - 0.5)                                         # the width swells and pinches slowly
    # the islands are the old hilltops: the old coast reaches out to each, as headlands
    comp, n = ndimage.label(land)
    sizes = ndimage.sum(land, comp, range(1, n + 1))
    isl = land & m & (sizes[np.maximum(comp - 1, 0)] < 200000)
    d_isl = ndimage.distance_transform_edt(~isl)
    sd = np.maximum(sd, 22 - 0.9 * d_isl)
    sd = np.maximum(sd, 8 - ndimage.distance_transform_edt(kp < 0.1))          # never bare shallows against deep sea
    # detail that follows the land: ragged, with inlets, by the mountain islands; smoother along the low south
    rug = ndimage.gaussian_filter(isl.astype(np.float32), 45); rug = np.clip(rug / max(rug.max(), 1e-6) * 3, 0, 1)
    rough = 0.45 + 1.1 * rug
    ridge = 1 - np.abs(2 * fbm(16, 654) - 1)
    sd += rough * (22 * (fbm(60, 651) - 0.5) + 12 * (fbm(20, 652) - 0.5) + 5 * (fbm(6, 653) - 0.5))
    sd -= 26 * rug * np.clip((ridge - 0.72) / 0.28, 0, 1) ** 2
    sd = np.maximum(sd, 10 - d_isl)                                             # no island right on the old coast
    gw = np.clip((sd + 1.5) / 3.0, 0, 1); gw = gw * gw * (3 - 2 * gw)
    gw *= (1 - kp) * ~lake           # not lakes, not the shallows themselves (water.py keeps it to water)
    out = np.zeros(lab.shape, np.uint8)
    out[Y0:Y1, X0:X1] = np.round(gw * 255).astype(np.uint8)
    return out


def load_kind():
    L = json.load(open(os.path.join(B, "locations.json"), encoding="utf-8"))["locations"]
    return np.array(["none"] + [l["kind"] for l in L])


if __name__ == "__main__":
    lab = np.load(os.path.join(B, "labels.npz"))["lab"]
    T = dict(np.load(os.path.join(B, "terrain.npz")))
    T["ghost"] = ghost(lab, load_kind(), T["keep"])
    np.savez_compressed(os.path.join(B, "terrain.npz"), **T)
    print("ghost: %d sq mi of lighter water" % int((T["ghost"] > 127).sum()))
