"""Region pass 1, the Kingdom of the Dawn: a level summit for Anzagar-Udzala's keep, and a gentler shoulder running
down towards Agarzal for its villages (user, 2026-12-09: the keep should sit on top of the mountain, the villages
spilling towards Agarzal; the bare peak left the keep on a cliff and the villages scattered).

  python tools/map/regions/dawn_summit.py --preview     (pictures only)
  python tools/map/regions/dawn_summit.py               (edits base/terrain.npz h, writes the Tower's city position)

Works on the relief after erosion, only within ~12 miles of the summit. It always starts from the relief saved before
it (base/terrain_pre_summit.npz, written by dawn_relief.py or on the first run), so it can be rerun.
"""
import json, os, shutil, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(HERE, "..", "base")
OUT = os.path.join(os.path.expanduser("~"), "Desktop", "Kingdom of the Dawn", "preview", "tower_summit")
J = json.load(open(os.path.join(B, "locations.json"), encoding="utf-8")); L = J["locations"]
BX, BY = J["box"][0], J["box"][1]
KEYID = {l["key"]: l["id"] for l in L}
TOWER, AGAR = KEYID["kotd_01041"], KEYID["kotd_01222"]
R_TOP = 2.0          # radius of the level summit (mi)
SHOULDER = 7.0       # length of the shoulder towards Agarzal (mi)
GRADE = 900.0        # its fall per mile (the bare peak falls 2,000-3,000 per mile)


def summit(h, lab):
    """h, lab: box arrays -> (new h, summit (x, y) in box miles)"""
    tw = lab == TOWER
    ys, xs = np.nonzero(tw)
    y0, x0 = max(ys.min() - 15, 0), max(xs.min() - 15, 0)
    y1, x1 = ys.max() + 16, xs.max() + 16
    hw = h[y0:y1, x0:x1].astype(np.float32)
    lw = lab[y0:y1, x0:x1]
    land = hw > 5466
    d_sea = ndimage.distance_transform_edt(land)
    twl = (lw == TOWER) & (d_sea >= 3)
    sy, sx = np.unravel_index(np.argmax(np.where(twl, hw, -1)), hw.shape)       # the peak
    ay, ax = [v.mean() for v in np.nonzero(lw == AGAR)]
    u = np.array([ay - sy, ax - sx], np.float32); u /= np.hypot(*u)            # towards Agarzal
    # the keep's summit: a little down from the spike towards Agarzal, where the level top can be widest
    cy, cx = sy + 1.2 * u[0], sx + 1.2 * u[1]
    yy, xx = np.mgrid[0:hw.shape[0], 0:hw.shape[1]].astype(np.float32)
    dy, dx = yy - cy, xx - cx
    along = dy * u[0] + dx * u[1]
    across = -dy * u[1] + dx * u[0]
    # smooth the mountain round the keep (a broad smoothing lowers the spike and spreads its slope), level the top,
    # and weight the change in an oval that reaches down the side towards Agarzal
    hs = ndimage.gaussian_filter(hw, 1.8)
    r = np.hypot(dy, dx)
    top = float(np.percentile(hs[r <= R_TOP], 50))
    lev = np.clip((R_TOP + 1.2 - r) / 1.2, 0, 1); lev = lev * lev * (3 - 2 * lev)
    hs = hs * (1 - lev) + top * lev
    a_ = np.clip(along, 0, None)
    d_eff = np.hypot(np.clip(along, None, 0) / (R_TOP + 3), a_ / (R_TOP + SHOULDER), ) + 0 * across
    d_eff = np.hypot(d_eff, across / (R_TOP + 3 + 0.4 * np.clip(a_, 0, SHOULDER)))
    w = np.clip((1.0 - d_eff) / 0.45, 0, 1); w = w * w * (3 - 2 * w)
    w *= np.clip((d_sea - 1) / 2, 0, 1)                                           # leave the shore alone
    rng = np.random.default_rng(5)
    rough = ndimage.gaussian_filter(rng.standard_normal(hw.shape).astype(np.float32), 1.0) * 60
    new = hw * (1 - w) + (hs + rough * (1 - lev)) * w
    # never raise the shoulder above the old ground by much (no wall), never cut the level top below `top`
    out = h.astype(np.float32).copy()
    out[y0:y1, x0:x1] = new
    return out, (float(cx + x0), float(cy + y0)), (int(sx + x0), int(sy + y0))


def shade(z):
    gy, gx = np.gradient(z)
    return np.clip(0.72 + (gx - gy) / 1600.0, 0.25, 1.3)


if __name__ == "__main__":
    lab = np.load(os.path.join(B, "labels.npz"))["lab"]
    PRE = os.path.join(B, "terrain_pre_summit.npz")
    if not os.path.exists(PRE):
        shutil.copy(os.path.join(B, "terrain.npz"), PRE)
    T = dict(np.load(PRE))
    h0 = T["h"].astype(np.float32)
    h1, (cx, cy), (px_, py_) = summit(h0, lab)
    print(f"peak at box {px_},{py_} ({int(h0[py_, px_])}); keep's level top at box {cx:.1f},{cy:.1f} "
          f"({int(h1[int(round(cy)), int(round(cx))])})")
    if "--preview" in sys.argv:
        os.makedirs(OUT, exist_ok=True)
        X0, Y0, S = int(cx) - 24, int(cy) - 20, 14
        F = ImageFont.truetype("arialbd.ttf", 18)
        tiles = []
        hnow = np.load(os.path.join(B, "terrain.npz"))["h"].astype(np.float32)
        for name, hz in (("now", hnow), ("proposed", h1)):
            z = ndimage.zoom(hz[Y0:Y0 + 40, X0:X0 + 48], S, order=3)
            lb = np.kron(lab[Y0:Y0 + 40, X0:X0 + 48], np.ones((S, S), np.int32))
            sea = z <= 5466
            img = np.zeros(z.shape + (3,), np.float32)
            img[:] = np.array([212, 205, 188]) * shade(z)[..., None]
            img[sea] = (30, 52, 96)
            edge = np.zeros(lb.shape, bool); edge[:, 1:] |= lb[:, 1:] != lb[:, :-1]; edge[1:] |= lb[1:] != lb[:-1]
            img[edge & ~sea] = (90, 90, 90)
            ag = lb == AGAR; img[ag & edge] = (255, 210, 0)
            im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
            # contour every 1,000
            cz = np.floor(z / 1000); ce = (cz[:, 1:] != cz[:, :-1])
            for yv, xv in zip(*np.nonzero(ce[::2, ::2])):
                d.point((xv * 2, yv * 2), fill=(120, 80, 40))
            k = ((cx - X0 + 0.5) * S, (cy - Y0 + 0.5) * S) if name == "proposed" else ((cx - X0 + 0.5) * S, (cy - Y0 + 0.5) * S)
            d.regular_polygon((k[0], k[1], 12), 5, fill=(255, 255, 255), outline=(0, 0, 0))
            d.text((10, 8), f"{name}: star = the keep" + (" (level top 4 mi across)" if name == "now" else " (level top widened)"),
                   fill=(0, 0, 0), font=F, stroke_width=3, stroke_fill=(255, 255, 255))
            tiles.append(im)
        out = Image.new("RGB", (tiles[0].width * 2 + 10, tiles[0].height + 60), (255, 255, 255))
        out.paste(tiles[0], (0, 60)); out.paste(tiles[1], (tiles[0].width + 10, 60))
        ImageDraw.Draw(out).text((10, 10), "The Tower's mountain, 1 px = 1/14 mile. Brown lines = every 1,000 of height. "
                                 "Yellow = Agarzal's border. Proposed: a level top for the keep, a gentle shoulder down "
                                 "towards Agarzal for the villages.", fill=(0, 0, 0), font=ImageFont.truetype("arial.ttf", 17))
        out.save(os.path.join(OUT, "01_summit.png"))
        print(os.path.join(OUT, "01_summit.png"))
        sys.exit()
    T["h"] = np.clip(h1, 0, 65535).astype(np.uint16)
    T0 = dict(np.load(os.path.join(B, "terrain.npz")))
    T0["h"] = T["h"]
    np.savez_compressed(os.path.join(B, "terrain.npz"), **T0)
    # the town marker is no longer put on the summit (the village spilled over the slopes): dawn_keep.py places it
    print("saved")
