"""Hydraulic erosion on a height grid (1 px = 1 mile, game height units), plain numpy.

The relief of terrain_base.py and the region passes is made from noise, so its mountains look like noise ("the noise
on the mountains is still bad", user, 2026-12-09). Running water over it carves branching valleys and gullies, sharpens
the ridges between them and drops the sediment as fans and flats at the feet of the slopes - the shapes real
mountains have and noise lacks.

Method: rain droplets (the particle method popularised by Hans Beyer's 2015 thesis). Each droplet starts at a random
point, runs downhill with some inertia, picks up sediment while it is fast and its load is below what it can carry,
drops it where it slows or the ground levels, and evaporates. Positions are continuous, so the valleys follow the
ground in every direction (a first try with a grid water model carved channels along the grid's rows and columns).
Many droplets run at once (vectorised); erosion is spread over a small brush, so no one-cell pits.

erode(h, land, ...) -> (h, flow, dep)
  h     heights after erosion (changes only on `land`; never below just above sea level, so the coast stays)
  flow  how much water ran over each cell (log-scaled 0-1): gullies and valley floors
  dep   how much sediment settled there (0-1): fans, valley flats, scree at the feet of slopes
"""
import numpy as np
from scipy import ndimage

SEA = 5466.0


def _bilinear(a, x, y):
    x0 = np.floor(x).astype(np.int64); y0 = np.floor(y).astype(np.int64)
    fx, fy = x - x0, y - y0
    a00 = a[y0, x0]; a10 = a[y0, x0 + 1]; a01 = a[y0 + 1, x0]; a11 = a[y0 + 1, x0 + 1]
    hgt = a00 * (1 - fx) * (1 - fy) + a10 * fx * (1 - fy) + a01 * (1 - fx) * fy + a11 * fx * fy
    gx = (a10 - a00) * (1 - fy) + (a11 - a01) * fy
    gy = (a01 - a00) * (1 - fx) + (a11 - a10) * fx
    return hgt, gx, gy, x0, y0, fx, fy


def _splat(acc, x0, y0, fx, fy, amt):
    np.add.at(acc, (y0, x0), amt * (1 - fx) * (1 - fy))
    np.add.at(acc, (y0, x0 + 1), amt * fx * (1 - fy))
    np.add.at(acc, (y0 + 1, x0), amt * (1 - fx) * fy)
    np.add.at(acc, (y0 + 1, x0 + 1), amt * fx * fy)


def erode(h, land, drops_per_cell=2.5, seed=0, batch=None, life=40, inertia=0.1, capacity=3.0, min_slope=0.02,
          k_erode=0.05, k_deposit=0.08, max_step=200.0, evaporate=0.03, gravity=4.0, scale=20000.0, brush=0.9, keep_broad=6.0):
    rng = np.random.default_rng(seed)
    b = (h.astype(np.float32) / scale).astype(np.float64)
    b0 = b.copy()
    H, W = b.shape
    floor = (SEA + 90.0) / scale
    ys, xs = np.nonzero(land)
    if len(ys) == 0:
        return h.astype(np.float32), np.zeros_like(b, np.float32), np.zeros_like(b, np.float32)
    n_total = int(drops_per_cell * len(ys))
    # droplets of one batch all read the same heights, so a batch must be small next to the land (~1 drop per 40
    # cells) or their cuts stack up and flatten everything; and no cell moves more than max_step per batch
    batch = batch or max(1500, len(ys) // 40)
    lim = max_step / scale
    flow = np.zeros_like(b)
    depo = np.zeros_like(b)                                           # sediment dropped (gross)
    landf = land.astype(np.float64)
    done = 0
    while done < n_total:
        n = min(batch, n_total - done); done += n
        pick = rng.integers(0, len(ys), n)
        x = xs[pick] + rng.random(n); y = ys[pick] + rng.random(n)
        x = np.clip(x, 1, W - 2.001); y = np.clip(y, 1, H - 2.001)
        dx = np.zeros(n); dy = np.zeros(n)
        speed = np.ones(n); water = np.ones(n); sed = np.zeros(n)
        alive = np.ones(n, bool)
        delta = np.zeros_like(b)
        for _ in range(life):
            hgt, gx, gy, x0, y0, fx, fy = _bilinear(b, x, y)
            dx = dx * inertia - gx * (1 - inertia)
            dy = dy * inertia - gy * (1 - inertia)
            ln = np.hypot(dx, dy)
            stuck = ln < 1e-9
            ang = rng.random(n) * 2 * np.pi
            dx = np.where(stuck, np.cos(ang), dx / np.maximum(ln, 1e-9))
            dy = np.where(stuck, np.sin(ang), dy / np.maximum(ln, 1e-9))
            nx, ny = x + dx, y + dy
            out = (nx < 1) | (nx >= W - 2) | (ny < 1) | (ny >= H - 2)
            nxc, nyc = np.clip(nx, 1, W - 2.001), np.clip(ny, 1, H - 2.001)
            nh = _bilinear(b, nxc, nyc)[0]
            dh = nh - hgt
            # into the sea or a lake: its load goes out to sea (not piled on the shore) and it stops
            wet = (nh < SEA / scale) | out
            cap = np.maximum(-dh, min_slope) * speed * water * capacity
            amt = np.where((sed > cap) | (dh > 0),
                           np.where(dh > 0, np.minimum(dh, sed), (sed - cap) * k_deposit),   # deposit
                           -np.minimum((cap - sed) * k_erode, np.maximum(-dh, 0)))          # erode (negative)
            amt = np.where(wet, 0.0, amt)
            amt = amt * alive
            sed = sed - amt
            _splat(delta, x0, y0, fx, fy, amt)
            _splat(flow, x0, y0, fx, fy, water * speed * alive)
            _splat(depo, x0, y0, fx, fy, np.maximum(amt, 0))
            speed = np.sqrt(np.maximum(speed * speed + (-dh) * gravity, 0.0))
            water = water * (1 - evaporate)
            alive &= ~wet
            x, y = nxc, nyc
            if not alive.any():
                break
        # the brush: spread each batch's change a little, so erosion carves channels, not one-cell pits
        delta = np.clip(ndimage.gaussian_filter(delta, brush), -lim, lim)
        b = b + delta * landf
        b = np.where(land, np.maximum(b, floor), b)
    # keep the broad heights: what the water took away, averaged over ~15 miles, goes back, so the valleys are cut
    # into the mountains instead of the whole range sinking (and mountain locations stay mountains)
    dep = ndimage.gaussian_filter(depo, 0.8) * scale * land
    dep = np.clip(dep / max(np.percentile(dep[land], 97), 1e-6), 0, 1)  # 1 = the top 3% of deposits
    if keep_broad:
        lost = ndimage.gaussian_filter((b0 - b) * landf, keep_broad) / np.maximum(ndimage.gaussian_filter(landf, keep_broad), 1e-3)
        b = np.where(land, np.maximum(b + np.maximum(lost, 0), floor), b)
    out = np.where(land, b * scale, h.astype(np.float64)).astype(np.float32)
    fl = np.log1p(flow / max(np.percentile(flow[land], 50), 1e-6))
    fl = fl / max(np.percentile(fl[land], 99.5), 1e-6)
    return out, (np.clip(fl, 0, 1) * land).astype(np.float32), dep.astype(np.float32)
