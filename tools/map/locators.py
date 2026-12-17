# Copied from Ages of Middle Earth (tools/map_generator/v2/locators.py) on 2026-12-08; it only reads the map files.
"""Map-object locators (city, unit_stack, combat, vfx, dock, volcano) for every location.
Usage: locators.py OUT_DIR (needs OUT_DIR/in_game/map_data from build_map.py)"""
import numpy as np, os, re, sys
from PIL import Image
from scipy import ndimage
Image.MAX_IMAGE_PIXELS = None
OUT = sys.argv[1]
MD = os.path.join(OUT, "in_game", "map_data")
OBJ = os.path.join(OUT, "in_game", "gfx", "map", "map_objects")
os.makedirs(OBJ, exist_ok=True)
a = np.asarray(Image.open(f"{MD}/locations.png").convert("RGB"))
H, W, _ = a.shape
packed = (a[..., 0].astype(np.uint32) << 16) | (a[..., 1].astype(np.uint32) << 8) | a[..., 2]
del a
keys, cols = [], []
for line in open(f"{MD}/named_locations/00_default.txt", encoding="utf-8-sig"):
    m = re.match(r"\s*([a-z0-9_]+)\s*=\s*([0-9a-fA-F]{6})", line)
    if m: keys.append(m.group(1)); cols.append(int(m.group(2), 16))
cols = np.array(cols, np.uint32); order = np.argsort(cols); sc = cols[order]
idx = np.searchsorted(sc, packed); idx[idx >= len(sc)] = 0
ok = sc[idx] == packed
assert ok.all(), (~ok).sum()
lab = (order[idx] + 1).astype(np.int32)   # 1..N
del packed, idx, ok
N = len(keys)
# interior distance (capped) computed in blocks
edge = np.zeros((H, W), bool)
edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]; edge[:, :-1] |= lab[:, 1:] != lab[:, :-1]
edge[1:, :] |= lab[1:, :] != lab[:-1, :]; edge[:-1, :] |= lab[1:, :] != lab[:-1, :]
edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
dist = np.zeros((H, W), np.float32)
B, Mg = 2048, 128
for y0 in range(0, H, B):
    for x0 in range(0, W, B):
        ya, yb, xa, xb = max(0, y0 - Mg), min(H, y0 + B + Mg), max(0, x0 - Mg), min(W, x0 + B + Mg)
        d = ndimage.distance_transform_edt(~edge[ya:yb, xa:xb]).astype(np.float32)
        dist[y0:min(H, y0 + B), x0:min(W, x0 + B)] = np.minimum(d[y0 - ya:y0 - ya + B, x0 - xa:x0 - xa + B], Mg)
del edge
ids = np.arange(1, N + 1)
city = ndimage.maximum_position(dist, lab, ids)
# second point for units: penalise distance to city point
pos = {}
for k, (cy, cx) in zip(keys, city):
    pos[k] = (cy, cx)
# (2026-11-30) canon city positions (city_positions.json, miles): a city placed where the books put it instead of at
# its location's deepest point (Minas Tirith against Mindolluin). Kept only if the point lies inside its own location.
_cp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "city_positions.json")
if os.path.exists(_cp):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import json, geo
    kidx = {k: i + 1 for i, k in enumerate(keys)}
    for k, spec in json.load(open(_cp, encoding="utf-8")).items():
        if k.startswith("_") or k not in kidx:
            continue
        x, y = geo.mi_to_px(*spec["at"])
        x, y = int(x), int(y)
        if 0 <= x < W and 0 <= y < H and lab[y, x] == kidx[k]:
            pos[k] = (y, x)
            print(f"city position: {k} at E {spec['at'][0]}, N {spec['at'][1]}")
        else:
            print(f"city position: {k} at {spec['at']} is not inside its location - kept at its deepest point")
# city positions chosen in the region passes (regions/*_city_positions.json: key -> canvas [x, y]); kept only inside
# the location
import glob as _glob, json as _json
_kidx = {k: i + 1 for i, k in enumerate(keys)}
for _f in sorted(_glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "regions", "*_city_positions.json"))):
    for k, (x, y) in _json.load(open(_f, encoding="utf-8")).items():
        if k in _kidx and 0 <= x < W and 0 <= y < H and lab[y, x] == _kidx[k]:
            pos[k] = (y, x)
            print(f"city position: {k} at {x},{y}")
        else:
            print(f"city position: {k} at {x},{y} is not inside its location - kept at its deepest point")
unit = {}
for i, k in enumerate(keys):
    cy, cx = pos[k]
    r = 40
    ya, yb, xa, xb = max(0, cy - r), min(H, cy + r + 1), max(0, cx - r), min(W, cx + r + 1)
    sub = (lab[ya:yb, xa:xb] == i + 1)
    yy, xx = np.mgrid[ya:yb, xa:xb]
    dd = np.hypot(yy - cy, xx - cx)
    score = np.where(sub & (dist[ya:yb, xa:xb] >= 3), -np.abs(dd - 10) + 0.3 * np.minimum(dist[ya:yb, xa:xb], 8), -1e9)
    j = np.unravel_index(np.argmax(score), score.shape)
    unit[k] = (cy, cx) if score[j] < -1e8 else (int(yy[j]), int(xx[j]))
def wz(py): return H - py - 0.5
def block(name, layer, pts, rot=None):
    s = [f'game_object_locator={{\n\tname="{name}"\n\tclamp_to_water_level=no\n\trender_under_water=no\n\tgenerated_content=no\n'
         f'\tdisable_transform_packing=no\n\tdisable_instance_clearing=no\n\tlayer="{layer}"\n\tinstances={{\n']
    for k in sorted(pts):
        x, y, z = pts[k]
        q = rot or "-0.000000 -0.000000 -0.000000 1.000000"
        s.append(f"\t\t{{\n\t\t\tid={k}\n\t\t\tposition={{ {x:.6f} {y:.6f} {z:.6f} }}\n\t\t\trotation={{ {q} }}\n\t\t\tscale={{ 1.000000 1.000000 1.000000 }}\n\t\t}}\n")
    s.append("\t}\n}\n")
    open(f"{OBJ}/{FN[name]}", "w", encoding="utf-8", newline="\n").write("﻿" + "".join(s))
FN = dict(city="generated_locators_city.txt", vfx="generated_locators_vfx.txt", combat="generated_map_object_locators_combat.txt",
          unit_stack="generated_map_object_locators_unit_stack.txt", dock="generated_map_object_locators_dock.txt",
          volcano_eruption="generated_map_object_locators_volcano_eruption.txt")
C = {k: (pos[k][1] + 0.5, 0.0, wz(pos[k][0])) for k in keys}
U = {k: (unit[k][1] + 0.5, 0.0, wz(unit[k][0])) for k in keys}
block("city", "", C); block("vfx", "vfx_layer", C)
block("unit_stack", "unit_layer", U); block("combat", "unit_layer", U)
D = {}
for line in open(f"{MD}/ports.csv").read().splitlines()[1:]:
    p = line.split(";")
    D[p[0]] = (float(p[2]) + 0.5, 0.0, float(p[3]) + 0.5)
block("dock", "ports_layer", D)
block("volcano_eruption", "vfx_layer", {})
mind = min(float(dist[pos[k]]) for k in keys)
thin = sorted((float(dist[pos[k]]), k) for k in keys)[:3]
print("thinnest:", thin)
print(N, "locations; docks", len(D), "; min interior dist", mind)
