"""Compare the generated map with vanilla Europe on the same measures.

Usage: python scan.py <world dir>
Vanilla Europe = vanilla locations whose centre lies in x 7000-9700, y 1050-2650 on vanilla's map (Lisbon to Moscow,
Sicily to Lapland; North Africa and Anatolia left out).
"""
import json, os, re, sys
import numpy as np
from PIL import Image
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__))
WORLD = sys.argv[1]
G = "C:/Program Files (x86)/Steam/steamapps/common/Europa Universalis V/game/in_game/map_data"
FOUR = ndimage.generate_binary_structure(2, 1)


def measures(lab, kind_of, inside):
    """lab: int labels (0 = none); kind_of: array kind per label ('land','sea','lake','imp','waste'); inside: bool per label"""
    N = len(kind_of) - 1
    area = np.bincount(lab.ravel(), minlength=N + 1)
    perim = np.zeros(N + 1, np.int64)
    pairs = []
    for a, b in ((lab[:, :-1], lab[:, 1:]), (lab[:-1], lab[1:])):
        d = a != b
        aa, bb = a[d].astype(np.int64), b[d].astype(np.int64)
        perim += np.bincount(aa, minlength=N + 1) + np.bincount(bb, minlength=N + 1)
        lo, hi = np.minimum(aa, bb), np.maximum(aa, bb)
        pairs.append(np.unique(lo * 1000000 + hi))
    pairs = np.unique(np.concatenate(pairs)); pa, pb = pairs // 1000000, pairs % 1000000
    keep = (pa > 0) & (pb > 0); pa, pb = pa[keep], pb[keep]
    nbc = np.bincount(np.r_[pa, pb], minlength=N + 1)
    kind = np.array(kind_of)
    sea_nb = np.zeros(N + 1, bool)
    s = kind[pb] == "sea"; sea_nb[pa[s]] = True
    s = kind[pa] == "sea"; sea_nb[pb[s]] = True
    land_nb = np.zeros(N + 1, np.int64)
    s = np.isin(kind[pb], ["land"]); np.add.at(land_nb, pa[s], 1)
    s = np.isin(kind[pa], ["land"]); np.add.at(land_nb, pb[s], 1)
    L = inside & (kind == "land") & (area > 0)
    S = inside & (kind == "sea") & (area > 0)
    comp = perim / (2 * np.sqrt(np.pi * np.maximum(area, 1)))              # 1.0 = a circle; pixel edges inflate it
    # islands: land pieces (ownable land + wasteland + impassable) and how many land locations each holds
    landish = np.isin(kind, ["land", "imp", "waste"])[lab] & (lab > 0)
    il, ni = ndimage.label(landish, FOUR)
    # biggest piece = the mainland
    isz = np.bincount(il.ravel()); isz[0] = 0
    main = np.argsort(isz)[::-1][:3]
    # each land location -> its piece
    loc_piece = np.zeros(N + 1, np.int64)
    ys, xs = np.nonzero(landish)
    loc_piece[lab[ys, xs]] = il[ys, xs]
    isle_locs = L & ~np.isin(loc_piece, main)
    per_isle = np.bincount(loc_piece[isle_locs])
    per_isle = per_isle[per_isle > 0]
    la = area[L]
    tot_land = area[inside & np.isin(kind, ["land", "imp", "waste"])].sum()
    return dict(
        land_n=int(L.sum()), land_med=float(np.median(la)), land_q=(float(np.percentile(la, 25)), float(np.percentile(la, 75))),
        nb_med=float(np.median(nbc[L])), land_nb_med=float(np.median(land_nb[L])),
        coastal=float(sea_nb[L].mean()), compact=float(np.median(comp[L])),
        sea_n=int(S.sum()), sea_med=float(np.median(area[S])) if S.any() else 0, sea_per_100_land=float(S.sum() / L.sum() * 100),
        lakes_per_1000=float((inside & (kind == "lake") & (area > 0)).sum() / L.sum() * 1000),
        imp_share=float(area[inside & (kind == "imp")].sum() / tot_land), waste_share=float(area[inside & (kind == "waste")].sum() / tot_land),
        isle_share=float(isle_locs.sum() / L.sum()), isles=int(len(per_isle)),
        isle_locs_med=float(np.median(per_isle)) if len(per_isle) else 0, isle_locs_max=int(per_isle.max()) if len(per_isle) else 0)


# ---------------- vanilla Europe
names, cols = [], []
for line in open(os.path.join(G, "named_locations", "00_default.txt"), encoding="utf-8-sig"):
    m = re.match(r"\s*([A-Za-z0-9_\-']+)\s*=\s*([0-9a-fA-F]{1,6})\b", line)
    if m:
        names.append(m.group(1)); cols.append(int(m.group(2), 16))
cols = np.array(cols, np.int64); order = np.argsort(cols); cs = cols[order]
dm = open(os.path.join(G, "default.map"), encoding="utf-8-sig").read()
def block(key):
    t = re.sub(r"#[^\n]*", "", re.search(key + r"\s*=\s*\{(.*?)\}", dm, re.S).group(1)); return set(t.split())
SEA, LAKE, IMP, NON = block("sea_zones"), block("lakes"), block("impassable_mountains"), block("non_ownable")
X0, X1, Y0, Y1 = 7000, 9700, 1050, 2650
PAD = 400
im = np.array(Image.open(os.path.join(G, "locations.png")).convert("RGB"))[Y0 - PAD:Y1 + PAD, X0 - PAD:X1 + PAD]
pk = (im[..., 0].astype(np.int64) << 16) | (im[..., 1].astype(np.int64) << 8) | im[..., 2]
del im
p = np.clip(np.searchsorted(cs, pk), 0, len(cs) - 1)
vlab = np.where(cs[p] == pk, order[p] + 1, 0).astype(np.int32)
del pk, p
kind_v = ["none"] + ["sea" if n in SEA else "lake" if n in LAKE else "imp" if n in IMP else "waste" if n in NON else "land" for n in names]
NV = len(names)
a = np.bincount(vlab.ravel(), minlength=NV + 1)
cy = np.bincount(vlab.ravel(), np.repeat(np.arange(vlab.shape[0], dtype=float), vlab.shape[1]), minlength=NV + 1) / np.maximum(a, 1) + Y0 - PAD
cx = np.bincount(vlab.ravel(), np.tile(np.arange(vlab.shape[1], dtype=float), vlab.shape[0]), minlength=NV + 1) / np.maximum(a, 1) + X0 - PAD
inside_v = (cx > X0) & (cx < X1) & (cy > Y0) & (cy < Y1)
V = measures(vlab, kind_v, inside_v)
del vlab

# ---------------- ours
J = json.load(open(os.path.join(WORLD, "locations.json"), encoding="utf-8"))
lab = np.load(os.path.join(WORLD, "labels.npz"))["lab"]
KM = {"land": "land", "volcanic": "land", "mountains": "land", "wasteland": "waste", "impassable forest": "imp",
      "impassable ridge": "imp", "edge wall": "imp", "lake": "lake", "sea": "sea"}
kind_o = ["none"] + [KM[l["kind"]] for l in J["locations"]]
inside_o = np.ones(len(kind_o), bool); inside_o[0] = False
for i, l in enumerate(J["locations"], 1):
    if l["kind"] == "edge wall":
        inside_o[i] = False
O = measures(lab, kind_o, inside_o)

rows = [("ownable land locations", "land_n", "{:,.0f}"), ("land location size, median (sq mi)", "land_med", "{:,.0f}"),
        ("  middle half of sizes", "land_q", "{:,.0f}-{:,.0f}"), ("neighbours per land location (median)", "nb_med", "{:.0f}"),
        ("  of which land neighbours", "land_nb_med", "{:.0f}"), ("land locations on the coast", "coastal", "{:.0%}"),
        ("location shape (1 = round; higher = more ragged)", "compact", "{:.2f}"), ("sea zones", "sea_n", "{:,.0f}"),
        ("sea zone size, median (sq mi)", "sea_med", "{:,.0f}"), ("sea zones per 100 land locations", "sea_per_100_land", "{:.1f}"),
        ("lakes per 1,000 land locations", "lakes_per_1000", "{:.1f}"), ("impassable share of the land", "imp_share", "{:.1%}"),
        ("wasteland share of the land", "waste_share", "{:.1%}"), ("land locations on islands", "isle_share", "{:.1%}"),
        ("islands holding land locations", "isles", "{:,.0f}"), ("locations per island (median)", "isle_locs_med", "{:.0f}"),
        ("locations on the biggest island", "isle_locs_max", "{:,.0f}")]
print(f"{'':52s}{'vanilla Europe':>18s}{'Kingdom of the Dawn':>22s}")
for name, k, f in rows:
    fv = f.format(*V[k]) if isinstance(V[k], tuple) else f.format(V[k])
    fo = f.format(*O[k]) if isinstance(O[k], tuple) else f.format(O[k])
    print(f"{name:52s}{fv:>18s}{fo:>22s}")
json.dump(dict(vanilla_europe=V, kotd=O), open(os.path.join(WORLD, "scan.json"), "w"), indent=1)
