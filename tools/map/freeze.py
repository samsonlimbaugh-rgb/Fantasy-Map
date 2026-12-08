"""Freeze the generated map as the permanent base (run once; user approved the preview on 2026-12-08).

Usage: python freeze.py      (world/ -> base/; refuses if base/ already exists)

Each location gets its permanent key kotd_NNNNN. Numbering: ownable land first, then wasteland, impassable, lakes and
sea; within each group in reading order (bands of 64 mi from north to south, west to east inside a band). In base/,
the label value of a location is its key number (labels.npz: 0 = outside the box).
After this, the whole-map generator (gen.py) is retired: region passes edit base/ and only touch their region.
"""
import json, os, shutil, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC, DST = os.path.join(HERE, "world"), os.path.join(HERE, "base")
if os.path.exists(DST):
    sys.exit("base/ already exists: the map is frozen. Edit it with region passes instead.")
J = json.load(open(os.path.join(SRC, "locations.json"), encoding="utf-8"))
lab = np.load(os.path.join(SRC, "labels.npz"))["lab"]
GROUP = {"land": 0, "volcanic": 0, "mountains": 0, "wasteland": 1, "impassable forest": 2, "impassable ridge": 2,
         "edge wall": 2, "lake": 3, "sea": 4}
L = J["locations"]
order = sorted(L, key=lambda l: (GROUP[l["kind"]], int(l["cy"] // 64), l["cx"]))
remap = np.zeros(len(L) + 1, np.int32)
for n, l in enumerate(order, 1):
    remap[l["id"]] = n
    l["key"] = f"kotd_{n:05d}"
    l["id"] = n
assert len(set(l["key"] for l in order)) == len(order)
os.makedirs(DST)
np.savez_compressed(os.path.join(DST, "labels.npz"), lab=remap[lab])
J["locations"] = order
J["frozen"] = "2026-12-08"
json.dump(J, open(os.path.join(DST, "locations.json"), "w", encoding="utf-8"), indent=0)
for f in ("ground.npz", "scan.json"):
    shutil.copy2(os.path.join(SRC, f), os.path.join(DST, f))
counts = {}
for l in order:
    counts[l["kind"]] = counts.get(l["kind"], 0) + 1
print("frozen", len(order), "locations into base/:", counts)
print("first land", order[0]["key"], "| first sea", next(l["key"] for l in order if l["kind"] == "sea"), "| last", order[-1]["key"])
