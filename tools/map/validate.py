# Copied from Ages of Middle Earth (tools/map_generator/v2/validate.py) on 2026-12-08.
"""Consistency checks on a built OUT_DIR: every coloured location is defined exactly once in the
hierarchy, has a template + localisation, ports/sea zones reference real keys, colours unique.
Usage: validate.py OUT_DIR"""
import re, sys, os
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
O = sys.argv[1]; md = os.path.join(O, "in_game", "map_data")
txt = lambda p: open(os.path.join(md, p), encoding="utf-8-sig").read()
named = dict(re.findall(r"^([a-z0-9_]+) = ([0-9a-f]{6})$", txt("named_locations/00_default.txt"), re.M))
defs = re.findall(r"_province = \{ ([^}]*) \}", txt("definitions.txt"))
members = [k for d in defs for k in d.split()]
tpl = set(re.findall(r"^([a-z0-9_]+) = \{", txt("location_templates.txt"), re.M))
loc = set(re.findall(r"^ ([a-z0-9_]+):", open(os.path.join(O, "main_menu/localization/english/kotd_location_names_l_english.yml"), encoding="utf-8-sig").read(), re.M))
errs = []
if len(members) != len(set(members)): errs.append("location in several provinces")
for name, s in (("definitions", set(members)), ("templates", tpl), ("localisation", loc)):
    if set(named) - s: errs.append(f"{len(set(named) - s)} named locations missing from {name}: {sorted(set(named) - s)[:5]}")
    if s - set(named): errs.append(f"{len(s - set(named))} {name} entries without colour: {sorted(s - set(named))[:5]}")
if len(set(named.values())) != len(named): errs.append("duplicate colours")
a = np.array(Image.open(os.path.join(md, "locations.png")).convert("RGB")).reshape(-1, 3)
packed = np.unique((a[:, 0].astype(np.uint32) << 16) | (a[:, 1].astype(np.uint32) << 8) | a[:, 2])
cols = {int(v, 16) for v in named.values()}
if set(packed.tolist()) - cols: errs.append(f"{len(set(packed.tolist()) - cols)} colours in locations.png without a key")
if cols - set(packed.tolist()): errs.append(f"{len(cols - set(packed.tolist()))} keys whose colour is absent from locations.png")
for line in txt("ports.csv").splitlines()[1:]:
    l_, s_ = line.split(";")[:2]
    if l_ not in named or s_ not in named: errs.append("bad port " + line)
print("OK" if not errs else "\n".join(errs), f"({len(named)} locations)")
sys.exit(1 if errs else 0)
