"""Region pass 1, the Kingdom of the Dawn: land, goods, population, names and hierarchy for build_game.py.

  python tools/map/regions/dawn_rules.py        (after dawn_plan.py and dawn_relief.py)

Writes tools/map/regions/dawn_overrides.json, which build_game.py applies on top of its placeholders:
  locations: key -> {vegetation, raw_material, pop (population factor), name}
  hierarchy: sub-continent -> regions -> areas (location keys); build_game cuts the areas into provinces
  names:     extra localisation (areas, regions, sub-continent)
and Desktop/Kingdom of the Dawn/preview/kingdom_of_the_dawn_archipelago/names.txt for the user.
Names: old tongue (Akkadian/Sumerian sound: a, z, g, q, r, d, l; few u and s; never E-/Ur-, Giga, Gal, Anna) for
the land; English (dark) for the Holds, areas and waters. Deterministic.
"""
import hashlib, json, os
from collections import deque
import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(HERE, "..", "base")
OUTP = os.path.join(os.path.expanduser("~"), "Desktop", "Kingdom of the Dawn", "preview", "kingdom_of_the_dawn_archipelago")
J = json.load(open(os.path.join(B, "locations.json"), encoding="utf-8")); L = J["locations"]
lab = np.load(os.path.join(B, "labels.npz"))["lab"]
PLAN = json.load(open(os.path.join(HERE, "dawn_plan.json"), encoding="utf-8"))["parts"]
TOPO = json.load(open(os.path.join(B, "terrain_topo.json"), encoding="utf-8"))
TOWER = json.load(open(os.path.join(HERE, "dawn_relief.json")))["tower_box"]
byk = {l["key"]: l for l in L}
X0, Y0, X1, Y1 = 4000, 0, 5600, 1950
sub = lab[Y0:Y1, X0:X1]


def rnd(s):
    return np.random.default_rng(int(hashlib.md5(s.encode()).hexdigest()[:12], 16))


# ------------------------------------------------------------------ adjacency in the window
a = np.concatenate([sub[:, :-1].ravel(), sub[:-1].ravel()]); b = np.concatenate([sub[:, 1:].ravel(), sub[1:].ravel()])
m = a != b
pr, cnt = np.unique(np.stack([np.minimum(a[m], b[m]), np.maximum(a[m], b[m])], 1), axis=0, return_counts=True)
NB = {}
for (p, q), c in zip(pr, cnt):
    kp, kq = L[p - 1]["key"], L[q - 1]["key"]
    NB.setdefault(kp, {})[kq] = int(c); NB.setdefault(kq, {})[kp] = int(c)
kind = {l["key"]: l["kind"] for l in L}
coastal = {k for k in NB if any(kind[j] == "sea" for j in NB[k])}
HOLDS = ("Crown", "Middle", "Thumb", "Forefinger", "Ring", "Little", "Outer Isles")
own = [k for k, p in PLAN.items() if p in HOLDS and kind[k] in ("land", "volcanic", "mountains")]
lakes = [l["key"] for l in L if l["kind"] == "lake" and X0 + 300 <= l["cx"] <= X1 - 120 and 250 <= l["cy"] <= 1860
         and any(PLAN.get(j) in HOLDS for j in NB.get(l["key"], {}))]

# ------------------------------------------------------------------ names (old tongue)
ONS = ["z", "g", "q", "r", "d", "l", "b", "m", "n", "k", "t", "sh", "kh", "z", "g", "d", "l", "r"]
VOW = ["a"] * 7 + ["i"] * 3 + ["e"] * 2 + ["u"]
COD = ["r", "l", "g", "d", "z", "m", "n", "q", "r", "l"]
BAN = ("giga", "gal", "anna", "ur")
used = set()


def oldname(seed, syl=None):
    r = rnd("name" + seed)
    for _ in range(200):
        n_ = syl or int(r.choice([2, 2, 2, 3, 3]))
        s = ""
        if r.random() < 0.3:
            s = "a"
        for k in range(n_):
            s += r.choice(ONS) + (r.choice(VOW) if (k or s) else r.choice([v for v in VOW if v != "e"]))
            if r.random() < (0.75 if k == n_ - 1 else 0.3):
                s += r.choice(COD)
        if r.random() < 0.12 and len(s) <= 6:
            s2 = r.choice(ONS) + "a" + r.choice(COD) + r.choice(["a", "i"]) + r.choice(COD)
            s = s + "-" + s2
        low = s.replace("-", "")
        if any(x in low for x in BAN) or s.startswith(("e", "ur")) or (low.count("u") + low.count("s") - low.count("sh")) > 1:
            continue
        if not 4 <= len(low) <= 10 or s in used:
            continue
        if any(low[i] == low[i + 1] for i in range(len(low) - 1)):
            continue
        used.add(s)
        return "-".join(p.capitalize() for p in s.split("-"))
    raise RuntimeError(seed)


for liked in ("anzagar", "udzala", "zaqar", "adar", "azag", "lagamal", "mamit", "namtar"):
    used.add(liked)

# ------------------------------------------------------------------ the Hold seats and the Tower
cen = {k: (byk[k]["cx"], byk[k]["cy"]) for k in byk}
tower = min((k for k in own if PLAN[k] == "Crown"), key=lambda k: (cen[k][0] - TOWER[0]) ** 2 + (cen[k][1] - TOWER[1]) ** 2)
FINGER = {"Thumb": ("Lagamal", "No-Mercy", "the general"), "Forefinger": ("Namtar", "Doom", "the judge"),
          "Middle": ("Adar", "the Dread", "the champion"), "Ring": ("Mamit", "the Curse", "the queen"),
          "Little": ("Azag", "the Plague", "the spymaster")}
seat = {}
for h in FINGER:
    mem = [k for k in own if PLAN[k] == h]
    cx = np.average([cen[k][0] for k in mem], weights=[byk[k]["area"] for k in mem])
    cy = np.average([cen[k][1] for k in mem], weights=[byk[k]["area"] for k in mem])
    seat[h] = min(mem, key=lambda k: (cen[k][0] - cx) ** 2 + (cen[k][1] - cy) ** 2 - (400 if TOPO.get(k) != "mountains" else 0))

# ------------------------------------------------------------------ land, goods, population
OV = {}
for k in own:
    p, t = PLAN[k], TOPO.get(k, "hills")
    r = rnd("land" + k)
    quarry = p in ("Crown", "Middle")
    if t == "flatland":
        veg = "farmland"
        raw = r.choice(["wheat", "wheat", "legumes", "livestock"])
        pop = 0.75
    elif t == "mountains":
        veg = "sparse"
        raw = r.choice(["marble", "marble", "stone"] if quarry else ["stone", "iron", "stone"])
        pop = 0.3
    else:
        veg = r.choice(["sparse"] * 11 + ["grasslands"] * 7 + ([] if p == "Crown" else ["woods"] * 2))
        pool = (["marble"] * 3 if quarry else []) + ["stone"] * 3 + ["iron"] * 2 + ["wool"] * 4 + ["livestock"] * 3
        if k in coastal:
            pool += ["fish"] * 6 + ["salt"]
        raw = r.choice(pool)
        pop = 0.35
    OV[k] = {"vegetation": veg, "raw_material": raw, "pop": pop, "name": oldname(k)}
OV[tower].update(name="Anzagar-Udzala", pop=1.0, raw_material="marble", vegetation="sparse")
# Lashadga, beside the Tower: the capital's farmland (user, 2026-12-09: the Tower stays a mountain, "make the tile next
# to it flat farmland")
# the Tower's port on the east shore, the gentlest way down from the keep, facing Agarzal (user, 2026-12-09; it was
# under the north cliff and the village climbed the cliff towards it)
OV["kotd_01041"]["port"] = [10209, 1321]
OV["kotd_01222"].update(name="Agarzal", topography="flatland", vegetation="farmland", raw_material="wheat",
                        rank="city", town_setup="greek_city_port")       # a city (user, 2026-12-09)   # "the Field of Daybreak"
for h, (nm, *_) in FINGER.items():
    OV[seat[h]].update(name=nm, pop=max(OV[seat[h]]["pop"], 0.6))
# the old cities of the main chain (user, 2026-12-09: 25 towns and 4 cities; regions/dawn_cities.py places them)
_C = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dawn_cities.json"), encoding="utf-8"))
for k in _C["cities"]:
    if "rank" not in OV[k]:
        OV[k].update(rank="city", town_setup="greek_city_port" if k in coastal else "german_city")   # vanilla has no inland Greek city
for k in _C["towns"]:
    if k != tower and "rank" not in OV[k]:
        OV[k].update(rank="town", town_setup="greek_town_port" if k in coastal else "greek_town")
for k in lakes:
    OV[k] = {"name": oldname(k, 2) + " Mere"}
# the Dead Shore: emptied by the raids
for k, p in PLAN.items():
    if p == "Dead Shore":
        OV[k] = {"pop": 0.25}
# the waters in the frame
for l in L:
    k = l["key"]
    if l["kind"] != "sea" or not (4300 <= l["cx"] <= 5480 and 80 <= l["cy"] <= 1860):
        continue
    nm = oldname(k, 2)
    if PLAN.get(k) == "Drowned Lands":
        OV[k] = {"name": f"Sunken {nm}"}
    elif any(kind[j] != "sea" for j in NB.get(k, {})):
        OV[k] = {"name": f"{nm} Sound"}
    else:
        OV[k] = {"name": f"{nm} Deep"}


# ------------------------------------------------------------------ hierarchy: the Holds as areas
def split(keys, seeds):
    """grow areas from seed points over shared borders (connected; islets join the nearest seed's area)"""
    S = set(keys)
    st = {}
    for name, (x, y) in seeds.items():
        s = min(keys, key=lambda k: (cen[k][0] - x) ** 2 + (cen[k][1] - y) ** 2)
        st[s] = name
    own_ = dict(st); dq = deque(st)
    while dq:
        i = dq.popleft()
        for j in sorted(NB.get(i, {}), key=lambda j: -NB[i][j]):
            if j in S and j not in own_:
                own_[j] = own_[i]; dq.append(j)
    for k in keys:
        if k not in own_:
            own_[k] = min(seeds, key=lambda n: (cen[k][0] - seeds[n][0]) ** 2 + (cen[k][1] - seeds[n][1]) ** 2)
    out = {n: [] for n in seeds}
    for k, n in own_.items():
        out[n].append(k)
    return out


def part(p):
    return [k for k in own if PLAN[k] == p]


AREAS = {}
AREAS.update(split(part("Crown"), {"The Tombspire Coast": (5335, 740), "The Pale Fields": (5200, 730),
                                    "The Bone Heights": (5270, 600)}))
AREAS.update(split(part("Thumb"), {"Hold of No-Mercy": (4940, 690), "The Spear Isles": (5010, 820)}))
AREAS.update(split(part("Middle"), {"Hold of the Dread": (5150, 700), "The Black Armouries": (5110, 830)}))
AREAS["Hold of Doom"] = part("Forefinger")
AREAS["Hold of the Curse"] = part("Ring")
AREAS["Hold of the Plague"] = part("Little")
AREAS.update(split(part("Outer Isles"), {"The Grey Sails": (5000, 1300), "The Slaver Isles": (4650, 1700)}))
# lakes go with the area they touch most
for k in lakes:
    best = max((j for j in NB[k] if any(j in v for v in AREAS.values())), key=lambda j: NB[k][j])
    for v in AREAS.values():
        if best in v:
            v.append(k); break
REGIONS = {"The Crown Isles": ["The Tombspire Coast", "The Pale Fields", "The Bone Heights"],
           "The Five Holds": ["Hold of No-Mercy", "The Spear Isles", "Hold of the Dread", "The Black Armouries",
                              "Hold of Doom", "Hold of the Curse", "Hold of the Plague"],
           "The Outer Isles": ["The Grey Sails", "The Slaver Isles"]}
SPARSE = {"Hold of Doom", "Hold of the Curse", "Hold of the Plague", "The Grey Sails", "The Slaver Isles"}
hier = {"sub_continent": "The Isles of the Dawn",
        "regions": [{"name": r, "areas": [{"name": a, "keys": sorted(AREAS[a]), "province_size": 4 if a in SPARSE else 6}
                                          for a in ars]} for r, ars in REGIONS.items()]}
# the Kingdom of the Dawn (user, 2026-12-09: one realm owning everything, "Black Background with golden sun", the
# radiant sun). Culture and religion are vanilla stand-ins until the kingdom has its own: Syriac (Aramaic, the nearest
# to the Akkadian names) and the Church of the East.
# name "the Dawn": the game adds the rank, so it reads "Kingdom of the Dawn" (user, 2026-12-09)
# the peoples (user, 2026-12-09; regions/dawn_peoples.py writes the culture files): 28,758 wraiths of the Udzalim and
# 578,842 humans (user, 2026-12-17; it was 192,942), for now all Dvorniki, the stewards (slaves and minorities come
# later). Pop sizes are thousands.
# The kingdom's three parts (user, 2026-12-17; the Holds stay as placeholder regions for now):
#   1. the southern islands, what is left of the sunken lands (Ring, Little, the Outer Isles): wraiths only, no living
#      people;
#   2. the main island (Crown, Middle, Thumb and their islets): the living, and most of the wraiths;
#   3. the northern islands (Forefinger): the living, and some wraiths.
_land = set(own) | set(lakes)
MAINLAND, _stack = {tower}, [tower]                      # the main island: what is joined to the Tower by land
while _stack:
    for _j in NB.get(_stack.pop(), {}):
        if _j in _land and _j not in MAINLAND:
            MAINLAND.add(_j); _stack.append(_j)
SOUTH = sorted(k for k in own if PLAN[k] in ("Ring", "Little", "Outer Isles") and k not in MAINLAND)
NORTH = sorted(k for k in own if PLAN[k] == "Forefinger")
for k in SOUTH:
    OV[k]["pop"] = 0.0                                   # no living people: build_game.py writes only their wraiths
WRAITHS = 28758                                          # never more, never fewer (regions/dawn_peoples.py keeps it)
W_SOUTH, W_NORTH, W_TOWER = 7190, 2875, 7190             # 25%, 10%, 25%; the other 40% in Agarzal: 65% on the main island


def _spread(keys, total):
    """total wraiths over the locations by area, in whole persons, summing to total exactly"""
    ar = [byk[k]["area"] for k in keys]
    q = [int(total * x / sum(ar)) for x in ar]
    for i in sorted(range(len(keys)), key=lambda i: q[i] - total * ar[i] / sum(ar))[:total - sum(q)]:
        q[i] += 1
    return dict(zip(keys, q))


_wr = {**_spread(SOUTH, W_SOUTH), **_spread(NORTH, W_NORTH)}
_wr[tower] = _wr.get(tower, 0) + W_TOWER
_wr["kotd_01222"] = _wr.get("kotd_01222", 0) + WRAITHS - sum(_wr.values())      # Agarzal, the farmland by the Tower
assert sum(_wr.values()) == WRAITHS and min(_wr.values()) > 0
for k, _n in _wr.items():
    OV[k]["extra_pops"] = [("kotd_wraiths", _n / 1000, "udzalim", "nestorianism")]
COUNTRIES = {"DWN": {"name": "the Dawn", "adj": "Dawn", "culture": "udzalim", "religion": "nestorianism",
                     "accepted": ["dvorniki"],
                     "population": {"total": 578.842, "culture": "dvorniki", "religion": "nestorianism",
                                    "town_burghers": 0.25},
                     "color": [240, 215, 140], "capital": tower, "keys": sorted(own), "rank": "rank_kingdom",
                     "town_setup": "greek_town",
                     "coa": {"pattern": "pattern_solid.dds", "color1": "black", "color2": "yellow",
                             "emblem": "ce_sun_radiant_simple.dds", "scale": 0.8}}}
# straits for armies (user, 2026-12-09, drawn on changes/Straits.png): from, to, through (sea zone), box x0, y0, x1, y1
# (the two shores). 9 is across the narrow mouth of the bay south of the Tower (both shores on the great island).
STRAITS = [("kotd_00294", "kotd_00296", "kotd_15917", 5002, 352, 5002, 345),
           ("kotd_00405", "kotd_00406", "kotd_15984", 4960, 387, 4964, 391),
           ("kotd_00407", "kotd_00295", "kotd_15985", 5009, 398, 5011, 391),
           ("kotd_00408", "kotd_00409", "kotd_15985", 5058, 436, 5065, 436),
           ("kotd_00690", "kotd_00559", "kotd_16025", 5160, 498, 5166, 488),
           ("kotd_00833", "kotd_00986", "kotd_16104", 5045, 636, 5045, 643),
           ("kotd_01394", "kotd_01395", "kotd_16230", 4941, 777, 4947, 775),
           ("kotd_01427", "kotd_01429", "kotd_16234", 5242, 786, 5246, 781),
           ("kotd_01219", "kotd_01218", "kotd_16236", 5357, 746, 5354, 750),
           ("kotd_01431", "kotd_01696", "kotd_16285", 5286, 818, 5281, 822),
           ("kotd_01694", "kotd_01693", "kotd_16284", 5216, 872, 5215, 880),
           ("kotd_00407", "kotd_00408", "kotd_15985", 5016, 412, 5028, 417)]     # 12: added by the user on preview 02
json.dump({"locations": OV, "hierarchy": [hier], "countries": COUNTRIES, "straits": STRAITS}, open(os.path.join(HERE, "dawn_overrides.json"), "w", encoding="utf-8"),
          indent=0, ensure_ascii=False)

# ------------------------------------------------------------------ the list for the user
lines = ["Kingdom of the Dawn - draft names (tell me what to change)", "",
         "Old names are in the ancient tongue (meaning lost); common names are English.", "",
         "THE KINGDOM", f"  Anzagar-Udzala (the Tower of the Dawn, the Tombspire) - the capital, location {tower}", "",
         "THE FIVE FINGERS AND THEIR SEATS (old name of the Finger = name of the Hold's fortress-city)"]
for h, (nm, common, role) in FINGER.items():
    lines.append(f"  {h:<10} {role:<14} {nm} ({common}) - seat at {seat[h]}")
lines += ["", "GAME HIERARCHY: sub-continent 'The Isles of the Dawn'"]
for r, ars in REGIONS.items():
    lines.append(f"  region {r}")
    for a_ in ars:
        lines.append(f"    area {a_}: {sum(1 for k in AREAS[a_] if kind[k] != 'lake')} locations")
lines += ["", "WATERS", "  The Drowned Lands: sea zones named 'Sunken <old name>' (the drowned towns beneath)",
          "  Other sea zones round the isles: '<old name> Sound' by the coasts, '<old name> Deep' in open water",
          "  Lakes: '<old name> Mere'", "", "ALL LAND LOCATIONS (key: name - topography, vegetation, good)"]
for a_ in [x for ars in REGIONS.values() for x in ars]:
    lines.append(f"  -- {a_}")
    for k in sorted(AREAS[a_]):
        o = OV[k]
        lines.append(f"     {k}: {o['name']}" + (f" - {o.get('topography', TOPO.get(k))}, {o['vegetation']}, {o['raw_material']}" if "vegetation" in o else ""))
open(os.path.join(OUTP, "names.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
c = {}
for k in own:
    c[OV[k]["raw_material"]] = c.get(OV[k]["raw_material"], 0) + 1
print("tower", tower, "seats", seat, "| areas", {a_: len(v) for a_, v in AREAS.items()}, "| goods", c)
