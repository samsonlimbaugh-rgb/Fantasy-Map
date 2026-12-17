"""The kingdoms of the shared lore document ("Project Fantasy", Google Docs) that the map marks, plus the three the user
placed by hand (user, 2026-12-17: "add all the kingdoms mentioned, using the maps as a guide", "only add what you are
certain off", "add these for now, we will do more later"). Second pass the same day (user: "make sure the borders are
almost identical to the drawn map. No unowned locations inside borders and make sure the names match"): the seven
fleur-de-lis kingdoms are made here too, under the document's realm names, and mountains inside a border are owned.

  python tools/map/regions/doc_kingdoms.py --preview   (picture only)
  python tools/map/regions/doc_kingdoms.py             (writes regions/doc_overrides.json)

How a location finds its kingdom:
1. The picture (source/image0.jpg) is cut into the pieces its thin black lines enclose; a kingdom is one or more
   pieces, each named here by a point inside it (picture px). A location whose centre lies in a piece (or within 10
   px of it) belongs to that piece.
2. A location whose centre lies on a line, a symbol or a mountain goes to the nearest piece (within 40 px), unless it
   stands in one of the two great forests: the drawn borders cannot be seen under the trees.
3. In the forests the fleur-de-lis kingdoms keep what fleur_kingdoms.py gave them on 2026-12-09
   (regions/fleur_2026-12-09.json, a frozen copy; fleur_overrides.json is emptied and fleur_kingdoms.py retired).
4. What is still nobody's and is shut in by one kingdom (and the sea) goes to that kingdom; so does a whole empty
   piece that one kingdom surrounds on every side.
5. The user's marks on the built map (2026-12-17). Red lines of the first sheet (Desktop/Dawn/thumbnail.png): the
   peninsula south-east of Magnoria, the one south-east of Portavero, the rest of Glavarium's island and the island
   off Mehravan belong to those four (their second piece in the table below). The two lines of the second sheet
   (regions/doc_lines.json): the fleur-de-lis lands end at the black line and hold nothing beyond it; the red loop
   is the Forest People's border (the document's Forest People, tribal king Arnvald). The strip between the loop and
   Olystria / Gautheim is nobody's for now. (The first sheet's black forest line, doc_forest_edge.json, is superseded.)
6. Olystria (user, 2026-12-17: "those islands and the land between gautheim and frenchlands are a greek kingdom ...
   its southern border is the black line bordering the forest"; the document's Greek-flagged kingdom is Olystria):
   the piece between the two and every island of the bay. It takes nothing by rule 2, so it stops at the drawn line.
Ownable means what build_game.py calls ownable: land, mountains, volcanic. The Dawn (dawn_overrides.json) and
everything in the Dawn's plan (dawn_plan.json: the Dead Shore stays nobody's) are not touched.

Sure from the map's symbols: the seven fleur-de-lis kingdoms of Couravelle, Gautheim (every iron cross, the lone one
in the south-east too, as one kingdom), the nine laurel city-states of Aurelliano, the two fleur-de-lis colonies
(Marelesse on the southern coast, Tauravelle on the minotaur's island), the Dark Fortress (castle), the City of Sin
(slot machine), the Slav lands (eagles).
Placed by the user on the preview: Mehravan (the big land on the inner sea), the Polish Kingdom (between Gautheim and
the Slavs; the wheat-and-star land is Slavic), the Outlands (between the Slavs, Gautheim's east and Ultramaria).
NOT sure, to be settled by the user: which fleur-de-lis realm and which laurel carries which of the document's names
(it lists the names only), one Gautheim or one realm per cross, where the West Slavs end and the East Slavs begin,
whether the lands beside the Polish piece are Polish too. Everything else the document names has no certain place yet.
People: stand-ins from the peoples build_game.py already uses (the real cultures and religions are not made yet).
Colours: no red against green, no purple against blue (the user is colour-blind).
"""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
TM = os.path.join(HERE, "..")
OUT = os.path.join(os.path.expanduser("~"), "Desktop", "Kingdom of the Dawn", "preview", "doc_kingdoms")

# tag: name, adjective, pieces (a picture px inside each), capital (picture px of its symbol, a location key, or None =
# the middle of its first piece), colour, stand-in culture, town setup.   (was ...) = the draft name of 2026-12-09
G, T, P_, H = ("swabian", "german_town"), ("tuscan", "french_town"), ("greater_polish", "polish_town"), ("hungarian", "french_town")
FR = ("french", "french_town")
KINGDOMS = {
    "AUR": ("Cordevaux", "Cordevalian", [(490, 309), (457, 219)], "kotd_02206", (50, 80, 170), *FR),          # (was Aurennes)
    "BEL": ("Lumeria", "Lumerian", [(550, 352)], "kotd_05259", (215, 185, 115), *FR),                          # (was Belcaire)
    "COR": ("Ardevaux", "Ardevalian", [(541, 385)], "kotd_06118", (140, 195, 235), *FR),                       # (was Corvelle)
    "DOR": ("Alveraine", "Alverain", [(583, 364)], "kotd_05671", (230, 135, 40), *FR),                         # (was Doravelle)
    "EST": ("Ferracourt", "Ferracourtois", [(626, 404), (632, 443)], "kotd_06628", (115, 75, 40), *FR),        # (was Estremont)
    "FON": ("Ferrolais", "Ferrolais", [(579, 419)], "kotd_07016", (245, 228, 110), *FR),                       # (was Fontenay)
    "GAR": ("Montelais", "Montelais", [(603, 499)], "kotd_08335", (235, 235, 235), *FR),                       # (was Garrance)
    "GAU": ("Gautheim", "Gauthisch", [(776, 244), (822, 111), (871, 183), (647, 299), (810, 269), (1040, 586)], (741, 256), (90, 90, 96), *G),
    "FER": ("Ferrentia", "Ferrentian", [(802, 483)], (773, 493), (220, 180, 60), *T),
    "MGN": ("Magnoria", "Magnorian", [(717, 526), (763, 551)], (735, 518), (50, 80, 170), *T),
    "MTV": ("Montevallia", "Montevallian", [(824, 449)], (845, 450), (235, 235, 235), *T),
    "PTV": ("Portavero", "Portaveran", [(780, 517), (805, 552)], (799, 519), (230, 135, 40), *T),
    "INV": ("Invictoria", "Invictorian", [(831, 505)], (831, 517), (140, 195, 235), *T),
    "SOL": ("Solentia", "Solentian", [(891, 506)], (876, 510), (115, 75, 40), *T),
    "MRT": ("Martellium", "Martellian", [(863, 547)], (875, 535), (245, 228, 110), *T),
    "GLV": ("Glavarium", "Glavarian", [(747, 587), (707, 613)], (737, 598), (215, 185, 115), *T),
    "ULT": ("Ultramaria", "Ultramarian", [(1126, 601)], (1120, 556), (245, 228, 110), *T),
    "MAR": ("Marélesse", "Marélessois", [(772, 784)], (769, 757), (140, 195, 235), "french", "french_town"),
    "TAU": ("Tauravelle", "Tauravellois", [(665, 664)], (625, 637), (230, 135, 40), "french", "french_town"),
    "SLV": ("Slav Lands", "Slavic", [(1045, 245), (995, 288), (1020, 369), (934, 348), (972, 454)], (960, 436), (200, 200, 200), *P_),
    "POL": ("Polish Kingdom", "Polish", [(937, 228)], None, (245, 228, 110), *P_),
    "ZAF": ("Mehravan", "Zafarid", [(906, 632), (803, 649)], None, (235, 235, 235), *H),
    "DAR": ("Outlands", "Outlander", [(1090, 450), (1020, 525), (1002, 472)], None, (115, 75, 40), *H),
    "OLY": ("Olystria", "Olystrian", [(596, 273)], None, (140, 195, 235), "greek_culture", "greek_town"),   # + the island chain (6)
    "FOR": ("Forest People", "Forest", [], (728, 370), (70, 70, 70), *H),                # the red loop (5)
    "BLK": ("Dark Fortress", "Fortress", [(79, 253)], (40, 230), (25, 25, 25), *H),
    "SIN": ("City of Sin", "Sinner", [(266, 190), (311, 190), (312, 210)], (292, 193), (230, 135, 40), *H),
}

P = np.load(os.path.join(TM, "source", "parsed.npz"))
MI = float(P["mi_per_px"])
im = np.array(Image.open(os.path.join(TM, "source", "image0.jpg")).convert("RGB")).astype(np.int16)
r, g, b = im[..., 0], im[..., 1], im[..., 2]
plain = ((g > 150) & (g > r + 50) & (g > b + 50) | (r > 180) & (g > 180) & (b < 140)) & P["land"]   # plain green, desert
core = ndimage.binary_erosion(plain)                              # one px in, so the thin lines' soft edges still part
comp, _ = ndimage.label(core)
csz = np.bincount(comp.ravel()); csz[0] = 0
comp[csz[comp] < 60] = 0                                          # specks inside symbols and trees are not pieces
dist, (iy, ix) = ndimage.distance_transform_edt(comp == 0, return_indices=True)
nearest = comp[iy, ix]                                            # every picture px -> nearest piece
piece2tag = {}
for t, k in KINGDOMS.items():
    for x, y in k[2]:
        assert comp[y, x], f"{t}: the point {(x, y)} is not inside a piece"
        assert piece2tag.setdefault(int(comp[y, x]), t) == t, f"{t}: {(x, y)} lies in another kingdom's piece"

J = json.load(open(os.path.join(TM, "base", "locations.json"), encoding="utf-8"))
L = J["locations"]; BX, BY = J["box"][0], J["box"][1]
lab = np.load(os.path.join(TM, "base", "labels.npz"))["lab"]
X0 = 8400 - (930 + 0.5) * MI; Y0 = 1737 - (260 + 0.5) * MI              # as build_game.pic_to_canvas
taken = set(json.load(open(os.path.join(HERE, "dawn_plan.json"), encoding="utf-8"))["parts"])
for c in json.load(open(os.path.join(HERE, "dawn_overrides.json"), encoding="utf-8")).get("countries", {}).values():
    taken |= set(c["keys"])
names = list(KINGDOMS)
FLOOR = {k: names.index(t) + 1 for t, c in json.load(open(os.path.join(HERE, "fleur_2026-12-09.json"),
         encoding="utf-8"))["countries"].items() for k in c["keys"]}

# the two great forests (the central one and the western jungle): tree crowns, not the plain green
dark = (r < 70) & (g < 70) & (b < 70)
tree = P["land"] & ~plain & ~P["volcanic"] & ~dark & (g > r + 15) & (g > b + 15) & ~((g > 150) & (g > r + 50) & (g > b + 50))
fl, _ = ndimage.label(ndimage.binary_closing(ndimage.uniform_filter(tree.astype(np.float32), 17) > 0.22, iterations=4))
fsz = np.bincount(fl.ravel()); fsz[0] = 0
forest = np.isin(fl, np.argsort(-fsz)[:2])

OWNABLE = ("land", "mountains", "volcanic")                       # as build_game.py
tid = np.zeros(len(L) + 1, np.int16)                              # location id -> 1 + index of its kingdom
free = np.zeros(len(L) + 1, bool)                                 # nobody's yet, and not in a piece left empty on purpose
for l in L:
    if l["kind"] not in OWNABLE or l["key"] in taken:
        continue
    xi = int(round((l["cx"] + BX - X0) / MI - 0.5)); yi = int(round((l["cy"] + BY - Y0) / MI - 0.5))
    if not (0 <= xi < im.shape[1] and 0 <= yi < im.shape[0]):
        continue
    i, p, d = l["id"], int(nearest[yi, xi]), dist[yi, xi]
    if d <= 10:                                                   # 1: in a piece
        if p in piece2tag:
            tid[i] = names.index(piece2tag[p]) + 1
    elif not forest[yi, xi] and d <= 40 and p in piece2tag and piece2tag[p] != "OLY":   # 2: on a line, a symbol, a mountain
        # (not Olystria: its southern border is the drawn line along the forest, the mountains beyond are not its own)
        tid[i] = names.index(piece2tag[p]) + 1
    elif l["key"] in FLOOR:                                       # 3: the fleur-de-lis kingdoms' forest edge
        tid[i] = FLOOR[l["key"]]
    if not tid[i] and (d > 10 or p in piece2tag):
        free[i] = True

# 5: the user's two lines of 2026-12-17 (regions/doc_lines.json, picture px, traced from Desktop/Dawn/2ec58a57...png).
# "french_border" (black) runs from the coast at the Cordevaux-Olystria corner along the mountains to Ferracourt's tip
# and back west under Ferracourt; "forest_loop" (red) is the Forest People's border, a closed loop that takes over
# from there down Montelais's east side to the coast. Together they wall the fleur-de-lis lands off from the east:
# what the seven kingdoms held beyond the wall is nobody's ("their borders were too far"); the lines give them no new
# land. Inside the loop everything ownable is the Forest People's.
from PIL import ImageDraw
LINES = json.load(open(os.path.join(HERE, "doc_lines.json"), encoding="utf-8"))
BORDER = [tuple(p) for p in LINES["french_border"]]; LOOP = [tuple(p) for p in LINES["forest_loop"]]
BORDER.append(min(LOOP, key=lambda p: (p[0] - BORDER[-1][0]) ** 2 + (p[1] - BORDER[-1][1]) ** 2))   # joins the loop
BORDER.insert(0, (BORDER[0][0] + 2 * (BORDER[0][0] - BORDER[3][0]), BORDER[0][1] + 2 * (BORDER[0][1] - BORDER[3][1])))  # out to sea
wall = Image.new("L", (im.shape[1], im.shape[0]), 0)
_d = ImageDraw.Draw(wall)
_d.line(BORDER, fill=1, width=3); _d.line(LOOP + [LOOP[0]], fill=1, width=3)
wall = np.array(wall, bool)
inloop = Image.new("L", (im.shape[1], im.shape[0]), 0)
ImageDraw.Draw(inloop).polygon(LOOP, fill=1)
inloop = np.array(inloop, bool)
rl, _ = ndimage.label(P["land"] & ~wall)
french_side = rl == rl[309, 490]                                  # (490, 309): in Cordevaux
assert rl[309, 490] and not french_side[273, 596] and not french_side[370, 728], "the French border leaks"
barred = np.zeros(len(L) + 1, bool)
FOREST = names.index("FOR") + 1
for l in L:
    if l["kind"] not in OWNABLE or l["key"] in taken:
        continue
    xi = int(round((l["cx"] + BX - X0) / MI - 0.5)); yi = int(round((l["cy"] + BY - Y0) / MI - 0.5))
    if not (0 <= xi < im.shape[1] and 0 <= yi < im.shape[0]):
        continue
    i = l["id"]
    if wall[yi, xi]:                                              # its centre is on a line: stays as it is, or joins the forest
        if not tid[i] and inloop[yi, xi]:
            tid[i] = FOREST; free[i] = False
        continue
    if inloop[yi, xi] and not french_side[yi, xi]:
        tid[i] = FOREST; free[i] = False
    elif 0 < tid[i] <= 7 and not french_side[yi, xi]:             # 1..7: the fleur-de-lis kingdoms
        tid[i] = 0; barred[i] = True
    elif not tid[i] and not french_side[yi, xi] and 520 <= xi <= 760 and 280 <= yi <= 520:
        barred[i] = True                                          # the strip north of the forest: nobody's for now (user)
free &= ~barred

# 4: what is shut in by one kingdom
kinds = np.array(["none"] + [l["kind"] for l in L])
pairs = np.concatenate([np.stack([lab[:, 1:].ravel(), lab[:, :-1].ravel()], 1), np.stack([lab[1:].ravel(), lab[:-1].ravel()], 1)])
pairs = pairs[(pairs[:, 0] != pairs[:, 1]) & (pairs[:, 0] > 0) & (pairs[:, 1] > 0)]
pairs = np.unique(np.concatenate([pairs, pairs[:, ::-1]]), axis=0)
start = np.searchsorted(pairs[:, 0], np.arange(len(L) + 2))
nbrs = lambda i: pairs[start[i]:start[i + 1], 1]
ownable = np.isin(kinds, OWNABLE)
seen = np.zeros(len(L) + 1, bool)
for l in L:
    if not free[l["id"]] or seen[l["id"]]:
        continue
    comp_, stack, around, open_ = [], [l["id"]], set(), False     # a patch of free locations and what lies around it
    seen[l["id"]] = True
    while stack:
        i = stack.pop(); comp_.append(i)
        for j in nbrs(i):
            j = int(j)
            if free[j]:
                if not seen[j]:
                    seen[j] = True; stack.append(j)
            elif tid[j]:
                around.add(int(tid[j]))
            elif ownable[j] or kinds[j] == "wasteland":           # borders land that is nobody's: not shut in
                open_ = True

    if len(around) == 1 and not open_:
        tid[comp_] = around.pop()
    elif around and not open_:                                    # shut in between several: each to whom it touches most
        todo = set(comp_)
        while todo:
            best = max(todo, key=lambda i: np.bincount(tid[nbrs(i)], minlength=2)[1:].max())
            cnt = np.bincount(tid[nbrs(best)], minlength=2)
            tid[best] = cnt[1:].argmax() + 1; todo.discard(best)
# and a whole piece left empty that one kingdom surrounds on every side (no sea, no other land): it is inside its border
rest = ownable & (tid == 0)
rest[[kid_ for kid_ in (l["id"] for l in L if l["key"] in taken)]] = False
rest &= ~barred
seen[:] = False
for l in L:
    if not rest[l["id"]] or seen[l["id"]]:
        continue
    comp_, stack, around, open_ = [], [l["id"]], set(), False
    seen[l["id"]] = True
    while stack:
        i = stack.pop(); comp_.append(i)
        for j in nbrs(i):
            j = int(j)
            if rest[j]:
                if not seen[j]:
                    seen[j] = True; stack.append(j)
            elif tid[j]:
                around.add(int(tid[j]))
            elif kinds[j] in ("sea", "wasteland") or ownable[j]:
                open_ = True
    if len(around) == 1 and not open_:
        tid[comp_] = around.pop()
        print("shut-in piece of", len(comp_), "locations ->", names[tid[comp_[0]] - 1])

# 6: the island chain in the bay between the fleur-de-lis lands and Gautheim is Olystria's: every island there.
CHAIN = (470, 150, 690, 300)                                      # picture px: x0, y0, x1, y1
landlike = ~np.isin(kinds, ("sea", "lake", "none"))
seen[:] = False
for l in L:
    if not ownable[l["id"]] or l["key"] in taken or seen[l["id"]]:
        continue
    comp_, stack = [], [l["id"]]
    seen[l["id"]] = True
    while stack:                                                  # a stretch of land, whoever owns it
        i = stack.pop(); comp_.append(i)
        for j in nbrs(i):
            j = int(j)
            if landlike[j] and not seen[j]:
                seen[j] = True; stack.append(j)
    xs = [(L[i - 1]["cx"] + BX - X0) / MI - 0.5 for i in comp_]; ys = [(L[i - 1]["cy"] + BY - Y0) / MI - 0.5 for i in comp_]
    if CHAIN[0] <= min(xs) and max(xs) <= CHAIN[2] and CHAIN[1] <= min(ys) and max(ys) <= CHAIN[3]:
        tid[comp_] = names.index("OLY") + 1

own = {t: [l for l in L if tid[l["id"]] == k] for k, t in enumerate(names, 1)}


def capital(t):
    if isinstance(KINGDOMS[t][3], str):
        assert any(l["key"] == KINGDOMS[t][3] for l in own[t]), f"{t}: its capital is not its own"
        return KINGDOMS[t][3]
    x, y = KINGDOMS[t][3] or KINGDOMS[t][2][0]
    tx, ty = (x + 0.5) * MI + X0 - BX, (y + 0.5) * MI + Y0 - BY
    return min(own[t], key=lambda l: (l["cx"] - tx) ** 2 + (l["cy"] - ty) ** 2)["key"]


for t in names:
    print(f"{t} {KINGDOMS[t][0]:15s} {len(own[t]):4d} locations, capital {capital(t)}")

if "--preview" in sys.argv:                                       # black, blue, red, yellow only; read the numbers
    os.makedirs(OUT, exist_ok=True)
    S = 3
    sub = lab[::S, ::S]; tk = tid[sub]; kd = kinds[sub]
    img = np.full(sub.shape + (3,), 255, np.uint8)
    img[~np.isin(kd, ["sea", "lake", "none"])] = (205, 205, 205)
    fills = np.array([(0, 0, 0), (30, 100, 215), (250, 212, 40), (205, 45, 35), (25, 25, 25)], np.uint8)
    img[tk > 0] = fills[1 + (tk[tk > 0] - 1) % 4]
    t2 = np.where(~np.isin(kd, ["sea", "lake", "none"]), tk + 1, 0)
    e = np.zeros(sub.shape, bool); e[:, 1:] |= t2[:, 1:] != t2[:, :-1]; e[1:] |= t2[1:] != t2[:-1]
    img[ndimage.binary_dilation(e)] = (0, 0, 0)
    out = Image.fromarray(img); d = ImageDraw.Draw(out)
    F = ImageFont.truetype("arialbd.ttf", 20)
    for k, t in enumerate(names, 1):
        cl, n = ndimage.label(tk == k)
        for j in range(1, n + 1):
            if (cl == j).sum() < 3000:
                continue
            y, x = np.unravel_index(ndimage.distance_transform_edt(cl == j).argmax(), cl.shape)
            d.text((x - 30, y - 10), f"{k} {KINGDOMS[t][0]}", fill=(0, 0, 0), font=F, stroke_width=3, stroke_fill=(255, 255, 255))
    out.save(os.path.join(OUT, "01_kingdoms.png"))
    print(os.path.join(OUT, "01_kingdoms.png"))
    sys.exit()

COUNTRIES = {}
for t, (nm, adj, _, _, col, cul, town) in KINGDOMS.items():
    COUNTRIES[t] = {"name": nm, "adj": adj, "culture": cul, "religion": "orthodox" if t == "OLY" else "catholic", "color": list(col),
                    "capital": capital(t), "keys": sorted(l["key"] for l in own[t]),
                    "rank": "rank_duchy" if cul == "tuscan" or t in ("MAR", "TAU", "SIN") else "rank_kingdom", "town_setup": town}
json.dump({"countries": COUNTRIES}, open(os.path.join(HERE, "doc_overrides.json"), "w", encoding="utf-8"), indent=1)
print("written regions/doc_overrides.json")
