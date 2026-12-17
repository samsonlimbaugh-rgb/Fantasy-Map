"""The Udzalim's names: a master list of Sumerian/Akkadian hybrid names (user, 2026-12-09: "generate a master-list of
all for sumerian/akkadian hybrid names, and have them draw their names from that").

  python tools/map/regions/udzalim_names.py      -> regions/udzalim_names.json
                                                    + Desktop/Kingdom of the Dawn/preview/names/udzalim_names.md

Each name joins two roots, one of them usually Sumerian and the other Akkadian, and keeps its lost bright meaning
(synopsis 7: old names mean glory and splendour; the common names are English and dark). Sound rules (synopsis 7, SET):
favour a, z, g, q, r, d, l; few u and s; no name begins E- or Ur-; no Giga, Gal or Anna.
Men: root + root. Women: a woman's root (nin "lady", ama "mother", belat "lady", or the Akkadian feminine -at ending).
Houses: "Bit-" ("house of", Akkadian bitu) + root, or a place-like root + -ad / -dar.
The names the author likes (Zaqar, Adar, Azag, Lagamal, Mamit, Namtar, Anzagar, Udzala) are kept for named characters
and places, not drawn at random.
"""
import itertools, json, os, random

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.expanduser("~"), "Desktop", "Kingdom of the Dawn", "preview", "names")

# root: (meaning, source). Sumerian (S) and Akkadian (A) words, respelled to the sound rules.
ROOTS = {
    "an": ("heaven", "S"), "dingir": ("god", "S"), "kalam": ("the land", "S"), "zid": ("true, righteous", "S"),
    "mah": ("exalted", "S"), "barag": ("the throne-dais", "S"), "dalla": ("shining forth", "S"),
    "zalag": ("radiant", "S"), "nir": ("prince", "S"), "zabar": ("bronze", "S"), "kar": ("the quay, the harbour", "S"),
    "dag": ("the dwelling", "S"), "hal": ("the secret", "S"), "lal": ("honey, sweetness", "S"),
    "tar": ("the decree", "S"), "nam": ("destiny", "S"), "gir": ("the dagger", "S"), "sag": ("the head, the first", "S"),
    "kig": ("the errand", "S"), "zag": ("the border, the strong side", "S"), "ag": ("to make", "S"),
    "iri": ("the city", "S"), "har": ("the ring, the coil", "S"), "dim": ("to build", "S"), "gizal": ("wisdom", "S"),
    "amar": ("the calf, the young", "S"), "kiag": ("beloved", "S"), "nidba": ("the offering", "S"),
    "adar": ("majestic", "A"), "azag": ("pure", "A"), "zaqar": ("exalted", "A"), "qarrad": ("the hero", "A"),
    "dann": ("mighty", "A"), "rab": ("great", "A"), "bel": ("lord", "A"), "il": ("god", "A"), "ab": ("father", "A"),
    "ah": ("brother", "A"), "damiq": ("good, fair", "A"), "sharr": ("king", "A"), "shamash": ("the sun", "A"),
    "sher": ("the dawn", "A"), "napah": ("sunrise", "A"), "nawir": ("bright", "A"), "kabtar": ("honoured", "A"),
    "ziqqar": ("the tower", "A"), "rimat": ("the beloved gift", "A"), "naram": ("beloved of", "A"),
    "baltar": ("living, life", "A"), "dariz": ("everlasting", "A"), "lamass": ("the guardian", "A"),
    "mardak": ("the bull of the sun", "A"), "qardam": ("valiant", "A"), "agar": ("the field", "A"),
    "arzal": ("the gate", "A"), "zakir": ("he who names", "A"), "rabiz": ("the watcher", "A"),
    "tazgar": ("the glory", "A"), "malak": ("the counsellor", "A"),
}
FEM = {"nin": ("lady", "S"), "ama": ("mother", "S"), "belat": ("lady", "A")}
LIKED = {"zaqar", "adar", "azag", "lagamal", "mamit", "namtar", "anzagar", "udzala"}
BAN = ("giga", "gal", "anna")


def ok(name):
    low = name.lower().replace("-", "")
    if any(b in low for b in BAN) or low.startswith(("e", "ur")):
        return False
    if low.count("u") > 1 or (low.count("s") - low.count("sh")) > 1:
        return False
    if any(low[i] == low[i + 1] == low[i + 2] for i in range(len(low) - 2)):
        return False
    if not 4 <= len(low) <= 11 or low in LIKED:
        return False
    return True


def join(a, b):
    """join two roots smoothly: drop a doubled letter at the seam, put a vowel between two clashing consonants"""
    if a[-1] == b[0]:
        return a + b[1:]
    cons = "bcdfghjklmnpqrstvwxz"
    if a[-1] in cons and b[0] in cons and not (a[-1] in "rln" and b[0] in "dgzqk"):
        return a + "a" + b
    return a + b


def cap(s):
    return "-".join(p[:1].upper() + p[1:] for p in s.split("-"))


rng = random.Random(1337)
keys = list(ROOTS)
men, women, houses = {}, {}, {}
for a, b in itertools.permutations(keys, 2):
    n = join(a, b)
    if ok(n) and ROOTS[a][1] != ROOTS[b][1] or (ok(n) and rng.random() < 0.25):
        men[cap(n)] = f"{ROOTS[a][0]} + {ROOTS[b][0]}"
for f, (fm, _) in FEM.items():
    for a in keys:
        n = join(f, a) if f != "belat" else "belat-" + a
        if ok(n):
            women[cap(n)] = f"{fm} + {ROOTS[a][0]}"
for a in keys:
    n = join(a, "at")
    if ok(n) and not n.endswith("tat"):
        women[cap(n)] = f"{ROOTS[a][0]} (feminine)"
for a in keys:
    houses[cap("bit-" + a)] = f"house of {ROOTS[a][0]}"
    for suf, sm in (("ad", "of the line of"), ("dar", "the seat of")):
        n = join(a, suf)
        if ok(n):
            houses[cap(n)] = f"{sm} {ROOTS[a][0]}"


def pick(d, k):
    items = sorted(d.items())
    rng.shuffle(items)
    return dict(sorted(items[:k]))


men, women, houses = pick(men, 360), pick(women, 160), pick(houses, 160)
json.dump({"roots": ROOTS, "men": men, "women": women, "houses": houses},
          open(os.path.join(HERE, "udzalim_names.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "udzalim_names.md"), "w", encoding="utf-8") as f:
    f.write("# Udzalim names: the master list\n\nSumerian/Akkadian hybrids, each with its lost meaning. "
            "Reserved for named characters and places (not drawn at random): Zaqar, Adar, Azag, Lagamal, Mamit, "
            "Namtar, Anzagar, Udzala.\n")
    for title, d in (("Men", men), ("Women", women), ("Houses", houses)):
        f.write(f"\n## {title} ({len(d)})\n\n| Name | Meaning |\n|---|---|\n")
        for n, m in d.items():
            f.write(f"| {n} | {m} |\n")
    f.write("\n## Roots\n\n| Root | Meaning | From |\n|---|---|---|\n")
    for r_, (m, s) in sorted({**ROOTS, **FEM}.items()):
        f.write(f"| {r_} | {m} | {'Sumerian' if s == 'S' else 'Akkadian'} |\n")
print(len(men), "men,", len(women), "women,", len(houses), "houses ->", os.path.join(OUT, "udzalim_names.md"))
print("sample men:", ", ".join(list(men)[::30]))
print("sample women:", ", ".join(list(women)[::14]))
print("sample houses:", ", ".join(list(houses)[::14]))
