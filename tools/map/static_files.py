"""Kingdom of the Dawn: the fixed files a new map needs, learned on Ages of Middle Earth's new map.

Usage: python static_files.py [MOD_ROOT]

- .metadata/metadata.json (the launcher entry)
- empty overrides of vanilla files that name Earth's locations: holy sites (a holy site at a missing location crashes
  the game at start-up), scripted geography, formable countries, unique buildings, the locator override
- empty vegetation: every vanilla tree/rock/decal generator .bin gets one instance far off the map, and the dense
  jungle (written inline in generated/jungle_dense_generator_*.txt) gets empty overrides; otherwise Earth's forests
  are drawn over this map
- the DLC wonders without their real-world locations (else each lands on the nearest location to its Earth position)
"""
import glob, json, os, re, shutil, struct, sys

HERE = os.path.dirname(os.path.abspath(__file__))
MOD = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.abspath(os.path.join(HERE, "..", ".."))
GAME = r"C:\Program Files (x86)\Steam\steamapps\common\Europa Universalis V\game"
BLANK = "# Kingdom of the Dawn: emptied on purpose (it names Earth's locations).\n"


def w(rel, data, bom=True):
    p = os.path.join(MOD, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if isinstance(data, bytes):
        open(p, "wb").write(data)
    else:
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(("\ufeff" if bom else "") + data)


os.makedirs(os.path.join(MOD, ".metadata"), exist_ok=True)
json.dump({"name": "Kingdom of the Dawn", "id": "kingdom_of_the_dawn", "version": "0.1.0", "game_id": "eu5",
           "supported_game_version": "1.4.*",
           "short_description": "Total conversion on a new hand-drawn world. Stage 1: the base map with placeholder peoples.",
           "tags": ["Map", "Total Conversion"], "relationships": [], "game_custom_data": {}},
          open(os.path.join(MOD, ".metadata", "metadata.json"), "w", encoding="utf-8"), indent=2)

n = 0
for pat in ("in_game/common/holy_sites/*.txt", "in_game/common/scripted_geography/*.txt",
            "in_game/common/formable_countries/00_formable_countries.txt", "in_game/common/building_types/unique_buildings.txt",
            "in_game/gfx/map/locators_override/locators_override.txt",
            "in_game/setup/countries/*.txt"):   # vanilla tags without land: 2,821 "invalid government type" errors a month (2026-12-08)
    for src in glob.glob(os.path.join(GAME, pat)):
        w(os.path.relpath(src, GAME), BLANK); n += 1
print("blank overrides:", n)

# one instance far outside the map, as Ages of Middle Earth's empty vegetation files (40 bytes)
FAR = bytes.fromhex("00000040000000000" "0f0ff450000000000000000000000000000803f0ad7233c0ad7233c0ad7233c")
assert len(FAR) == 40, len(FAR)
OBJ = "in_game/gfx/map/map_objects"
nb = 0
for src in glob.glob(os.path.join(GAME, OBJ, "*_generator_*.bin")) + glob.glob(os.path.join(GAME, OBJ, "woods_cherry_*.bin")):
    w(os.path.join(OBJ, os.path.basename(src)), FAR); nb += 1
for src in glob.glob(os.path.join(GAME, OBJ, "generated", "jungle_dense_generator_*.txt")):
    t = open(src, encoding="utf-8-sig").read()
    t = re.sub(r"count=\d+", "count=1", t)
    t = re.sub(r'transform="[^"]*"', 'transform="2.000000 0.000000 8190.000000 0.000000 0.000000 0.000000 1.000000 0.010000 0.010000 0.010000\n"', t)
    w(os.path.join(OBJ, "generated", os.path.basename(src)), t)
print("empty vegetation files:", nb)

# DLC wonders: same-path overrides with every location-bound entry cut (as tools/new_map/blank_dlc_wonders.py in AoME)
def block_end(t, i):
    d = 0
    while True:
        if t[i] == "{": d += 1
        elif t[i] == "}":
            d -= 1
            if d == 0:
                return i + 1
        i += 1


nw = 0
for src in sorted(glob.glob(os.path.join(GAME, "dlc", "*", "in_game", "gfx", "map", "city_data", "*.txt"))
                  + sorted(glob.glob(os.path.join(GAME, "in_game", "gfx", "map", "city_data", "*.txt")))):
    t = open(src, encoding="utf-8-sig").read()
    if "only_in_location" not in t:
        continue
    while True:
        m = re.search(r"(?m)^[ \t]*only_in_location\s*=\s*\w+", t)
        if not m:
            break
        # walk back to the innermost "name = {" that holds this line
        depth, j = 0, m.start()
        while j > 0:
            j -= 1
            if t[j] == "}": depth += 1
            elif t[j] == "{":
                if depth == 0: break
                depth -= 1
        k = t.rfind("\n", 0, j) + 1
        t = t[:k] + t[block_end(t, j):]
        nw += 1
    w(os.path.join("in_game", "gfx", "map", "city_data", os.path.basename(src)), t)
print("DLC wonder entries cut:", nw)

# DLC D009 (Across the Pillars): its Iberian and Maghreb content names Earth's locations, and DLC files load even
# when the DLC is off. Its setup files (25_d009_town_rights, 27_d009_cities_and_buildings) crashed the first launch
# (2026-12-08). Same list as Ages of Middle Earth (tools/_d009_blanked_list.txt there).
nd = 0
for rel in open(os.path.join(HERE, "d009_blanked_list.txt"), encoding="utf-8").read().split():
    if os.path.exists(os.path.join(GAME, "dlc", "D009_across_the_pillars", rel)):
        w(rel, "# Kingdom of the Dawn: DLC D009 file emptied on purpose (it names Earth's locations).\n", bom=False); nd += 1
print("DLC D009 files emptied:", nd)

# Vanilla's mountain, volcano and canal decal instances sit on Earth's ranges: the editor bakes them into the tiles
# unless they are switched off (Ages of Middle Earth does the same). Our own stamps are in ingame_decals.json
# (terrain_build.py).
ni = 0
for src in glob.glob(os.path.join(GAME, "in_game", "gfx", "terrain2", "decals", "*", "instances", "*.json")):
    if os.path.basename(os.path.dirname(os.path.dirname(src))).startswith("heightmap_"):
        continue
    d = json.load(open(src, encoding="utf-8-sig"))
    d["disabled"] = True
    p = os.path.join(MOD, os.path.relpath(src, GAME))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8-sig", newline="\n") as f:
        f.write(json.dumps(d, indent="\t"))
    ni += 1
print("vanilla decal instances switched off:", ni)
