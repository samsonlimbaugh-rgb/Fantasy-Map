"""Region pass 1, the Kingdom of the Dawn: the Tower of the Dawn on Anzagar-Udzala's summit (user, 2026-12-09: a wonder,
made more ivory; the Alhambra was tried and dropped, "just have the tower": the Kutubiyya, Across the Pillars DLC).

  python tools/map/regions/dawn_keep.py      (from the mod folder; rerun after a game update)

Writes
  in_game/gfx/models/monuments/kotd_dawn_tower_diffuse.dds  the Kutubiyya's texture, recoloured ivory
  in_game/gfx/models/monuments/kotd_dawn_tower.asset        the minaret with that texture, twice the size
  in_game/gfx/models/monuments/kotd_dawn_tower.mesh         the DLC's mesh cut to the minaret alone
  in_game/gfx/map/city_data/00_kotd_wonder_meshes.txt       its mesh list
  in_game/gfx/map/city_data/zz_kotd_wonders.txt             the keep, at Anzagar-Udzala only (the shared
                                                            unique_buildings list, as the DLC monuments do)
Players without the DLC see the ordinary town.
"""
import os, struct
import numpy as np
from PIL import Image

GAME = r"C:\Program Files (x86)\Steam\steamapps\common\Europa Universalis V\game"
SRC = os.path.join(GAME, "dlc", "D009_across_the_pillars", "in_game", "gfx", "models", "monuments")
MOD = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
MON = os.path.join(MOD, "in_game", "gfx", "models", "monuments")
CITY = os.path.join(MOD, "in_game", "gfx", "map", "city_data")
LOCATION = "kotd_01041"            # Anzagar-Udzala, the Tower of the Dawn


def ivory(rgba):
    """warm walls (ochre, sand, terracotta) -> ivory, keeping their shading; blue and green tiles, dark wood, windows
    and shadows kept"""
    a = rgba.astype(np.float32) / 255
    rgb = a[..., :3]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = rgb.max(-1)
    warm = np.clip((r - b) / 0.25, 0, 1) * (g <= r + 0.02)
    bright = np.clip((mx - 0.30) / 0.20, 0, 1)
    w = 0.88 * warm * bright
    lum = 0.30 * r + 0.59 * g + 0.11 * b
    tone = np.clip(lum / 0.68, 0, 1.0) ** 0.9
    iv = np.array([0.93, 0.88, 0.76], np.float32) * tone[..., None]
    a[..., :3] = np.clip(rgb * (1 - w[..., None]) + iv * w[..., None], 0, 1)
    return (a * 255 + 0.5).astype(np.uint8)


def write_dds(path, rgba):
    """uncompressed 32-bit BGRA DDS with a full mip chain"""
    h, w = rgba.shape[:2]
    levels = [rgba]
    im = Image.fromarray(rgba)
    while max(im.size) > 1:
        im = im.resize((max(im.size[0] // 2, 1), max(im.size[1] // 2, 1)), Image.LANCZOS)
        levels.append(np.array(im))
    hdr = struct.pack("<4s7I44x", b"DDS ", 124, 0x2100F, h, w, w * 4, 0, len(levels))
    hdr += struct.pack("<8I", 32, 0x41, 0, 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000)
    hdr += struct.pack("<5I", 0x401008, 0, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(hdr)
        for lv in levels:
            f.write(lv[..., [2, 1, 0, 3]].tobytes())


os.makedirs(MON, exist_ok=True); os.makedirs(CITY, exist_ok=True)
# the Tower of the Dawn itself: the Kutubiyya's tall square minaret (Across the Pillars DLC) in ivory, beside the keep
# (user, 2026-12-09: the Alhambra alone "doesn't fit as a tower")
T = "d009_building_monument_maghrebi_al_qarawiyyin_kutubiyya"
src = np.array(Image.open(os.path.join(SRC, T + "_diffuse.dds")).convert("RGBA"))
write_dds(os.path.join(MON, "kotd_dawn_tower_diffuse.dds"), ivory(src))
# the minaret alone (user, 2026-12-09: "remove the mosque, leaving just the tower, and make it bigger"): the mesh's
# triangles inside the minaret's footprint (the only part above 8 units: x 3.7-8.4, z -12.7 to -8.0), unused vertices
# dropped, moved to stand on the origin; the mosque's ground decal shape dropped
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pdxmesh
items = pdxmesh.parse(open(os.path.join(SRC, "d009_building_monument_maghrebi_kutubiyya.mesh"), "rb").read())
cut = items.index(("obj", 2, "decal_monument_mosqueShape")); end = items.index(("obj", 1, "locator"))
items = items[:cut] + items[end:]
P = {it[1]: k for k, it in enumerate(items[:cut]) if it[0] == "prop"}
pos = np.array(items[P["p"]][3], np.float32).reshape(-1, 3)
tri = np.array(items[P["tri"]][3]).reshape(-1, 3)
X0_, X1_, Z0_, Z1_ = 3.6, 8.5, -12.8, -7.9
inside = (pos[:, 0] >= X0_) & (pos[:, 0] <= X1_) & (pos[:, 2] >= Z0_) & (pos[:, 2] <= Z1_)
tri = tri[inside[tri].all(1)]
used = np.unique(tri); remap = -np.ones(len(pos), int); remap[used] = np.arange(len(used))
centre = np.array([(X0_ + X1_) / 2, pos[used, 1].min() + 1.0, (Z0_ + Z1_) / 2], np.float32)   # foot 1 unit into the ground
for name, width in (("p", 3), ("n", 3), ("ta", 4), ("u0", 2), ("u1", 2)):
    a = np.array(items[P[name]][3], np.float32).reshape(-1, width)[used]
    if name == "p":
        a = a - centre
        pmin, pmax = a.min(0), a.max(0)
    items[P[name]] = ("prop", name, "f", a.ravel().tolist())
items[P["tri"]] = ("prop", "tri", "i", remap[tri].ravel().tolist())
mid = (pmin + pmax) / 2
items[P["boundingsphere"]] = ("prop", "boundingsphere", "f", mid.tolist() + [float(np.linalg.norm(pmax - mid))])
items[P["min"]] = ("prop", "min", "f", pmin.tolist()); items[P["max"]] = ("prop", "max", "f", pmax.tolist())
open(os.path.join(MON, "kotd_dawn_tower.mesh"), "wb").write(pdxmesh.write(items))
print(f"the minaret: {len(tri)} triangles, {len(used)} vertices, {pmax[1] - pmin[1]:.1f} units tall")
open(os.path.join(MON, "kotd_dawn_tower.asset"), "w", encoding="utf-8").write(f'''\
# Kingdom of the Dawn: the Tower of the Dawn - the Kutubiyya (Across the Pillars DLC) in ivory (tools/map/regions/dawn_keep.py)
pdxmesh = {{
	name = "kotd_dawn_tower_mesh"
	file = "kotd_dawn_tower.mesh"
	scale = 0.2                     # twice the DLC's size

	meshsettings = {{
		name = "mosque_full_model_1Shape"
		index = 0
		texture_diffuse = "kotd_dawn_tower_diffuse.dds"
		texture_normal = "{T}_normal.dds"
		texture_specular = "{T}_properties.dds"
		shader = "snap_to_terrain_atlas"
		texture = {{ file = "d009_building_monument_maghrebi_kutubiyya_ao_unique.dds" index = 5 }}
		shader_file = "gfx/FX/pdxmesh.shader"
	}}

}}

entity = {{
	name = "kotd_dawn_tower_entity"
	pdxmesh = "kotd_dawn_tower_mesh"
}}
''')

# the keep and the town marker on the summit (dawn_summit.py's level top, canvas 10199,1319; a marker 4 mi down the
# slope was tried and reverted, 2026-12-09)
KEEP = "10199.5 0.0 6872.5"                                   # world x, y, z
TOWER = KEEP                                                  # the tower alone, on the summit (user, 2026-12-09)
import json
json.dump({LOCATION: [10199, 1319]}, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dawn_tower_city_positions.json"), "w"))

# The mesh list goes in a file read before the building styles (they use it as they load), the wonder list in one read
# after the mod's emptied DLC overrides (each "template unique_buildings" replaces the one read before it).
open(os.path.join(CITY, "00_kotd_wonder_meshes.txt"), "w", encoding="utf-8-sig").write('''\
# Kingdom of the Dawn: meshes of the wonders on the map (tools/map/regions/dawn_keep.py)
mesh_list =
{
	name = "kotd_dawn_tower_meshes"
	scale_settings_large = { bias = 0 min = 1 max = 1 }
	should_spawn_flags = no
	kotd_dawn_tower_mesh = 1
}
''')
open(os.path.join(CITY, "zz_kotd_wonders.txt"), "w", encoding="utf-8-sig").write(f'''\
# Kingdom of the Dawn: wonders on the map (tools/map/regions/dawn_keep.py)

# Each city_data file that defines "template unique_buildings" replaces the one read before it (the mod's emptied
# DLC overrides included), so this file is named to be read last; it keeps the base game's two entries.
template unique_buildings
{{
	default_variables = {{
		large_clergy_meshes = large_clergy_meshes
		fort_meshes = fort_meshes
		bastion_meshes = bastion_meshes
	}}
	code =
	[[
		load_template = sitges_church {{replace_meshes = @large_clergy_meshes}}
		load_template = tre_kronor
		{{
			replace_meshes_fort = fort_meshes
			replace_meshes_bastion = bastion_meshes
		}}
		kotd_dawn_tower = {{
			only_in_location = {LOCATION}
			order = -1
			size = large
			mesh_list = kotd_dawn_tower_meshes
			contributors =
			{{
				always_one = 1.0
			}}
			filter_func = closest_to_position
			weight_func = close_to_center_weights
			filter_data = {{{TOWER}}}
			allow_demote = no
		}}
	]]
}}
''')
print("the Tower of the Dawn written, at", TOWER)
