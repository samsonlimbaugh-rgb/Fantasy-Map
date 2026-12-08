# Kingdom of the Dawn

A new Europa Universalis V mod: a fantasy world drawn by the user (`tools/map/source/image0.jpg`), with four placeholder
peoples taken from the symbols on the map: fleur-de-lis = French/Spanish, iron cross = Germanic, laurel = Italian,
eagle = Slavic. Started 2026-12-07. Local git repository only (no GitHub yet).

## The map

- Scale: **1 px = 1 mile**, like vanilla. The central landmass is 2,700 miles from the fleur-de-lis west coast to the
  eagle east coast (the user's line on sheet 01: 3.695 miles per picture px). The world (5,860 x 3,665 mi) sits on the
  default 16,384 x 8,192 map with its iron cross / eagle core at Berlin's height (vanilla y 1737); the dense south-east
  then lies at Nubia's height (the user wanted it near Egypt, which the map's proportions don't allow).
- Location keys will be permanent codes `kotd_00001` ... (user, 2026-12-07); display names go in localisation.
- Location sizes follow Europe: dense ~380 sq mi, normal ~520, sparse ~1,000, very sparse ~2,500, as the user drew them
  on sheet 03.
- Mountains as in Ages of Middle Earth: an impassable ridge with passes, passable mountain locations on its sides.
- Workflow agreed with the user: build the whole map roughly first, then fix it **region by region** (re-cut a region
  plus a 30-50 mile band over its borders; keep location keys stable). Don't change the coastline or the scale once
  regions are being refined.

Pipeline (`tools/map/`): `parse.py` reads the picture and the drawn sheets (`source/`; the seed points of the drawn
areas and the carved straits are in `loops.json`) -> `gen.py` built the ground and the locations -> `preview.py` draws
the previews (the user wants them in `Desktop/Kingdom of the Dawn/preview/`) -> `scan.py` compares with vanilla Europe.

**The base map is frozen (2026-12-08, user-approved): `tools/map/base/`** (labels.npz: label value = key number;
locations.json; ground.npz). 18,227 locations: 14,842 ownable land (kotd_00001-15776 hold land, wasteland and
impassable in that order), 81 lakes (kotd_15777-15857), 2,370 sea zones (from kotd_15858). `gen.py` is retired and refuses to write
`base/`: never regenerate the whole map. Region passes edit `base/` and only touch their region (plus a 30-50 mile
band); keep keys where locations survive, retire keys of removed ones, give new ones fresh numbers.
Game files (first build 2026-12-08), run from the mod folder:
1. `python tools/map/static_files.py`: metadata, blank overrides of vanilla files naming Earth's locations (holy
   sites crash the game otherwise), empty vegetation, DLC wonders cut. Rerun only after a game update.
2. `python tools/map/build_game.py`: base/ -> map_data, localization, the placeholder hierarchy (provinces ~6
   locations, areas ~6 provinces, regions ~8 areas; `base/placeholder_hierarchy.json`), placeholder terrain and goods
   (goods drawn from vanilla templates with the same terrain and climate), placeholder peoples by nearest map symbol
   (iron cross swabian, eagle greater_polish, fleur-de-lis french, laurel tuscan, elsewhere hungarian), four test
   realms (KGE, KSL, KFR, KIT, one area each) and all 26 setup files. Deterministic.
3. `python tools/map/locators.py .` then `python tools/map/validate.py .` (both copied from Ages of Middle Earth).
Terrain (2026-12-08; the user agreed four changes from Ages of Middle Earth's way):
4. `python tools/map/terrain_base.py --preview DIR` made **`base/terrain.npz`** once: the saved relief (game height
   units at 1 px = 1 mile; sea level 5,466), from the coast and the ridges, never from location shapes; and
   `base/terrain_topo.json` (each ownable location's topography from the relief, read by build_game.py). It refuses
   to overwrite: region passes edit `h` in their region (hills, valleys, river beds).
5. `python tools/map/terrain_build.py . --workers 3`: relief -> 16 tiles (height + 17 masks, as vanilla), the mountain
   stamps (`terrain_cache/ingame_decals.json`, ~3,600 on the crests) and the legacy heightmap. It skips tiles whose
   inputs are unchanged (`base/terrain_manifest.json`) and lists the tiles that need the editor bake. ~25 min for all
   16 with 3 workers, but that ran out of memory (use `--workers 2`, ~30 min); a region pass touches only a few. Ground textures (biomes) follow the templates via materials.txt.
6. `python tools/map/vegetation.py .`: trees, grass, reeds, rocks from the templates (no bake needed).
7. `python tools/map/water.py .` (after the tiles): water colour by sea depth, surf on our coasts, neutral flow
   (`in_game/gfx/map/water/`; vanilla's are painted from Earth). ~30 s, no bake needed.
Editor bake (as Ages of Middle Earth): launch option `-map_editor` with only this mod; Decal Sets -> select every
listed heightmap_N_16 -> "Reprocess decals to USER dir" (never "game dir"); close without saving; copy
`*_height.bin/.info` and `*_materials.bin/.info` from `Documents/.../Europa Universalis V/gfx/terrain2/decals/<tile>/`
into the mod; move `Documents/.../gfx/terrain2` out (the game loads it for every playset; close the game first, or the move is refused; backups go to
`Desktop/Kingdom of the Dawn/bake_backup/`); remove the launch option. First full bake: 2026-12-08.
Until a tile is baked the game shows vanilla's baked Earth heights there.
Not done yet: rivers, names, real provinces.

- Location budget: at most ~17,000 ownable land locations; when a region gains detail, coarsen elsewhere in it.
- Sea zones ~3,200 sq mi near land, growing to ~20,000 in open ocean.
- No east-west density gradient (user). Wasteland stays grey for now (user will decide later).
- Rivers, lakes, terrain, climate and re-cuts come region by region; a region's terrain pass and re-cut happen before
  its countries are built (re-cuts are free only while nothing is attached to the locations).
- First-build defaults: start 1337, vanilla systems kept, vanilla countries/characters/events removed, placeholder
  peoples from the symbols, no east-west wrap, the unused canvas filled with impassable void.

## Working with the user

- The user is colour-blind: no red against green, no magenta/purple against blue. Drawing sheets use black, blue, red
  and yellow only.
- The user tests in game: read the logs rather than listing things to test.
- Don't assume: ask about anything the drawings and answers don't settle, and show a preview before building.
