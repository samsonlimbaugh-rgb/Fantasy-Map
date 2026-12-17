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
   Since TILE_VERSION 2 (2026-12-08, after the user's screenshots) the tile builder, not the relief, sets the water:
   seas deepen like vanilla's (5,400 * (1 - exp(-miles / 18)), measured on vanilla's heightmap), lakes to ~2,500;
   the shore is smoothed both ways and wobbled (lakes more), islets and straits kept; coast masks follow that shore;
   rock (7-9) follows steepness and crests. A region pass keeps its own sea heights (shoals) through the `keep` array
   it saves in `base/terrain.npz` (0-255). `python tools/map/terrain_preview.py NAME CX0 CY0 W H` previews a window
   (canvas px) with the current code, without writing tiles.
   Erosion (2026-12-09, `tools/map/erosion.py`, rain droplets in numpy): a region's relief pass runs it on its land
   and saves `eroded`, `flow` and `dep` (0-255) in `base/terrain.npz`; where they exist the tile builder paints from
   them (deposit 7, gullies 11, rock 8/9/12 on steep faces and crests, snow 10 by height) and leaves off most of the
   fine height noise; elsewhere tiles are unchanged. The broad heights are put back after erosion, so topography
   stays. `base/dawn_pre_erosion.npz` holds the archipelago before erosion, for tuning.
6. `python tools/map/vegetation.py .`: trees, grass, reeds, rocks from the templates (no bake needed).
7. `python tools/map/water.py .` (after the tiles): water colour by sea depth, surf on our coasts, neutral flow
   (`in_game/gfx/map/water/`; vanilla's are painted from Earth). ~30 s, no bake needed.
Editor bake (as Ages of Middle Earth): launch option `-map_editor` with only this mod; Decal Sets -> select every
listed heightmap_N_16 -> "Reprocess decals to USER dir" (never "game dir"); close without saving; copy
`*_height.bin/.info` and `*_materials.bin/.info` from `Documents/.../Europa Universalis V/gfx/terrain2/decals/<tile>/`
into the mod; move `Documents/.../gfx/terrain2` out (the game loads it for every playset; close the game first, or the move is refused; backups go to
`Desktop/Kingdom of the Dawn/bake_backup/`); remove the launch option. First full bake: 2026-12-08.
Until a tile is baked the game shows vanilla's baked Earth heights there.
Not done yet: rivers; names and real provinces outside the regions already passed.

### Region passes (`tools/map/regions/`)
Each region has its own scripts, run in this order, then steps 2, 3, 5, 6 and 7 above (only the changed tiles rebuild):
- `<region>_plan.py`: the plan (location key -> part) and a plan picture for the user, before anything changes.
- `<region>_edit.py`: edits to `base/` (re-cuts, bays, lakes). Refuses to run twice (`passes` in locations.json);
  undo with git. Surviving locations keep their keys; ids are renumbered (keys are what the game sees);
  `dropped_keys` lists merged-away keys.
- `<region>_relief.py`: edits `base/terrain.npz` in the region only (rerunnable: starts from its own saved copy of the
  relief before the pass) and recomputes the region's topography in `base/terrain_topo.json`.
- `<region>_rules.py` -> `<region>_overrides.json`: vegetation, goods, population factor and names per key, and the
  region's own hierarchy (sub-continent -> regions -> areas of given keys; build_game cuts the provinces). build_game.py
  applies every `regions/*_overrides.json`.
  An overrides file may also hold `countries` (tag -> name, adj, culture, religion, color, capital, keys, rank,
  town_setup, coa); build_game writes their setup, country file, localisation and flag
  (`main_menu/common/coat_of_arms/coat_of_arms/kotd_countries.txt`). Pass 1 has DWN, the Kingdom of the Dawn.
- `python tools/map/preview_region.py <name> x0 y0 x1 y1 [--wide ...]`: close-ups for the user (Desktop preview folder).

Pass 1, the Kingdom of the Dawn (2026-12-08; lore: `Desktop/Kingdom of the Dawn/# The Kingdom of the Dawn synopsis.txt`):
the north-eastern archipelago. Crown Isles (eastern lobe of the great island, the Tower of the Dawn = capital,
kotd_01041 "Anzagar-Udzala"), the Five Holds (Thumb = western lobe, Middle = centre, Forefinger = northern arm and
north-west islets, Ring = islands south of the Crown, Little = south-west string), the Outer Isles (the scattered
islands towards the mainland), the Drowned Lands (shallow sea from the northern isles to the mainland: the old
peninsula), the Dead Shore (the mainland coast facing them, population x0.25). The islands outside the box to the east
belong to someone else. Detailed on the great island, sparse elsewhere (the northern arm was merged 68 -> 25).
Its peoples (user, 2026-12-17; the Holds are placeholder regions and will change): the kingdom has three parts. 1, the
southern islands, what is left of the sunken lands (Ring, Little, the Outer Isles): wraiths only, no living people.
2, the main island (Crown, Middle, Thumb): the living and most of the wraiths. 3, the northern islands (Forefinger):
both. 578,842 living people (all Dvorniki for now; slaves come later) and 28,758 wraiths (65% main island, 25% south,
10% north), all set in `regions/dawn_rules.py`. The Dawn is playable and holds no land on the mainland. The lore since
2026-12-17 is in the claude.ai project "Fantasy World" (`claude/dawn-kingdom-synopsis.md`), newer than the Desktop
synopsis. That day's change was made without a build run: `dawn_rules.py`, `build_game.py` (a location with "pop": 0
gets only its extra_pops) and `dawn_overrides.json` were changed, and the Dawn's blocks of `06_pops.txt` rewritten to
match; the next `build_game.py` run regenerates that file.

- Location budget: at most ~17,000 ownable land locations; when a region gains detail, coarsen elsewhere in it.
- Sea zones ~3,200 sq mi near land, growing to ~20,000 in open ocean.
- No east-west density gradient (user). Wasteland stays grey for now (user will decide later).
- Rivers, lakes, terrain, climate and re-cuts come region by region; a region's terrain pass and re-cut happen before
  its countries are built (re-cuts are free only while nothing is attached to the locations).
- Population: read `tools/map/regions/POPULATION.md` (vanilla reference numbers, our ceiling, suggested levels per
  kind of land, the user's view that overshooting isn't a worry) before setting any region's people.
- First-build defaults: start 1337, vanilla systems kept, vanilla countries/characters/events removed, placeholder
  peoples from the symbols, no east-west wrap, the unused canvas filled with impassable void.

## Working with the user

- The user is colour-blind: no red against green, no magenta/purple against blue. Drawing sheets use black, blue, red
  and yellow only.
- The user tests in game: read the logs rather than listing things to test.
- Don't assume: ask about anything the drawings and answers don't settle, and show a preview before building.

## The document's kingdoms, 2026-12-17 (user: "add these for now, we will do more later")

`tools/map/regions/doc_kingdoms.py` writes `regions/doc_overrides.json`: 18 countries from the shared lore document
("Project Fantasy"), only those the map marks or the user placed on the preview. GAU Gautheim (all iron crosses, one
kingdom), nine laurel city-states (FER MGN MTV PTV INV SOL MRT GLV ULT), MAR Marélesse, TAU Tauravelle, SLV Slav Lands
(all four eagle lands, the wheat-and-star land too), POL Polish Kingdom (between Gautheim and the Slavs), ZAF Mehravan
(the big land on the inner sea), DAR Outlands, BLK Dark Fortress, SIN City of Sin. 5,088 locations. The fleur-de-lis
kingdoms, the Dawn and the Dead Shore are untouched. The test realms KGE, KSL, KIT are retired in `build_game.py`.
Open (see the script's header): which laurel carries which city's name, one Gautheim or one per cross, West/East Slav
split, the lands beside Poland; peoples are stand-ins; the fleur kingdoms still carry their draft names, not the
document's. The rest of the document's factions have no certain place yet.
Built the same day: `build_game.py` was run on a copy outside the user's machine (its output matched the mod's files
byte for byte wherever nothing had changed; `locations.png` pixel for pixel) and the changed text files were copied in.
That build also replaced the hand-patched Dawn blocks of `06_pops.txt` with real build output. Not yet tested in game.

### Second pass, 2026-12-17 (user: "make sure the borders are almost identical to the drawn map. No unowned locations inside borders and make sure the names match")

`doc_kingdoms.py` now makes the seven fleur-de-lis kingdoms too, 25 countries on 6,247 locations (106 of them
mountains: build_game.py counts mountains as ownable, and they were holes inside the kingdoms before). The fleur
kingdoms keep their tags and carry the document's realm names: AUR Cordevaux, BEL Lumeria, COR Ardevaux, DOR
Alveraine, EST Ferracourt, FON Ferrolais, GAR Montelais (which name on which realm is a guess, as with the laurel
cities). `fleur_kingdoms.py` is retired (it exits at once), `fleur_overrides.json` is empty on purpose and its last
output is frozen in `fleur_2026-12-09.json`, read by doc_kingdoms.py for the forest edge. Checked: no ownable location
is left shut in by kingdoms; nothing of the Dawn or the Dead Shore is taken. Built the same way as above; not yet
tested in game.

### Third pass, 2026-12-17: the user's marks on the built map (`Desktop/Dawn/thumbnail.png`)

Black line = the border of the southern fleur-de-lis lands with the forest: saved as `regions/doc_forest_edge.json`
(picture px); what lies on the forest's side is nobody's (Ferracourt lost its forest part, Montelais and Ferrolais
their forest fringe). Red lines = land a kingdom should own: the peninsula south-east of Magnoria, the one south-east
of Portavero, the rest of Glavarium's island with its southern islet, and the island off Mehravan. Built the same way;
not yet tested in game.
Later the same day (user): the land between the fleur-de-lis lands and Gautheim and every island of the bay north of
it are a Greek kingdom, south border on the drawn line along the forest. The document's Greek-flagged kingdom is
Olystria, so: OLY Olystria, 340 locations, `greek_culture` / `orthodox` (vanilla keys, read from the game's own
location_templates.txt), 26 countries in all (rule 6 in the script's header).

### Fourth pass, 2026-12-17: two more lines (`Desktop/Dawn/2ec58a57-....png`, traced into `regions/doc_lines.json`)

Black = the fleur-de-lis lands' border, pulled back from the mountains (user: "there is no new land, their borders
were too far"): what the seven held beyond it is nobody's. Red = the Forest People's border, a closed loop round the
central forest: FOR Forest People (the document's name; tribal king Arnvald), 27 countries in all. The strip between
the loop and Olystria / Gautheim is nobody's for now (user). `doc_forest_edge.json` is superseded and no longer read.
Not committed: git's last commit is still 2026-12-08 (terrain); everything since is uncommitted.

Next (user, 2026-12-17): a region pass on the fleur-de-lis lands, everything else frozen. Their direct borders,
rivers, hills and detail; and the mountain range rebuilt as the standard for every other range. The user's verdict on
the present range (screenshots `Desktop/Dawn/3d atlas.png`, `poltical 1.png`): a perfect lens, thickest in the
middle, tapering, too small, far from the border; it should be a border range hugging the fleur-de-lis lands, natural
in shape, with a couple of passes placed later.
