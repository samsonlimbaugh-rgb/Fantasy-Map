# Population: reference numbers and targets

Read this before setting a region's population (written 2026-12-09, from a brainstorm with the user; nothing was
changed in the game files at the time). Pop sizes in the setup files are in thousands (`size = 1.0` = 1,000 people).

## The user's position

- We don't have to worry about overshooting. Even the extreme case (French density on every location) gives a world
  denser than Europe but well inside what the game handles. Set each region by feel; the world total takes care of
  itself.
- The Kingdom of the Dawn stays sparse on purpose (a ruined, emptied kingdom); its numbers come with its peoples.

## Vanilla 1337 (counted from `main_menu/setup/1337/06_pops.txt` by the owner in `10_countries.txt`)

| Realm | Locations | People | Per location | Mix |
|---|---|---|---|---|
| China (Yuan) | 1,668 | | | |
| Jochi (Golden Horde) | 740 | | | |
| Delhi | 369 | 39.7 M | 107,500 | 20.7 M slaves, 18.7 M peasants, 182 k burghers |
| Japan | 339 | 9.8 M | 28,900 | 9.78 M peasants, 24 k burghers, 800 nobles |
| France | 163 | 5.4 M | 33,100 | 5.34 M peasants, 60 k burghers, 2.6 k clergy, 600 nobles |
| Castile | 244 | 5.0 M | 20,400 | 4.91 M peasants, 54 k burghers, 9 k clergy, 800 nobles |
| England | 138 | 3.0 M | 21,800 | 3.01 M peasants, 4.7 k burghers |
| Others (locations only) | Hungary 189, Novgorod 171, Mamluks 143, Sweden 131, Korea 126, Norway 119, Lithuania 103 | | | |

- The vanilla world: about **394 million** people; 28,562 locations, of them ~20,800 ownable land (4,793 sea zones,
  918 lakes, 1,868 impassable, 153 wasteland).
- Vanilla's mix: nobles and clergy are tiny (hundreds to a few thousand per realm); burghers a few tens of thousands
  in the towns; nearly everyone is a peasant (or a slave, as in Delhi).

## Our world

- 14,449 ownable land locations averaging 542 sq mi (about Europe's density, everywhere); 513 wasteland; 2,370 sea
  zones; 85 lakes. Land area ~7.8 M sq mi, about twice Europe's.
- Ceiling: French density everywhere (~20,000 per location) = **~290 million**, ~37 people per sq mi, about 1.7 times
  Europe's average around 1500 (~22 per sq mi). The game copes (vanilla runs 394 M).
- Europe's real average across our land would give ~170 M; with properly sparse barbarian and outlaw lands ~150 M.

Suggested levels (per location), to vary by fertility, coast, hills and forest:

| Lands | Per location | Like vanilla's |
|---|---|---|
| Fertile heartlands (the fleur-de-lis west, the Germanic core) | 12,000-18,000 | Castile, Germany |
| Ordinary lands | 8,000-12,000 | Poland, Hungary |
| Barbarian north, outlaw lands, forest | 2,000-5,000 | Scandinavia, the steppe |
| The Dawn | ~1,800 now (its ruin made deliberate) | none |

Each realm also wants a few real towns with burghers, and vanilla's small noble and clergy shares.

## State of the placeholder numbers (first build, build_game.py), 2026-12-09

Far too thin and with the wrong mix: one 600-person burgher pop per realm (in its capital only), and about 10 times
vanilla's nobles.

| Realm | Locations | People | Per location |
|---|---|---|---|
| Aurennes (AUR) | 421 | 2.80 M | 6,700 |
| Garrance (GAR) | 149 | 870 k | 5,800 |
| Estremont (EST) | 128 | 623 k | 4,900 |
| Fontenay (FON) | 84 | 364 k | 4,300 |
| Belcaire (BEL) | 58 | 344 k | 5,900 |
| Corvelle (COR) | 43 | 234 k | 5,400 |
| Doravelle (DOR) | 46 | 208 k | 4,500 |
| the Dawn (DWN) | 353 | 653 k | 1,800 |

Proposed for the fleur-de-lis kingdoms (the user said "yes" to vanilla Western-European levels, then we agreed to
leave it until their region is edited): ~15,000 per location on average, ~6.3 M in all (Aurennes ~6 M, the small
kingdoms ~650-900 k each).

## The Dawn, 2026-12-17 (user)

The numbers above for the Dawn are superseded. The user set **578,842 living people** (all Dvorniki for now; a split
into stewards and slaves comes later) beside the **28,758 wraiths**: about 5.4 living people per sq mi on the inhabited
islands (106,700 sq mi), 3.5 over the whole kingdom (166,000 sq mi; medieval Norway had 2 to 3).

| Part | Living | Wraiths |
|---|---|---|
| Main island (Crown, Middle, Thumb) | ~564,400 | 18,693 (7,190 in the Tower, 11,503 in Agarzal) |
| Northern islands (Forefinger) | ~14,400 | 2,875 |
| Southern islands (Ring, Little, the Outer Isles) | none | 7,190 |
