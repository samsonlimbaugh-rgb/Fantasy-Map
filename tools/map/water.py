"""Water textures from the KotD relief (replaces vanilla's Earth-shaped ones).

  python tools/map/water.py .

Reads the 16 tile height PNGs (in_game/gfx/terrain2/decals/heightmap_N_16) and writes
in_game/gfx/map/water/:
  watercolor_rgb_waterspec_a.dds  8192x4096  colour by sea depth (shallow shelf teal, deep ocean dark)
  foam_map.dds                    4096x2048  surf along our coasts + soft noise
  flowmap.dds                     2048x1024  neutral (no Earth currents)
Rerun after the relief changes. DXT5 with a full mip chain, like vanilla.
"""
import io, os, struct, sys
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, zoom

MOD = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
DEC = os.path.join(MOD, "in_game", "gfx", "terrain2", "decals")
OUT = os.path.join(MOD, "in_game", "gfx", "map", "water")
SEA = 5466


def heights(step):
    """Whole-world heights, one sample per `step` decal px (decal = 2 per canvas px)."""
    tw, th = 8192 // step, 4096 // step
    big = np.zeros((4 * th, 4 * tw), np.float32)
    for n in range(1, 17):
        c, r = (n - 1) // 4, (n - 1) % 4
        h = np.array(Image.open(os.path.join(DEC, f"heightmap_{n}_16", f"heightmap_{n}_16_height.png"))).astype(np.float32)
        h = h.reshape(th, step, tw, step).mean(axis=(1, 3))          # box average
        big[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = h
    return big


def noise(shape, seed, scales=(4, 12, 40), weights=(0.25, 0.35, 0.4)):
    rng = np.random.default_rng(seed)
    out = np.zeros(shape, np.float32)
    for s, w in zip(scales, weights):
        g = gaussian_filter(rng.standard_normal(shape).astype(np.float32), s, mode="wrap")
        out += w * g / (g.std() + 1e-9)
    return out


def save_dds(path, rgba):
    """DXT5 with mips: Pillow encodes each level; the levels are joined under one header."""
    levels, im = [], Image.fromarray(rgba, "RGBA")
    while True:
        b = io.BytesIO(); im.save(b, "DDS", pixel_format="DXT5"); levels.append(b.getvalue())
        if im.size == (1, 1):
            break
        im = im.resize((max(1, im.size[0] // 2), max(1, im.size[1] // 2)), Image.LANCZOS)
    hdr = bytearray(levels[0][:128])
    flags = struct.unpack_from("<I", hdr, 8)[0] | 0x20000          # DDSD_MIPMAPCOUNT
    struct.pack_into("<I", hdr, 8, flags)
    struct.pack_into("<I", hdr, 28, len(levels))                    # dwMipMapCount
    caps = struct.unpack_from("<I", hdr, 108)[0] | 0x400008         # COMPLEX | MIPMAP
    struct.pack_into("<I", hdr, 108, caps)
    with open(path, "wb") as f:
        f.write(hdr)
        for d in levels:
            f.write(d[128:])


def ramp(d, stops):
    xs = [s[0] for s in stops]
    return np.stack([np.interp(d, xs, [s[1][i] for s in stops]) for i in range(3)], -1)


def main():
    os.makedirs(OUT, exist_ok=True)

    # colour: 8192x4096 = 4 decal px per sample
    h = heights(4)
    land = h > SEA
    depth = np.clip(SEA - h, 0, None)
    depth = np.where(land, 0, depth)
    dcoast = distance_transform_edt(~land)                            # samples (2 mi each) from land
    var = noise(h.shape, 1)
    # vanilla: shelf by the coast (57,121,115), inland seas (33,97,99), open ocean (8..16, 24..27, 24..30)
    col = ramp(depth, [(0, (60, 126, 119)), (250, (55, 118, 112)), (700, (40, 98, 98)),
                       (1500, (22, 58, 60)), (2600, (12, 30, 32)), (3600, (9, 24, 26))])
    glow = np.exp(-dcoast / 6.0)[..., None]                           # thin bright band right at the shore
    col = col * (1 - 0.25 * glow) + np.array([66, 138, 128]) * 0.25 * glow
    col = col * (1 + 0.06 * var[..., None])
    # drowned land a region pass marks (base/terrain.npz "ghost", 0-255): deep, but lighter, as vanilla's water showed
    # Earth's continents (user, 2026-12-09: the old peninsula "should just be a lighter color")
    T = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "base", "terrain.npz"))
    if "ghost" in T:
        import json
        BX, BY, BW, BH = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "base", "locations.json"),
                                        encoding="utf-8"))["box"]
        gc = np.zeros((8192, 16384), np.float32)
        gc[BY:BY + BH, BX:BX + BW] = T["ghost"].astype(np.float32) / 255.0
        gw = gaussian_filter(gc.reshape(4096, 2, 8192, 2).mean(axis=(1, 3)), 1.5)[..., None] * (~land[..., None])
        col = col * (1 - 0.7 * gw) + np.array([44, 104, 104]) * 0.7 * gw
    col = np.where(land[..., None], np.array([41, 113, 115]), col)    # under land: vanilla's land value
    rgba = np.dstack([np.clip(col, 0, 255).astype(np.uint8), np.full(h.shape, 255, np.uint8)])
    save_dds(os.path.join(OUT, "watercolor_rgb_waterspec_a.dds"), rgba)
    print("watercolor", rgba.shape)

    # foam: 4096x2048 = 8 decal px per sample
    land2 = zoom(land.astype(np.float32), 0.5, order=1) > 0.5
    dc = distance_transform_edt(~land2)
    surf = np.where(land2, 0, 235 * np.exp(-((dc - 0.8) / 0.9) ** 2))
    bg = noise(land2.shape, 2, scales=(3, 8, 20), weights=(0.4, 0.35, 0.25))
    bg = np.clip(8 + 20 * bg, 0, 90)                                 # vanilla: median 8, 95% 70
    f = np.clip(np.maximum(surf, bg), 0, 255).astype(np.uint8)
    rgba = np.dstack([f, f, f, np.full(f.shape, 255, np.uint8)])
    save_dds(os.path.join(OUT, "foam_map.dds"), rgba)
    print("foam", rgba.shape)

    # flow: neutral
    rgba = np.zeros((1024, 2048, 4), np.uint8); rgba[..., 0] = 127; rgba[..., 1] = 127; rgba[..., 2] = 255
    save_dds(os.path.join(OUT, "flowmap.dds"), rgba)
    print("flowmap", rgba.shape)


if __name__ == "__main__":
    main()
