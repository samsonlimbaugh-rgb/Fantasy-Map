"""Preview what terrain_build.py makes for a small window, without writing any tile.

Usage: python terrain_preview.py NAME CX0 CY0 W H      (canvas map px; output: preview/NAME/)
  t1_relief.png  shaded heights; water tinted by depth (pale = shallow)
  t2_masks.png   the masks over the relief: coast band sand-yellow, behind-beach light brown, lake shore/river cyan,
                 rock (7-9) dark grey, snow white
Colours avoid red/green and blue/purple pairs (the user is colour-blind).
"""
import os, sys
import numpy as np
from PIL import Image
from scipy import ndimage

sys.argv = [sys.argv[0]] + sys.argv[1:]
name, cx0, cy0, w, h_ = sys.argv[1], *map(int, sys.argv[2:6])
sys.argv = sys.argv[:1]
import terrain_build as tb

h, m = tb.build(cx0, cy0, w, h_)
SEA = tb.SEA
OUT = os.path.join(r"C:\Users\samso\Desktop\Kingdom of the Dawn\preview", name)
os.makedirs(OUT, exist_ok=True)

gy, gx = np.gradient(h.astype(np.float32))
shade = np.clip(0.75 + (gx * -1 + gy * -1) / 900.0, 0.25, 1.3)
land = h >= SEA
t = np.clip((h - SEA) / 20000, 0, 1)[..., None]
lc = (np.array([150, 160, 110]) * (1 - t) + np.array([235, 230, 220]) * t) * shade[..., None]
dep = np.clip((SEA - h) / 4000, 0, 1)[..., None]
wc = np.array([150, 215, 225]) * (1 - dep) + np.array([10, 30, 70]) * dep
img = np.where(land[..., None], lc, wc)
Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(os.path.join(OUT, "t1_relief.png"))

o = img.copy()
def lay(mask, col, a=0.85):
    global o
    al = (mask.astype(np.float32) / 255 * a)[..., None]
    o = o * (1 - al) + np.array(col) * al
for k in range(5):
    lay(m[k], (235, 205, 110))
lay(m[5], (180, 140, 90), 0.6)
lay(m[6], (60, 220, 230), 0.7)
for k in (7, 8, 9):
    lay(m[k], (60, 60, 60))
Image.fromarray(np.clip(o, 0, 255).astype(np.uint8)).save(os.path.join(OUT, "t2_masks.png"))
wet = h < SEA
gy, gx = np.gradient(ndimage.gaussian_filter(h.astype(np.float32), 1.5)); sl = np.hypot(gx, gy) * 2
lp = -ndimage.gaussian_laplace(ndimage.gaussian_filter(h.astype(np.float32), 1.5), 4.0)
print("slope p50/90/99", np.percentile(sl[~wet], [50, 90, 99]).round(), "crest p50/90/99", np.percentile(lp[~wet], [50, 90, 99]).round())
print(OUT, "| rock 7 cover on land %.1f%%" % (100 * (m[7][~wet] > 127).mean()),
      "| 8 %.1f%% | 9 %.1f%%" % (100 * (m[8][~wet] > 127).mean(), 100 * (m[9][~wet] > 127).mean()),
      "| water depth p10/50/90", np.percentile(SEA - h[wet], [10, 50, 90]).round() if wet.any() else "-")
