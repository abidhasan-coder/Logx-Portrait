#!/usr/bin/env python3
"""Generate portrait-data.js for the Living ASCII Portrait from a photo.

Usage:  python3 build_portrait_data.py [image] [output_js] [--debug]
Needs:  pip install Pillow numpy scipy
"""
import json, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage as ndi

IMG = next((a for a in sys.argv[1:] if not a.startswith('--') and a.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))), 'portrait.png')
OUT = next((a for a in sys.argv[1:] if a.endswith('.js')), 'portrait-data.js')
DEBUG = '--debug' in sys.argv

RAMP = " .,:;-~=+*!?#%@08&$"
COLS = 240
SRC_W = 1024
R_HAIR, R_FACE, R_EYE_L, R_EYE_R, R_BINDI, R_HAND, R_BODY = 1, 2, 3, 4, 5, 6, 7

im = Image.open(IMG).convert('L')
W0, H0 = im.size
SRC_H = round(SRC_W * H0 / W0)
CELL_W = SRC_W / COLS
CELL_H = CELL_W * 1.345                      # same character aspect as the original build
ROWS = round(SRC_H / CELL_H)
CELL_H = SRC_H / ROWS
print(f'image {W0}x{H0} -> src {SRC_W}x{SRC_H}, grid {COLS}x{ROWS}')

# ---------------------------------------------------------------- polygons
# Hand-placed in a 1456x838 reference frame of the photo; scaled to any size.
REF_W, REF_H = 1456, 838
def P(*pts): return [(x / REF_W, y / REF_H) for x, y in pts]

FACE = P((560,215),(640,190),(720,212),(790,262),(845,325),(880,390),(890,450),(870,510),(830,552),(775,548),(705,512),(655,492),(610,448),(578,395),(552,330),(545,270))
NECK = P((770,545),(830,552),(905,540),(890,620),(850,660),(800,680),(790,610))
HAND = P((488,352),(520,330),(560,360),(600,420),(636,470),(648,515),(628,600),(606,680),(590,740),(565,800),(545,838),(395,838),(425,770),(448,705),(495,645),(522,575),(530,520),(508,470),(490,415))
BODY = P((668,838),(705,760),(760,672),(800,615),(870,548),(960,492),(1060,488),(1150,520),(1250,590),(1330,700),(1385,800),(1456,838))
LEFT_EYE  = ((0.4292, 0.4594), 0.034, 0.030)   # (center), rx, ry in fractions of W / H
RIGHT_EYE = ((0.5200, 0.3840), 0.032, 0.028)
BINDI     = ((0.4363, 0.3377), 0.007, 0.012)

def mask_poly(poly, ss=4):
    m = Image.new('L', (COLS * ss, ROWS * ss), 0)
    ImageDraw.Draw(m).polygon([(x * COLS * ss, y * ROWS * ss) for x, y in poly], fill=255)
    return np.asarray(m.resize((COLS, ROWS), Image.BOX), dtype=np.float32) / 255 > 0.5

def mask_ellipse(c, rx, ry):
    yy, xx = np.mgrid[0:ROWS, 0:COLS]
    fx, fy = (xx + 0.5) / COLS, (yy + 0.5) / ROWS
    return ((fx - c[0]) / rx) ** 2 + ((fy - c[1]) / ry) ** 2 <= 1.0

# ---------------------------------------------------------------- luminance grid
big = np.asarray(im.resize((COLS * 2, ROWS * 2), Image.BOX), dtype=np.float32)
mean = big.reshape(ROWS, 2, COLS, 2).mean(axis=(1, 3))
peak = big.reshape(ROWS, 2, COLS, 2).max(axis=(1, 3))
raw = 0.62 * mean + 0.38 * peak

def sharpen(x, k=0.55, sig=1.6):
    return np.clip(x + k * (x - ndi.gaussian_filter(x, sig)), 0, 255)

# skin / saree: near-linear stretch so shading (nose, cheek, lips, lids) spreads across the whole ramp
tone_skin = np.clip((raw - 30) / (255 - 30), 0, 1) ** 1.22 * 232 + 22
tone_skin = sharpen(tone_skin, 0.80, 1.3)
tone_skin = np.clip(tone_skin, 0, 255)
# hair is nearly black in the photo: lift it, but keep it clearly darker than skin
tone_hair = sharpen(255 * (raw / 255) ** 0.50 * 1.10, 0.9, 1.5)

m_face = mask_poly(FACE) | mask_poly(NECK)
m_hand = mask_poly(HAND)
m_body = mask_poly(BODY)
m_eyeL = mask_ellipse(*LEFT_EYE)
m_eyeR = mask_ellipse(*RIGHT_EYE)
m_bindi = mask_ellipse(*BINDI)
skinlike = m_face | m_hand | m_body | m_eyeL | m_eyeR

yy, xx = np.mgrid[0:ROWS, 0:COLS]
fx, fy = (xx + 0.5) / COLS, (yy + 0.5) / ROWS

# thin dark lines lying over skin / saree are hair strands that should move
thin = (tone_skin < 0.80 * ndi.uniform_filter(tone_skin, 5)) & (raw < 95)
cheek_zone    = m_face & (fx > 0.50) & (fy > 0.30) & (fy < 0.62)
corridor_zone = m_body & (fx > 0.585) & (fx < 0.72) & (fy > 0.58)
hand_zone     = m_hand & (raw < 60)
strand_over   = (thin & (cheek_zone | corridor_zone)) | hand_zone

hair_cell = (~skinlike) | strand_over
THRESH_SKIN, THRESH_HAIR = 44, 50
lum = np.where(hair_cell, tone_hair, tone_skin)
present = np.where(hair_cell, (raw >= 2.5) & (tone_hair >= THRESH_HAIR), tone_skin >= THRESH_SKIN)
present = present | ((m_eyeL | m_eyeR) & (tone_skin >= 24))     # closed lids: keep the dark lash cells
if True:
    lum = np.where((m_eyeL | m_eyeR), tone_skin, lum)

region = np.zeros((ROWS, COLS), np.uint8)
region[present] = R_HAIR
region[present & m_body] = R_BODY
region[present & m_hand] = R_HAND
region[present & m_face] = R_FACE
region[present & m_bindi] = R_BINDI
region[present & m_eyeL] = R_EYE_L
region[present & m_eyeR] = R_EYE_R
region[present & strand_over] = R_HAIR

# ---------------------------------------------------------------- hair attributes
hair = region == R_HAIR
dist_face = ndi.distance_transform_edt(~(m_face | m_hand))      # cells from head/hand
hw = np.clip(dist_face / 42.0, 0, 1)
hw = hw * hw * (3 - 2 * hw)
hw = 0.10 + 0.90 * hw

zone = np.zeros((ROWS, COLS), np.uint8)
cx_head = 0.47
zone[hair & (fy >= 0.24) & (fx < cx_head) & (fy < 0.62)] = 1
zone[hair & (fy >= 0.24) & (fx >= cx_head) & (fy < 0.62)] = 2
zone[hair & (fy >= 0.62) & (fx < cx_head)] = 3
zone[hair & (fy >= 0.62) & (fx >= cx_head)] = 4
crown = hair & (fy < 0.24)
zone[crown] = 0
hw = np.where(zone == 0, np.minimum(hw, 0.38), hw)
hw = np.where(cheek_zone & hair, np.minimum(hw, 0.24), hw)
zone[cheek_zone & hair] = 2

rng = np.random.default_rng(7)
strand = ((xx * 0.55 + yy * 0.14 + rng.random((ROWS, COLS)) * 2.0).astype(int)) % 16

edge = ndi.binary_dilation(~present, structure=ndi.generate_binary_structure(2, 1)) & hair

# ---------------------------------------------------------------- eye local coords
def eye_uv(c, rx, ry):
    u = np.clip(((fx - c[0]) / rx), -1, 1)
    v = np.clip(((fy - c[1]) / ry), -1, 1)
    return u, v
uL, vL = eye_uv(*LEFT_EYE)
uR, vR = eye_uv(*RIGHT_EYE)

# ---------------------------------------------------------------- emit cells
def lum_to_idx(l):
    return int(np.clip(1 + (l - 52) / (255 - 52) * 17.0, 1, 18))

cells = []
order = [(r, c) for r in range(ROWS) for c in range(COLS)]
for r, c in order:
    if not present[r, c]:
        continue
    reg = int(region[r, c]); l = int(round(lum[r, c]))
    idx = lum_to_idx(l)
    if reg == R_HAIR:
        a, b2 = int(round(hw[r, c] * 100)), 0
        cells.append([c, r, idx, l, reg, a, int(strand[r, c]), int(zone[r, c]), 1 if edge[r, c] else 0, 0])
    elif reg in (R_EYE_L, R_EYE_R):
        u, v = (uL[r, c], vL[r, c]) if reg == R_EYE_L else (uR[r, c], vR[r, c])
        cells.append([c, r, idx, l, reg, 0, 0, 0, int(round(u * 100)), int(round(v * 100))])
    else:
        cells.append([c, r, idx, l, reg, 0, 0, 0, 0, 0])

fc = ((0.480, 0.485))
data = {
    "cols": COLS, "rows": ROWS, "srcW": SRC_W, "srcH": SRC_H, "ramp": RAMP,
    "faceCenter": [fc[0], fc[1]],
    "eyes": {
        "left":  {"cx": LEFT_EYE[0][0],  "cy": LEFT_EYE[0][1],  "rx": LEFT_EYE[1],  "ry": LEFT_EYE[2]},
        "right": {"cx": RIGHT_EYE[0][0], "cy": RIGHT_EYE[0][1], "rx": RIGHT_EYE[1], "ry": RIGHT_EYE[2]},
    },
    "cells": cells,
}
with open(OUT, 'w') as f:
    f.write(f'// Auto-generated from portrait photo ({COLS}x{ROWS} grid)\n')
    f.write('window.PORTRAIT_DATA = ' + json.dumps(data, separators=(',', ':')) + ';\n')
counts = {k: int((region[present] == k).sum()) for k in range(1, 8)}
print('cells', len(cells), 'regions', counts, '->', OUT)

# ---------------------------------------------------------------- debug previews
if DEBUG:
    from PIL import ImageFont
    S = 8
    colors = {R_HAIR:(120,160,255), R_FACE:(255,200,120), R_EYE_L:(255,60,60), R_EYE_R:(255,60,60),
              R_BINDI:(255,0,255), R_HAND:(120,255,140), R_BODY:(255,255,120)}
    ov = Image.new('RGB', (COLS * S, ROWS * S), (0, 0, 0))
    d = ImageDraw.Draw(ov)
    for cell in cells:
        c, r, idx, l, reg = cell[:5]
        col = colors[reg]; k = 0.35 + 0.65 * l / 255
        d.rectangle([c*S, r*S, c*S+S-1, r*S+S-1], fill=tuple(int(v*k) for v in col))
    ov.save('debug_regions.png')

    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', 13)
    cw, chh = 8, int(8 * 1.345)
    pv = Image.new('RGB', (COLS * cw, ROWS * chh + 10), (0, 0, 0))
    d = ImageDraw.Draw(pv)
    for cell in cells:
        c, r, idx, l = cell[:4]
        v = int(40 + l * 0.85)
        d.text((c * cw, r * chh), RAMP[idx], fill=(v, v, min(255, v + 4)), font=font)
    pv.save('debug_ascii.png')
    print('wrote debug_regions.png, debug_ascii.png')
