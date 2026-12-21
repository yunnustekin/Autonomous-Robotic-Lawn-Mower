#!/usr/bin/env python3
"""V6 offline check: boundary margin, eligible patches, long growth, stations.

Uses the real map, layout and mission.yaml growth parameters (seed 7).
Simulates 3 h of growth WITHOUT mowing (worst case) and verifies that no
boundary-ring patch ever becomes a target; checks both pre-dock poses are free.
"""
import math
import os
import sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src', 'lawn_mower_mission'))
from lawn_mower_mission.grass_model import GrassField  # noqa: E402

nav = os.path.join(ROOT, 'src', 'lawn_mower_navigation')
raw = open(os.path.join(nav, 'maps', 'lawn.pgm'), 'rb').read().split(b'\n', 4)
w, h = map(int, raw[2].split())
img = np.frombuffer(raw[4], np.uint8).reshape(h, w)[::-1]
occ = np.where(img == 0, 100, np.where(img == 205, -1, 0))
RES, OX, OY = 0.05, -16.0, -11.0
lay = yaml.safe_load(open(os.path.join(ROOT, 'src/lawn_mower_mission/config/layout.yaml')))
gm = yaml.safe_load(open(os.path.join(ROOT, 'src/lawn_mower_mission/config/mission.yaml')))
P = gm['grass_manager']['ros__parameters']
ko = lay['grass_manager']['ros__parameters']['keep_out']
ko = [tuple(ko[i:i + 3]) for i in range(0, len(ko), 3)]


def field(b):
    f = GrassField(-15, 15, -10, 10, cell_size=P['cell_size'], patch_size=P['patch_size'],
                   max_height=P['max_height'], cut_height=P['cut_height'],
                   base_growth=P['base_growth'], hotspot_rate=P['hotspot_rate'],
                   hotspot_growth=P['hotspot_growth'], hotspot_sigma=P['hotspot_sigma'],
                   seed=P['seed'])
    f.mask_from_occupancy(occ, RES, OX, OY, clearance=P['obstacle_clearance'], keep_out=ko,
                          boundary_patches=b)
    return f


ok = True
v5, v6 = field(0), field(P['boundary_patches'])
n5, n6 = int(v5.patch_valid().sum()), int(v6.patch_valid().sum())
print(f'valid patches: without margin {n5}, with margin {n6} (removed {n5 - n6})')
print(f'mowable area: {v5.mowable.sum() * 0.25:.2f} m2 -> {v6.mowable.sum() * 0.25:.2f} m2')
ring = {(i, j) for j in range(v6.py) for i in range(v6.px)
        if i in (0, v6.px - 1) or j in (0, v6.py - 1)}
bad_valid = [p for p in ring if v6.patch_valid()[p[1], p[0]]]
print('boundary patches still valid:', bad_valid)
ok &= not bad_valid
seeded = v6.seed_overgrown(P['initial_overgrown_patches'])
print('initial overgrown:', seeded, '-> on boundary:', [s for s in seeded if s in ring])
ok &= not [s for s in seeded if s in ring]
first, hit = None, []
for k in range(3 * 3600):
    v6.grow(1.0)
    if k % 60 == 59:
        t = v6.overgrown_patches(P['overgrown_threshold'])
        hit += [(p[0], p[1]) for p in t if (p[0], p[1]) in ring]
        if k == 3599:
            first = len(t)
print(f'targets after 1 h without mowing: {first}; after 3 h: {len(t)}; '
      f'boundary targets ever: {len(hit)}')
ok &= not hit


def free(x, y, r):
    k = int(math.ceil(r / RES))
    gx, gy = int((x - OX) / RES), int((y - OY) / RES)
    win = occ[max(0, gy - k):gy + k + 1, max(0, gx - k):gx + k + 1]
    return not ((win >= 50) | (win < 0)).any()


mm = lay['mission_manager']['ros__parameters']
for st in ('charger_predock', 'unloader_predock'):
    x, y, _ = mm[st]
    f = free(x, y, 0.45)
    print(f'{st} ({x:.2f}, {y:.2f}) free with 0.45 m clearance: {f}')
    ok &= f
print('RESULT', 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
