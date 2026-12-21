#!/usr/bin/env python3
"""Offline check that a V6 world keeps every physics-relevant element of V5.

Compares, per model: pose, static flag, every <collision> (pose + geometry),
<inertial>; per actor: the waypoint script. Visual-only additions are
reported, not failed. Usage: compare_physics.py <v5 lawn.sdf> <v6 lawn.sdf>
"""
import sys
import xml.etree.ElementTree as et


def canon(e):
    return et.tostring(e, encoding='unicode').replace(' ', '').replace('\n', '')


def physics(path):
    w = et.parse(path).find('world')
    out = {}
    for m in w.iter('model'):
        cols = sorted((c.get('name'), canon(c)) for c in m.iter('collision'))
        ine = [canon(i) for i in m.iter('inertial')]
        out['model:' + m.get('name')] = (m.findtext('pose'), m.findtext('static'), cols, ine)
    for a in w.findall('actor'):
        out['actor:' + a.get('name')] = [canon(x) for x in a.iter('waypoint')]
    for inc in w.findall('include'):
        out['include:' + inc.findtext('name')] = (inc.findtext('uri'), inc.findtext('pose'))
    out['physics'] = canon(w.find('physics'))
    out['plugins'] = sorted(canon(p) for p in w.findall('plugin'))
    return out


def main(a, b):
    A, B = physics(a), physics(b)
    bad = 0
    removed_tiles = [k for k in A if k.startswith('model:grass_tile_') and k not in B]
    if removed_tiles:   # V6 boundary margin: visual-only tiles (no collision) removed
        assert all(not A[k][2] for k in removed_tiles)
        print(f'{len(removed_tiles)} boundary grass tiles removed (visual-only, no collision)')
    for k, v in A.items():
        if k in removed_tiles:
            continue
        if k not in B:
            print('MISSING in V6:', k)
            bad += 1
        elif B[k] != v:
            print('CHANGED:', k)
            bad += 1
    added = [k for k in B if k not in A]
    phys_added = [k for k in added if k.startswith('model:') and B[k][2]]
    print(f'{len(A)} V5 entries checked, {bad} changed/missing; '
          f'{len(added)} V6 additions ({len(phys_added)} with collision: {phys_added})')
    print('V6 additions:', ', '.join(added))
    return 1 if bad or phys_added else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2]))
