#!/usr/bin/env python3
"""V6 procedural visual assets (original work, numpy + OpenCV only).

Writes OBJ/MTL meshes and PNG textures for the park world and the robot.
Everything is visual only: collision geometry, the Nav2 map and the sensor
frames are produced by generate_world.py / the URDF exactly as in V5.

Rules respected by every asset (see CLAUDE_VISUAL_UPGRADE_04.md):
  * inside the fence, anything crossing the LiDAR plane (z = 0.30 m) keeps the
    footprint of its V5 collision / map shape, so scans and the map agree;
  * nothing is placed in front of the ArUco markers;
  * robot visuals stay below z = 0.28 m (LiDAR at 0.30 m) except the LiDAR
    housing itself (radius 0.045 m < range_min 0.12 m) and stay behind the
    camera lens plane.

Usage: python3 tools/generate_assets.py   (also called by generate_world.py)
"""
import math
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARK = os.path.join(ROOT, 'src', 'lawn_mower_gazebo', 'models', 'park_assets')
ROBOT = os.path.join(ROOT, 'src', 'lawn_mower_description', 'meshes')
RNG = np.random.default_rng(48)


# ------------------------------------------------------------------ textures
def _noise(n, scales=(4, 8, 16, 32), seed=0):
    r = np.random.default_rng(seed)
    out = np.zeros((n, n), np.float32)
    for k, s in enumerate(scales):
        g = r.random((s, s)).astype(np.float32)
        g = np.tile(g, (3, 3))                           # seamless
        big = cv2.resize(g, (3 * n, 3 * n), interpolation=cv2.INTER_CUBIC)[n:2 * n, n:2 * n]
        out += big / (k + 1)
    out -= out.min()
    return out / max(out.max(), 1e-6)


def _save(path, img):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, img)


def _colorize(t, c0, c1):
    c0, c1 = np.array(c0, np.float32), np.array(c1, np.float32)      # BGR
    return (c0[None, None] * (1 - t[..., None]) + c1[None, None] * t[..., None]).clip(0, 255)


def tex_lawn(n=512, seed=1, base=((75, 170, 105), (115, 215, 155))):
    """Short mowed lawn: green noise + fine blade streaks (seamless)."""
    t = _noise(n, seed=seed)
    img = _colorize(t, *base)
    r = np.random.default_rng(seed + 10)
    for _ in range(9000):                                 # tiny blade strokes
        x, y = r.integers(0, n, 2)
        L = r.integers(3, 9)
        a = r.normal(-1.57, 0.35)
        c = img[y, x] * r.uniform(0.75, 1.3)
        x2, y2 = int(x + L * math.cos(a)), int(y + L * math.sin(a))
        for dx in (-n, 0, n):
            for dy in (-n, 0, n):
                cv2.line(img, (x + dx, y + dy), (x2 + dx, y2 + dy), c.tolist(), 1, cv2.LINE_AA)
    return img.astype(np.uint8)


def tex_tall_grass(w=256, h=256):
    """Blade texture: dark base -> lighter yellow-green tips (v = 0 at base)."""
    v = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None] * np.ones((1, w), np.float32)
    col = _noise(w, scales=(8, 32, 64), seed=5)[0:1].repeat(h, 0)
    t = (0.65 * v + 0.35 * col).clip(0, 1)
    img = _colorize(t, (10, 45, 15), (35, 120, 60))     # V6.1: darker than the lawn
    return img.astype(np.uint8)


def tex_grass_mat(n=256):
    """Dark dense undergrowth seen between the tall blades."""
    return tex_lawn(n, seed=31, base=((8, 40, 14), (25, 85, 40)))


def tex_rubber(n=512):
    t = _noise(n, scales=(16, 64, 128), seed=3)
    img = _colorize(t, (40, 55, 140), (60, 85, 175))       # terracotta (BGR)
    speck = RNG.random((n, n)) > 0.985
    img[speck] = (img[speck] * 0.6)
    return img.astype(np.uint8)


def tex_pavers(n=512, tile=64):
    t = _noise(n, scales=(8, 32, 64), seed=4)
    img = _colorize(t, (150, 155, 160), (190, 195, 198))
    for k in range(0, n, tile):                               # joints
        img[k:k + 2, :] *= 0.65
        off = (tile // 2) * ((k // tile) % 2)
        for j in range(off, n + off, tile * 2):
            img[k:k + tile, j % n:(j % n) + 2] *= 0.65
    return img.astype(np.uint8)


def tex_stone(n=512):
    t = _noise(n, scales=(4, 16, 64), seed=6)
    img = _colorize(t, (120, 130, 140), (175, 185, 195))
    r = np.random.default_rng(6)
    y = 0
    while y < n:                                               # irregular courses
        hgt = int(r.integers(48, 80))
        cv2.line(img, (0, y), (n, y), (90, 95, 100), 3)
        x = int(r.integers(0, 60))
        while x < n:
            cv2.line(img, (x, y), (x, min(n, y + hgt)), (90, 95, 100), 3)
            x += int(r.integers(70, 130))
        y += hgt
    return img.astype(np.uint8)


def tex_wood(n=256):
    y = np.arange(n, dtype=np.float32)[:, None]
    grain = (np.sin(y * 0.35 + 6 * _noise(n, scales=(4, 8), seed=7)) + 1) / 2
    img = _colorize(grain * 0.6 + 0.4 * _noise(n, seed=8), (35, 70, 115), (70, 120, 170))
    for k in range(0, n, n // 4):
        img[k:k + 2] *= 0.55                                   # plank gaps
    return img.astype(np.uint8)


def tex_bark(n=256):
    x = np.arange(n, dtype=np.float32)[None, :]
    t = (np.sin(x * 0.25 + 8 * _noise(n, scales=(2, 4, 8), seed=9)) + 1) / 2
    img = _colorize(0.6 * t + 0.4 * _noise(n, seed=10), (25, 40, 55), (60, 85, 105))
    return img.astype(np.uint8)


def tex_leaves(n=256, seed=11, c0=(25, 85, 35), c1=(60, 160, 90)):
    img = _colorize(_noise(n, seed=seed), c0, c1)
    r = np.random.default_rng(seed)
    for _ in range(2500):                                      # leaf blobs
        x, y = (int(a) for a in r.integers(0, n, 2))
        c = (img[y, x] * r.uniform(0.7, 1.35)).tolist()
        cv2.ellipse(img, (x, y), (int(r.integers(2, 6)), int(r.integers(1, 4))),
                    float(r.uniform(0, 180)), 0, 360, c, -1, cv2.LINE_AA)
    return img.astype(np.uint8)


def tex_blanket(n=256, c=(60, 60, 190)):
    img = np.full((n, n, 3), 235, np.float32)
    s = n // 8
    for i in range(8):
        for j in range(8):
            if (i + j) % 2 == 0:
                img[i * s:(i + 1) * s, j * s:(j + 1) * s] = c
            elif i % 2 == 0:
                img[i * s:(i + 1) * s, j * s:(j + 1) * s] = np.array(c) * 0.5 + 117
    img *= (0.9 + 0.1 * _noise(n, scales=(32, 64), seed=12))[..., None]
    return img.clip(0, 255).astype(np.uint8)


def tex_mulch(n=256):
    img = _colorize(_noise(n, scales=(16, 64, 128), seed=13), (25, 45, 70), (45, 75, 105))
    r = np.random.default_rng(13)
    for _ in range(500):                                       # flowers
        x, y = (int(a) for a in r.integers(0, n, 2))
        c = [(60, 60, 220), (40, 200, 240), (200, 120, 220), (230, 230, 240)][int(r.integers(0, 4))]
        cv2.circle(img, (x, y), int(r.integers(2, 4)), c, -1, cv2.LINE_AA)
    return img.astype(np.uint8)


def tex_label(lines, w=1024, h=256, bg=(30, 30, 30), fg=(255, 255, 255), accent=None,
              bolt=False):
    """Sign / decal texture with original text (Hershey fonts)."""
    img = np.full((h, w, 3), bg, np.uint8)
    if accent is not None:
        cv2.rectangle(img, (0, h - h // 8), (w, h), accent, -1)
    y = 0
    x0 = int(h * 0.9) if bolt else int(w * 0.05)
    if bolt:                                                   # lightning symbol
        s = h / 256.0
        pts = np.array([[120, 20], [60, 140], [110, 140], [80, 236], [190, 100], [135, 100],
                        [170, 20]], np.float32) * s
        cv2.fillPoly(img, [pts.astype(np.int32)], accent or (60, 200, 80), cv2.LINE_AA)
    for text, scale, thick in lines:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
        y += th + int(h * 0.08)
        cv2.putText(img, text, (x0, y), cv2.FONT_HERSHEY_DUPLEX, scale, fg, thick, cv2.LINE_AA)
    return img


def tex_chevron(n=256):
    img = np.full((n, n, 3), (45, 45, 45), np.uint8)
    for k in range(-n, n, 64):
        pts = np.array([[k, n], [k + 32, n], [k + 32 + n // 2, n // 2], [k + 32, 0], [k, 0],
                        [k + n // 2, n // 2]], np.int32)
        cv2.fillPoly(img, [pts], (40, 200, 240))
    return img


# -------------------------------------------------------------------- meshes
class Mesh:
    """Minimal OBJ writer with materials and explicit normals."""

    def __init__(self):
        self.v, self.vt, self.vn = [], [], []
        self.faces = {}                     # material -> list of faces
        self._idx = {}

    def _add(self, arr, p):
        key = (id(arr),) + tuple(round(float(a), 4) for a in p)   # share duplicates
        idx = self._idx.get(key)
        if idx is None:
            arr.append(key[1:])
            idx = self._idx[key] = len(arr)
        return idx

    def tri(self, mat, ps, uvs, ns):
        f = []
        for p, uv, n in zip(ps, uvs, ns):
            f.append((self._add(self.v, p), self._add(self.vt, uv), self._add(self.vn, n)))
        self.faces.setdefault(mat, []).append(f)

    def quad(self, mat, ps, uvs=((0, 0), (1, 0), (1, 1), (0, 1)), n=None, both=False):
        ps = [np.asarray(p, float) for p in ps]
        if n is None:
            n = np.cross(ps[1] - ps[0], ps[2] - ps[0])
            n = n / (np.linalg.norm(n) + 1e-12)
        self.tri(mat, [ps[0], ps[1], ps[2]], [uvs[0], uvs[1], uvs[2]], [n] * 3)
        self.tri(mat, [ps[0], ps[2], ps[3]], [uvs[0], uvs[2], uvs[3]], [n] * 3)
        if both:
            self.quad(mat, ps[::-1], uvs[::-1], -np.asarray(n))

    def box(self, mat, c, size, yaw=0.0, uv=1.0, skip=()):
        cx, cy, cz = c
        sx, sy, sz = (a / 2 for a in size)
        cy_, sy_ = math.cos(yaw), math.sin(yaw)

        def P(x, y, z):
            return (cx + x * cy_ - y * sy_, cy + x * sy_ + y * cy_, cz + z)
        faces = {
            '+z': [(-sx, -sy, sz), (sx, -sy, sz), (sx, sy, sz), (-sx, sy, sz)],
            '-z': [(-sx, sy, -sz), (sx, sy, -sz), (sx, -sy, -sz), (-sx, -sy, -sz)],
            '+x': [(sx, -sy, -sz), (sx, sy, -sz), (sx, sy, sz), (sx, -sy, sz)],
            '-x': [(-sx, sy, -sz), (-sx, -sy, -sz), (-sx, -sy, sz), (-sx, sy, sz)],
            '+y': [(sx, sy, -sz), (-sx, sy, -sz), (-sx, sy, sz), (sx, sy, sz)],
            '-y': [(-sx, -sy, -sz), (sx, -sy, -sz), (sx, -sy, sz), (-sx, -sy, sz)],
        }
        for k, q in faces.items():
            if k in skip:
                continue
            a = np.array(q[1]) - np.array(q[0])
            b = np.array(q[3]) - np.array(q[0])
            la, lb = np.linalg.norm(a) / uv, np.linalg.norm(b) / uv
            self.quad(mat, [P(*p) for p in q], ((0, 0), (la, 0), (la, lb), (0, lb)))

    def cylinder(self, mat, p0, p1, r0, r1, seg=12, caps=True, uv=1.0):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        ax = p1 - p0
        L = np.linalg.norm(ax)
        ax /= L
        tmp = np.array([1.0, 0, 0]) if abs(ax[0]) < 0.9 else np.array([0, 1.0, 0])
        u = np.cross(ax, tmp)
        u /= np.linalg.norm(u)
        w = np.cross(ax, u)
        for k in range(seg):
            a0, a1 = 2 * math.pi * k / seg, 2 * math.pi * (k + 1) / seg
            d0 = u * math.cos(a0) + w * math.sin(a0)
            d1 = u * math.cos(a1) + w * math.sin(a1)
            q = [p0 + d0 * r0, p0 + d1 * r0, p1 + d1 * r1, p1 + d0 * r1]
            uvs = ((k / seg * uv * 3, 0), ((k + 1) / seg * uv * 3, 0),
                   ((k + 1) / seg * uv * 3, L * uv), (k / seg * uv * 3, L * uv))
            self.tri(mat, q[:3], uvs[:3], [d0, d1, d1])
            self.tri(mat, [q[0], q[2], q[3]], [uvs[0], uvs[2], uvs[3]], [d0, d1, d0])
            if caps:
                self.tri(mat, [p1, q[3], q[2]], [(.5, .5), (0, 0), (1, 0)], [ax] * 3)
                self.tri(mat, [p0, q[1], q[0]], [(.5, .5), (0, 0), (1, 0)], [-ax] * 3)

    def blob(self, mat, c, r, sub=2, rough=0.25, seed=0, squash=0.8):
        """Organic foliage cluster: displaced icosphere with smooth normals."""
        t = (1 + 5 ** .5) / 2
        verts = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
                 (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
        verts = [np.array(v, float) / np.linalg.norm(v) for v in verts]
        faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
                 (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
                 (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
        for _ in range(sub):
            cache, nf = {}, []

            def mid(a, b):
                k = (min(a, b), max(a, b))
                if k not in cache:
                    m = verts[a] + verts[b]
                    verts.append(m / np.linalg.norm(m))
                    cache[k] = len(verts) - 1
                return cache[k]
            for a, b, cc in faces:
                ab, bc, ca = mid(a, b), mid(b, cc), mid(cc, a)
                nf += [(a, ab, ca), (b, bc, ab), (cc, ca, bc), (ab, bc, ca)]
            faces = nf
        rr = np.random.default_rng(seed)
        bumps = [(rr.normal(size=3), rr.uniform(0.6, 1.4)) for _ in range(6)]
        pos = []
        for v in verts:
            d = 1.0 + rough * sum(math.sin(k * np.dot(v, b / np.linalg.norm(b)) * 3) for b, k in bumps) / 6
            pos.append(np.asarray(c) + v * r * d * np.array([1, 1, squash]))
        for a, b, cc in faces:
            ps = [pos[a], pos[b], pos[cc]]
            uvs = [((verts[i][0] + 1) * 1.5, (verts[i][2] + 1) * 1.5) for i in (a, b, cc)]
            self.tri(mat, ps, uvs, [verts[a], verts[b], verts[cc]])

    def write(self, path, mtl):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        name = os.path.splitext(os.path.basename(path))[0]
        with open(path, 'w') as f:
            f.write(f'# ME48B V6 procedural asset (original)\nmtllib {name}.mtl\n')
            f.writelines('v %.4f %.4f %.4f\n' % p for p in self.v)
            f.writelines('vt %.4f %.4f\n' % p for p in self.vt)
            f.writelines('vn %.4f %.4f %.4f\n' % p for p in self.vn)
            for m, fs in self.faces.items():
                f.write(f'usemtl {m}\n')
                for face in fs:
                    f.write('f ' + ' '.join(f'{a}/{b}/{c}' for a, b, c in face) + '\n')
        with open(os.path.join(os.path.dirname(path), f'{name}.mtl'), 'w') as f:
            for m in self.faces:
                spec = mtl[m]
                f.write(f'newmtl {m}\nKa 0.3 0.3 0.3\nKs 0.05 0.05 0.05\nNs 10\nd 1.0\n')
                if isinstance(spec, str):
                    f.write(f'Kd 1 1 1\nmap_Kd {spec}\n\n')
                else:
                    f.write('Kd %.3f %.3f %.3f\n\n' % tuple(spec))
        return sum(len(fs) for fs in self.faces.values())


# --------------------------------------------------------------- generators
def rounded_ring(lawn, d, n_arc=8):
    """Closed polyline of the lawn rectangle offset by d (rounded corners)."""
    x0, x1, y0, y1 = lawn
    pts = []
    for cx, cy, a0 in ((x1, y0, -90), (x1, y1, 0), (x0, y1, 90), (x0, y0, 180)):
        for k in range(n_arc + 1):
            a = math.radians(a0 + 90 * k / n_arc)
            pts.append((cx + d * math.cos(a), cy + d * math.sin(a)))
    return pts


def ring_strip(m, mat, lawn, d0, d1, z, tile):
    a, b = rounded_ring(lawn, d0), rounded_ring(lawn, d1)
    s = 0.0
    for k in range(len(a)):
        k2 = (k + 1) % len(a)
        seg = math.dist(b[k], b[k2])
        u0, u1 = s / tile, (s + seg) / tile
        v1 = (d1 - d0) / tile
        m.quad(mat, [(*a[k2], z), (*a[k], z), (*b[k], z), (*b[k2], z)],
               ((u1, 0), (u0, 0), (u0, v1), (u1, v1)), n=(0, 0, 1))
        s += seg


def grass_tile_mesh(size=2.04, thick=0.15, blades=1500, seed=21):
    """2 x 2 m tall-grass patch: thin double-sided blades from z=-t/2 (base,
    hidden below ground) to a top close to +t/2 = the patch height."""
    m = Mesh()
    r = np.random.default_rng(seed)
    h2 = thick / 2
    for _ in range(blades):
        x, y = r.uniform(-size / 2, size / 2, 2)
        top = h2 - abs(r.normal(0, 0.012))
        a = r.uniform(0, math.pi)
        w = r.uniform(0.016, 0.030)
        lean = r.normal(0, 0.02, 2)
        dx, dy = w * math.cos(a), w * math.sin(a)
        p0, p1 = (x - dx, y - dy, -h2), (x + dx, y + dy, -h2)
        p2 = (x + lean[0], y + lean[1], top)
        n = (-math.sin(a), math.cos(a), 0.3)
        u = r.uniform(0, 1)
        m.tri('blade', [p0, p1, p2], [(u, 0), (u + .02, 0), (u + .01, 1)], [n] * 3)
        m.tri('blade', [p1, p0, p2], [(u + .02, 0), (u, 0), (u + .01, 1)],
              [(-n[0], -n[1], n[2])] * 3)
    # dark undergrowth mat 6 cm below the blade tips (exactly 2.0 m: no gaps,
    # no overlap). Hidden tiles (top at -0.010 m) put it 7 cm below ground.
    zm = h2 - 0.06
    m.quad('mat', [(-1.0, -1.0, zm), (1.0, -1.0, zm), (1.0, 1.0, zm), (-1.0, 1.0, zm)],
           ((0, 0), (2, 0), (2, 2), (0, 2)), n=(0, 0, 1))
    return m


def tree_mesh(r, seed, height=1.0):
    """Trunk keeps radius r up to 0.7 m (LiDAR plane 0.30 m = map circle)."""
    m = Mesh()
    rr = np.random.default_rng(seed)
    m.cylinder('bark', (0, 0, 0), (0, 0, 0.7), r, r, seg=16, caps=False)
    top = 2.4 * height
    m.cylinder('bark', (0, 0, 0.7), (0.05, 0.03, top), r, r * 0.55, seg=14)
    canopy = []
    for k in range(4):                                        # branches
        a = k * math.pi / 2 + rr.uniform(-0.4, 0.4)
        z0 = top * rr.uniform(0.7, 0.9)
        L = rr.uniform(0.9, 1.4) * height
        end = (L * math.cos(a), L * math.sin(a), z0 + rr.uniform(0.5, 0.9) * height)
        m.cylinder('bark', (0, 0, z0), end, r * 0.28, r * 0.10, seg=8)
        canopy.append(end)
    canopy.append((0.05, 0.03, top + 0.6 * height))
    R = (4 * r + 0.3) * height
    for k, c in enumerate(canopy):
        m.blob('leaf' if k % 2 else 'leaf2', c, R * rr.uniform(0.55, 0.75), sub=2,
               rough=0.35, seed=seed * 10 + k)
    for k in range(3):                                         # filler clusters
        a = rr.uniform(0, 2 * math.pi)
        c = (0.7 * R * math.cos(a), 0.7 * R * math.sin(a), top + rr.uniform(0.0, 0.8) * height)
        m.blob('leaf2', c, R * 0.5, sub=1, rough=0.3, seed=seed * 10 + 7 + k)
    return m


def bench(m, x, y, yaw, length=2.0, depth=0.6, seat=0.45, apron=True):
    c, s = math.cos(yaw), math.sin(yaw)

    def P(lx, ly):
        return (x + lx * c - ly * s, y + lx * s + ly * c)
    for k in range(4):                                         # seat slats
        ly = -depth / 2 + depth * (k + 0.5) / 4
        m.box('wood', (*P(0, ly), seat - 0.02), (length, depth / 4 - 0.02, 0.04), yaw, uv=0.5)
    for lx in (-length / 2 + 0.03, length / 2 - 0.03):         # cast iron end supports
        m.box('metal', (*P(lx, 0), seat / 2), (0.06, depth, seat - 0.04), yaw)
    if apron:   # side aprons through the LiDAR plane keep the V5 box outline
        for ly in (-depth / 2 + 0.015, depth / 2 - 0.015):
            m.box('wood', (*P(0, ly), 0.31), (length, 0.03, 0.12), yaw, uv=0.5)


def build_robot():
    """Visual shell of the mower in base_link coordinates (axle centre)."""
    m = Mesh()
    # lower black chassis (z -0.05..0.03), chamfered by a narrower top band
    m.box('chassis', (0, 0, -0.01), (0.60, 0.40, 0.08))
    # yellow upper shell (z 0.03..0.13) + chamfer band (0.13..0.15)
    m.box('yellow', (0, 0, 0.08), (0.60, 0.40, 0.10), skip=('+z',))
    for (a, b, c_, d) in [((0.30, -0.20), (0.30, 0.20), (0.26, 0.16), (0.26, -0.16)),
                          ((0.30, 0.20), (-0.30, 0.20), (-0.26, 0.16), (0.26, 0.16)),
                          ((-0.30, 0.20), (-0.30, -0.20), (-0.26, -0.16), (-0.26, 0.16)),
                          ((-0.30, -0.20), (0.30, -0.20), (0.26, -0.16), (-0.26, -0.16))]:
        m.quad('yellow', [(*a, 0.13), (*b, 0.13), (*c_, 0.15), (*d, 0.15)])
    # charcoal top deck with ME48B decal
    m.box('charcoal', (0, 0, 0.155), (0.52, 0.32, 0.01))
    m.quad('decal_top', [(-0.22, 0.13, 0.1605), (-0.22, -0.13, 0.1605), (0.18, -0.13, 0.1605),
                         (0.18, 0.13, 0.1605)], ((0, 1), (0, 0), (1, 0), (1, 1)))
    # side decals (ME48B / AUTONOMOUS PARK MAINTENANCE)
    for sgn in (1, -1):
        y = 0.2006 * sgn
        q = [(-0.28, y, 0.102), (0.28, y, 0.102), (0.28, y, 0.128), (-0.28, y, 0.128)]
        if sgn > 0:                       # face outwards, text left-to-right
            q = [q[1], q[0], q[3], q[2]]
        m.quad('decal_strip', q, ((0, 0), (1, 0), (1, 1), (0, 1)))
    # rear grass bin (inside the body outline)
    m.box('bin', (-0.235, 0, 0.17), (0.12, 0.30, 0.03))
    m.box('metal', (-0.29, 0, 0.17), (0.015, 0.20, 0.015))        # handle
    # front bumper strip and status lights (green front, amber corners)
    m.box('rubber', (0.296, 0, 0.0), (0.012, 0.40, 0.05))
    for y in (0.15, -0.15):
        m.box('led_green', (0.302, y, 0.105), (0.006, 0.05, 0.012))
        m.box('led_amber', (-0.302, y, 0.105), (0.006, 0.05, 0.012))
    # camera hood (behind the lens plane x = 0.31, outside the 60 deg FOV)
    m.box('charcoal', (0.28, 0, 0.145), (0.05, 0.09, 0.008))
    for y in (0.044, -0.044):
        m.box('charcoal', (0.28, y, 0.12), (0.05, 0.008, 0.05))
    # LiDAR pedestal (top 0.175 < sensor 0.20; housing is the lidar_link visual)
    m.cylinder('charcoal', (0.10, 0, 0.16), (0.10, 0, 0.175), 0.05, 0.05, seg=20)
    # emergency stop (top at 0.18 base = 0.28 m above ground)
    m.cylinder('yellow', (-0.20, 0.10, 0.16), (-0.20, 0.10, 0.168), 0.035, 0.035, seg=20)
    m.cylinder('estop', (-0.20, 0.10, 0.168), (-0.20, 0.10, 0.18), 0.024, 0.026, seg=20)
    # blade enclosure skirts (front/rear, outside the blade circle r = 0.22)
    for x in (0.265, -0.265):
        m.box('chassis', (x, 0, -0.0575), (0.012, 0.36, 0.015))
    # rear decal
    m.quad('decal_rear', [(-0.3006, 0.17, 0.045), (-0.3006, -0.17, 0.045),
                          (-0.3006, -0.17, 0.12), (-0.3006, 0.17, 0.12)])
    return m


def build_tire():
    m = Mesh()
    seg = 36
    for k in range(seg):                                           # treaded tyre
        a0, a1 = 2 * math.pi * k / seg, 2 * math.pi * (k + 1) / seg
        r = 0.100 if k % 2 == 0 else 0.094
        p = [(r * math.cos(a0), r * math.sin(a0), -0.025), (r * math.cos(a1), r * math.sin(a1), -0.025),
             (r * math.cos(a1), r * math.sin(a1), 0.025), (r * math.cos(a0), r * math.sin(a0), 0.025)]
        n = (math.cos((a0 + a1) / 2), math.sin((a0 + a1) / 2), 0)
        m.quad('tyre', p, n=n)
    m.cylinder('tyre', (0, 0, -0.024), (0, 0, 0.024), 0.094, 0.094, seg=36)
    m.cylinder('hub', (0, 0, -0.026), (0, 0, 0.026), 0.055, 0.055, seg=24)
    m.cylinder('hubcap', (0, 0, -0.028), (0, 0, 0.028), 0.022, 0.022, seg=12)
    return m


# ------------------------------------------------------- park furniture (V6)
def _xf(x, y, yaw):
    c, s_ = math.cos(yaw), math.sin(yaw)
    return lambda lx, ly: (x + lx * c - ly * s_, y + lx * s_ + ly * c)


def ring_wall(m, mat, lawn, d, z0, z1, tile=1.0):
    """Vertical band along the rounded ring at offset d (faces outwards)."""
    a = rounded_ring(lawn, d)
    s = 0.0
    for k in range(len(a)):
        p0, p1 = a[k], a[(k + 1) % len(a)]
        seg = math.dist(p0, p1)
        m.quad(mat, [(*p0, z0), (*p1, z0), (*p1, z1), (*p0, z1)],
               ((s / tile, 0), ((s + seg) / tile, 0), ((s + seg) / tile, (z1 - z0) / tile),
                (s / tile, (z1 - z0) / tile)))
        s += seg


def hedge_ring(m, lawn, d0, d1, h):
    ring_strip(m, 'hedge', lawn, d0, d1, h, 0.8)
    ring_wall(m, 'hedge', lawn, d1, 0.0, h, 0.8)
    a = rounded_ring(lawn, d0)              # inner face (towards the wall)
    for k in range(len(a)):
        p0, p1 = a[k], a[(k + 1) % len(a)]
        m.quad('hedge', [(*p1, 0.0), (*p0, 0.0), (*p0, h), (*p1, h)])


def track_lines(m, lawn, ds, w=0.05, z=0.016):
    for d in ds:
        ring_strip(m, 'line', lawn, d - w / 2, d + w / 2, z, 1.0)


def stone_wall(m, segs, h, t):
    """Boundary wall visual = exact V5 fence boxes + capstone above 0.55 m."""
    for (cx, cy, yaw, sx, sy) in segs:
        m.box('stone', (cx, cy, h / 2 - 0.02), (sx, sy, h - 0.04), yaw, uv=0.8)
        m.box('cap', (cx, cy, h - 0.02), (sx + 0.04, sy + 0.04, 0.05), yaw, uv=0.5)


def railing_ring(m, lawn, d, post=2.5, h=1.0):
    """Perimeter railing (dark metal posts + 2 rails) along the ring at d."""
    ring = rounded_ring(lawn, d, 6)
    pts = []
    for k in range(len(ring)):
        (xa, ya), (xb, yb) = ring[k], ring[(k + 1) % len(ring)]
        n = max(1, int(math.ceil(math.dist((xa, ya), (xb, yb)) / post)))
        pts += [(xa + (xb - xa) * i / n, ya + (yb - ya) * i / n) for i in range(n)]
    for k, (x, y) in enumerate(pts):
        m.cylinder('charcoal', (x, y, 0), (x, y, h), 0.035, 0.035, seg=6, caps=False)
        x2, y2 = pts[(k + 1) % len(pts)]
        for z in (0.45, h - 0.05):
            m.cylinder('charcoal', (x, y, z), (x2, y2, z), 0.02, 0.02, seg=5, caps=False)


def table(m, x, y, yaw):
    P = _xf(x, y, yaw)
    m.box('wood', (*P(0, 0), 0.74), (1.8, 0.8, 0.05), yaw, uv=0.6)
    for lx in (-0.75, 0.75):
        m.box('metal', (*P(lx, 0), 0.36), (0.06, 0.7, 0.72), yaw)
    for ly in (-0.75, 0.75):
        bench(m, *P(0, ly), yaw, length=1.8, depth=0.3, apron=False)


def pergola(m, x, y, yaw, sx=4.0, sy=3.0, h=2.5):
    P = _xf(x, y, yaw)
    for lx in (-sx / 2, sx / 2):
        for ly in (-sy / 2, sy / 2):
            m.box('wood_dark', (*P(lx, ly), h / 2), (0.14, 0.14, h), yaw, uv=0.5)
    for ly in (-sy / 2, sy / 2):
        m.box('wood_dark', (*P(0, ly), h + 0.08), (sx + 0.6, 0.12, 0.16), yaw, uv=0.5)
    for k in range(9):
        lx = -sx / 2 - 0.2 + (sx + 0.4) * k / 8
        m.box('wood_dark', (*P(lx, 0), h + 0.22), (0.07, sy + 0.5, 0.10), yaw, uv=0.5)


def lamp(m, x, y):
    m.cylinder('charcoal', (x, y, 0), (x, y, 0.3), 0.09, 0.07, seg=10)
    m.cylinder('charcoal', (x, y, 0.3), (x, y, 3.6), 0.05, 0.035, seg=10)
    m.cylinder('charcoal', (x, y, 3.6), (x, y, 3.75), 0.22, 0.10, seg=12)
    m.cylinder('lampglass', (x, y, 3.48), (x, y, 3.6), 0.16, 0.16, seg=12)


def bin_(m, x, y):
    m.cylinder('bin_green', (x, y, 0), (x, y, 0.85), 0.25, 0.27, seg=14)
    m.cylinder('charcoal', (x, y, 0.85), (x, y, 0.92), 0.28, 0.24, seg=14)


def bike_rack(m, x, y, yaw, n=5):
    P = _xf(x, y, yaw)
    for k in range(n):
        lx = (k - (n - 1) / 2) * 0.8
        a, b = P(lx, -0.35), P(lx, 0.35)
        m.cylinder('metal', (*a, 0), (*a, 0.75), 0.025, 0.025, seg=8)
        m.cylinder('metal', (*b, 0), (*b, 0.75), 0.025, 0.025, seg=8)
        m.cylinder('metal', (*a, 0.75), (*b, 0.75), 0.025, 0.025, seg=8)


def kiosk(m, x, y, yaw):
    P = _xf(x, y, yaw)
    m.box('kiosk_wall', (*P(0, 0), 1.3), (2.6, 2.0, 2.6), yaw, uv=1.5)
    m.box('roof', (*P(0, 0), 2.7), (3.4, 2.8, 0.2), yaw)
    m.box('wood', (*P(1.32, 0), 1.0), (0.12, 1.8, 0.08), yaw)          # counter
    a = [P(1.31, -0.95), P(1.31, 0.95)]
    m.quad('kiosk_sign', [(*a[0], 2.05), (*a[1], 2.05), (*a[1], 2.55), (*a[0], 2.55)])
    m.quad('glass', [(*a[0], 1.05), (*a[1], 1.05), (*a[1], 1.95), (*a[0], 1.95)])


def fountain(m, x, y, r=1.6):
    m.cylinder('stone', (x, y, 0), (x, y, 0.45), r, r, seg=28, uv=0.6)
    m.cylinder('water', (x, y, 0.40), (x, y, 0.42), r - 0.18, r - 0.18, seg=28)
    m.cylinder('stone', (x, y, 0.4), (x, y, 1.1), 0.22, 0.16, seg=14)
    m.cylinder('stone', (x, y, 1.1), (x, y, 1.2), 0.6, 0.6, seg=20)
    m.cylinder('water', (x, y, 1.2), (x, y, 1.21), 0.5, 0.5, seg=20)


def blanket(m, x, y, yaw, mat='blanket_red', sx=1.8, sy=1.4):
    P = _xf(x, y, yaw)
    q = [P(-sx / 2, -sy / 2), P(sx / 2, -sy / 2), P(sx / 2, sy / 2), P(-sx / 2, sy / 2)]
    m.quad(mat, [(*p, 0.02) for p in q], n=(0, 0, 1))


def basket(m, x, y, yaw):
    m.box('wicker', (x, y, 0.13), (0.45, 0.3, 0.22), yaw, uv=0.2)
    P = _xf(x, y, yaw)
    m.cylinder('wicker', (*P(-0.2, 0), 0.24), (*P(0.2, 0), 0.24), 0.012, 0.012, seg=6)


def shrub(m, x, y, r, seed):
    m.blob('leaf2' if seed % 2 else 'leaf', (x, y, r * 0.7), r, sub=1, rough=0.3, seed=seed, squash=0.75)


def flower_bed_round(m, x, y, r):
    m.cylinder('stone', (x, y, 0), (x, y, 0.25), r, r, seg=24, caps=False, uv=0.6)
    m.cylinder('mulch', (x, y, 0.20), (x, y, 0.23), r - 0.05, r - 0.05, seg=24)


def sign_board(m, x, y, yaw, mat, w=2.0, h=0.5, z0=1.2):
    P = _xf(x, y, yaw)
    for ly in (-w / 2, w / 2):
        m.cylinder('charcoal', (*P(0, ly), 0), (*P(0, ly), z0 + h), 0.04, 0.04, seg=8)
    a, b = P(0.03, -w / 2), P(0.03, w / 2)
    m.quad(mat, [(*a, z0), (*b, z0), (*b, z0 + h), (*a, z0 + h)])
    m.box('charcoal', (*P(-0.01, 0), z0 + h / 2), (0.03, w, h), yaw)


def place_tree(m, x, y, scale, variant, rot):
    """Distant tree (visual only), built in place."""
    t = tree_mesh(0.18 + 0.06 * (variant % 3), 100 + variant, height=scale)
    c, s_ = math.cos(rot), math.sin(rot)
    for mat, fs in t.faces.items():
        for f in fs:
            ps, uvs, ns = [], [], []
            for (vi, ti, ni) in f:
                px, py, pz = t.v[vi - 1]
                nx, ny, nz = t.vn[ni - 1]
                ps.append((x + c * px - s_ * py, y + s_ * px + c * py, pz))
                ns.append((c * nx - s_ * ny, s_ * nx + c * ny, nz))
                uvs.append(t.vt[ti - 1])
            m.tri(mat, ps, uvs, ns)


# --- inside-lawn models: visuals that keep the V5 box outline at the LiDAR plane
def lawn_bench_mesh(sx, sy, sz):
    m = Mesh()
    bench(m, 0, 0, 0, length=sx, depth=sy, seat=sz)
    return m


def planter_mesh(sx, sy, sz, seed=3):
    """Raised flower bed: stone walls on the exact box outline, flowers/shrubs on
    top kept inside the outline."""
    m = Mesh()
    w = 0.08
    for (cx, cy, lx, ly) in ((0, sy / 2 - w / 2, sx, w), (0, -sy / 2 + w / 2, sx, w),
                             (sx / 2 - w / 2, 0, w, sy - 2 * w), (-sx / 2 + w / 2, 0, w, sy - 2 * w)):
        m.box('stone', (cx, cy, sz / 2), (lx, ly, sz), uv=0.6)
    m.box('mulch', (0, 0, sz - 0.04), (sx - 2 * w, sy - 2 * w, 0.06), uv=1.0)
    r = np.random.default_rng(seed)
    for k in range(5):
        x = -sx / 2 + 0.45 + (sx - 0.9) * k / 4
        rr = min(0.28, sy / 2 - w - 0.05)
        m.blob('leaf' if k % 2 else 'leaf2', (x, r.uniform(-0.1, 0.1), sz + rr * 0.6), rr,
               sub=1, rough=0.25, seed=seed * 10 + k, squash=0.7)
    return m


def shed_mesh(sx, sy, sz):
    m = Mesh()
    m.box('wood', (0, 0, sz / 2), (sx, sy, sz), uv=1.0)
    hw = sx / 2 + 0.2
    m.quad('roof', [(-hw, -sy / 2 - 0.2, sz), (0, -sy / 2 - 0.2, sz + 0.6),
                    (0, sy / 2 + 0.2, sz + 0.6), (-hw, sy / 2 + 0.2, sz)], both=True)
    m.quad('roof', [(hw, sy / 2 + 0.2, sz), (0, sy / 2 + 0.2, sz + 0.6),
                    (0, -sy / 2 - 0.2, sz + 0.6), (hw, -sy / 2 - 0.2, sz)], both=True)
    for sgn in (1, -1):                                       # gable triangles
        y = sgn * sy / 2
        m.tri('wood', [(-sx / 2, y, sz), (sx / 2, y, sz), (0, y, sz + 0.6)][::-sgn],
              [(0, 0), (1, 0), (.5, .3)][::-sgn], [(0, sgn, 0)] * 3)
    m.quad('door', [(-0.5, -sy / 2 - 0.005, 0), (0.5, -sy / 2 - 0.005, 0),
                    (0.5, -sy / 2 - 0.005, 1.9), (-0.5, -sy / 2 - 0.005, 1.9)])
    return m


def container_mesh(sx, sy, sz):
    m = Mesh()
    m.box('bin_green', (0, 0, (sz - 0.06) / 2), (sx, sy, sz - 0.06), uv=0.5)
    m.box('charcoal', (0, 0, sz - 0.03), (sx, sy, 0.06))
    return m


def station_mesh(kind, depth, width, height):
    """Housing visual in the housing frame (+x = marker side). The front face
    stays at +depth/2 (the marker is 1 cm in front of it); signs sit on top."""
    m = Mesh()
    body = 'charcoal' if kind == 'charger' else 'bin_green'
    m.box(body, (0, 0, height / 2), (depth, width, height), skip=('+x',))
    fx = depth / 2
    m.quad('panel', [(fx, -width / 2, 0), (fx, width / 2, 0), (fx, width / 2, height),
                     (fx, -width / 2, height)])
    m.box('accent', (0, 0, height - 0.02), (depth + 0.02, width + 0.02, 0.04))
    # sign on top, behind the front face, facing the robot (+x)
    sx = fx - 0.12
    sign = 'sign_charging' if kind == 'charger' else 'sign_unloading'
    m.box('charcoal', (sx - 0.02, 0, height + 0.25), (0.03, width, 0.42))
    m.quad(sign, [(sx, -width / 2 + 0.02, height + 0.06), (sx, width / 2 - 0.02, height + 0.06),
                  (sx, width / 2 - 0.02, height + 0.44), (sx, -width / 2 + 0.02, height + 0.44)])
    if kind == 'charger':                     # charging contacts on the face sides
        for y in (0.27, -0.27):
            m.box('copper', (fx + 0.004, y, 0.12), (0.008, 0.06, 0.03))
    return m


def dock_pad_mesh(sx, sy, kind):
    m = Mesh()
    m.quad('pad_' + kind, [(-sx / 2, -sy / 2, 0), (sx / 2, -sy / 2, 0), (sx / 2, sy / 2, 0),
                           (-sx / 2, sy / 2, 0)], ((0, 0), (2, 0), (2, 2), (0, 2)), n=(0, 0, 1))
    return m


PARK_MTL = {
    'lawn_park': 'lawn_park.png', 'lawn_short': 'lawn_short.png', 'rubber': 'rubber.png',
    'pavers': 'pavers.png', 'line': (0.95, 0.95, 0.95), 'hedge': 'leaves2.png',
    'stone': 'stone.png', 'cap': (0.72, 0.70, 0.66), 'wood': 'wood.png', 'wood_dark': 'wood.png',
    'metal': (0.25, 0.26, 0.28), 'charcoal': (0.15, 0.16, 0.17), 'lampglass': (1.0, 0.95, 0.8),
    'bin_green': (0.12, 0.38, 0.18), 'kiosk_wall': (0.85, 0.82, 0.75), 'roof': (0.55, 0.22, 0.15),
    'kiosk_sign': 'kiosk.png', 'glass': (0.35, 0.5, 0.6), 'water': (0.25, 0.5, 0.75),
    'blanket_red': 'blanket_red.png', 'blanket_blue': 'blanket_blue.png', 'wicker': 'wood.png',
    'leaf': 'leaves.png', 'leaf2': 'leaves2.png', 'bark': 'bark.png', 'mulch': 'mulch_flowers.png',
    'sign_park': 'sign_park.png', 'door': (0.30, 0.20, 0.12), 'panel': (0.93, 0.93, 0.90),
    'accent': None, 'sign_charging': 'sign_charging.png', 'sign_unloading': 'sign_unloading.png',
    'copper': (0.8, 0.5, 0.2), 'pad_charger': 'chevron.png', 'pad_unloader': 'chevron.png',
    'blade': 'tall_grass.png', 'skin': None,
}


def write_mesh(m, path, overrides=None):
    mtl = {}
    for k in m.faces:
        v = (overrides or {}).get(k, PARK_MTL.get(k))
        mtl[k] = ('../materials/textures/' + v) if isinstance(v, str) else (v or (0.5, 0.5, 0.5))
    return m.write(path, mtl)


def main():
    tex = os.path.join(PARK, 'materials', 'textures')
    for name, img in [('lawn_short.png', tex_lawn()), ('lawn_park.png', tex_lawn(seed=2, base=((45, 115, 70), (80, 160, 120)))),
                      ('tall_grass.png', tex_tall_grass()), ('grass_mat.png', tex_grass_mat()), ('rubber.png', tex_rubber()),
                      ('pavers.png', tex_pavers()), ('stone.png', tex_stone()), ('wood.png', tex_wood()),
                      ('bark.png', tex_bark()), ('leaves.png', tex_leaves()),
                      ('leaves2.png', tex_leaves(seed=12, c0=(30, 95, 55), c1=(70, 175, 120))),
                      ('blanket_red.png', tex_blanket()), ('blanket_blue.png', tex_blanket(c=(170, 110, 40))),
                      ('mulch_flowers.png', tex_mulch()), ('chevron.png', tex_chevron()),
                      ('sign_charging.png', tex_label([('CHARGING', 4.0, 8), ('ME48B  |  STATION 0', 1.6, 3)],
                                                      bg=(40, 40, 40), accent=(70, 200, 60), bolt=True)),
                      ('sign_unloading.png', tex_label([('UNLOADING', 4.0, 8), ('ME48B  |  GRASS COLLECTION', 1.4, 3)],
                                                       bg=(35, 70, 35), accent=(60, 170, 230))),
                      ('sign_park.png', tex_label([('ME48B PARK', 4.0, 8), ('AUTONOMOUS PARK MAINTENANCE', 1.3, 2)],
                                                  bg=(50, 80, 40), accent=(40, 190, 240))),
                      ('kiosk.png', tex_label([('PARK KAFE', 4.5, 9), ('cay  -  kahve  -  su', 1.8, 3)],
                                              bg=(60, 100, 150), accent=(240, 240, 240)))]:
        _save(os.path.join(tex, name), img)
    rtex = os.path.join(ROBOT, 'textures')
    _save(os.path.join(rtex, 'decal_top.png'),
          tex_label([('ME48B', 6.0, 14), ('AUTONOMOUS PARK MAINTENANCE', 1.25, 2)], w=1024, h=640,
                    bg=(38, 38, 38), fg=(30, 200, 245)))
    _save(os.path.join(rtex, 'decal_side.png'),
          tex_label([('ME48B', 3.2, 7), ('AUTONOMOUS PARK MAINTENANCE', 0.95, 2)], w=1024, h=180,
                    bg=(20, 190, 245), fg=(30, 30, 30)))

    _save(os.path.join(rtex, 'decal_strip.png'),
          tex_label([('ME48B  -  AUTONOMOUS PARK MAINTENANCE', 2.2, 4)], w=2048, h=96,
                    bg=(20, 190, 245), fg=(30, 30, 30)))
    T = '../materials/textures/'
    n = {}
    for k in range(4):        # 4 variants against visible repetition between tiles
        n[f'grass_tuft_{k}'] = grass_tile_mesh(seed=21 + k).write(
            os.path.join(PARK, 'meshes', f'grass_tuft_{k}.obj'),
            {'blade': T + 'tall_grass.png', 'mat': T + 'grass_mat.png'})
    for i, (r, seed) in enumerate([(0.30, 1), (0.35, 2), (0.30, 3), (0.30, 4), (0.40, 5), (0.30, 6)]):
        n[f'tree_{i}'] = tree_mesh(r, seed, height=1.0 + 0.08 * (i % 3)).write(
            os.path.join(PARK, 'meshes', f'tree_{i}.obj'),
            {'bark': T + 'bark.png', 'leaf': T + 'leaves.png', 'leaf2': T + 'leaves2.png'})
    n['robot_shell'] = build_robot().write(os.path.join(ROBOT, 'robot_shell.obj'), {
        'chassis': (0.04, 0.04, 0.045), 'yellow': (0.95, 0.72, 0.05), 'charcoal': (0.16, 0.17, 0.18),
        'decal_top': 'textures/decal_top.png', 'decal_rear': 'textures/decal_side.png',
        'decal_strip': 'textures/decal_strip.png',
        'bin': (0.18, 0.30, 0.20), 'metal': (0.6, 0.6, 0.62), 'rubber': (0.03, 0.03, 0.03),
        'led_green': (0.1, 1.0, 0.3), 'led_amber': (1.0, 0.6, 0.05), 'estop': (0.85, 0.05, 0.05)})
    n['tire'] = build_tire().write(os.path.join(ROBOT, 'tire.obj'), {
        'tyre': (0.03, 0.03, 0.035), 'hub': (0.95, 0.72, 0.05), 'hubcap': (0.2, 0.2, 0.22)})
    return n


if __name__ == '__main__':
    for k, v in main().items():
        print(f'{k}: {v} triangles')
