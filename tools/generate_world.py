#!/usr/bin/env python3
"""Generate the Gazebo world, the Nav2 map and the layout parameters from ONE
description of the lawn, so that they are always consistent.

Outputs
  src/lawn_mower_gazebo/worlds/lawn.sdf
  src/lawn_mower_gazebo/models/aruco_marker_<id>/...   (marker boards)
  src/lawn_mower_navigation/maps/lawn.pgm + lawn.yaml  (static obstacles only)
  src/lawn_mower_mission/config/layout.yaml            (stations, keep-out zones)

Seated people and walking pedestrians are intentionally NOT in the map: the
robot has to detect and avoid them with its LiDAR.

Usage:  python3 tools/generate_world.py      (requires numpy, opencv-python)
"""
import math
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src', 'lawn_mower_mission'))
from lawn_mower_mission.grass_model import GrassField  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_assets as ga  # noqa: E402  (V6 visual assets)

# --------------------------------------------------------------------------
# Lawn description (world frame = map frame, metres)
# --------------------------------------------------------------------------
LAWN = dict(x_min=-15.0, x_max=15.0, y_min=-10.0, y_max=10.0)
FENCE_T, FENCE_H = 0.10, 0.60
MAP_RES = 0.05
MAP_ORIGIN = (-16.0, -11.0)
MAP_SIZE = (32.0, 22.0)

TREES = [  # x, y, trunk radius
    (-6.0, 5.0, 0.30), (4.0, 6.5, 0.35), (9.0, -3.0, 0.30),
    (-3.0, -5.5, 0.30), (11.0, 6.0, 0.40), (-10.0, -4.0, 0.30),
]
BOXES = [  # name, x, y, yaw, size_x, size_y, size_z, rgb
    ('bench_1', 0.0, 8.9, 0.0, 2.0, 0.6, 0.45, (0.45, 0.28, 0.12)),
    ('bench_2', -2.0, -8.9, 0.0, 2.0, 0.6, 0.45, (0.45, 0.28, 0.12)),
    ('flower_bed', 2.0, 0.0, 0.0, 3.0, 1.5, 0.40, (0.55, 0.35, 0.25)),
    ('shed', 13.0, 8.0, 0.0, 2.5, 2.5, 2.2, (0.6, 0.55, 0.45)),
    ('compost_container', 7.4, -9.4, 0.0, 1.0, 0.9, 0.8, (0.2, 0.35, 0.2)),
]
# Stations: housing against the fence, ArUco marker on its front face.
MARKER_SIZE = 0.18          # black square side [m] (detector parameter)
MARKER_PX, MARKER_BORDER = 400, 100
CAMERA_HEIGHT = 0.22        # marker centre height = camera height
PREDOCK_DIST = 1.6          # axle distance from marker at the pre-dock pose
STATIONS = {
    # name: (marker_id, marker x, marker y, facing yaw, rgb)
    'charger': (0, -14.64, 4.0, 0.0, (0.9, 0.8, 0.1)),
    'unloader': (1, 6.0, -9.64, math.pi / 2, (0.55, 0.35, 0.15)),
}
HOUSING = (0.30, 0.70, 0.50)     # depth, width, height
SEATED_PEOPLE = [(-4.0, 2.0, 0.6), (7.0, 3.0, -2.0), (-9.0, 7.0, 1.2)]  # x, y, yaw
WALKERS = [  # name, list of (x, y) waypoints walked back and forth, speed
    ('walker_1', [(-12.0, -7.5), (12.0, -7.5)], 0.8),
    ('walker_2', [(-1.0, -4.0), (-1.0, 7.0)], 0.7),
    ('walker_3', [(2.0, 4.5), (12.0, 4.5)], 0.9),
]
ROBOT_SPAWN = (-12.0, 0.0, 0.0)
GRASS_TILE_T = 0.15
BOUNDARY_PATCHES = 1     # V6: must equal grass_manager boundary_patches (mission.yaml)
ACTOR_MESH = 'model://walking_person/meshes/walk.dae'  # bundled (Apache-2.0, gazebo-classic)

# ---- V6 park surroundings (all OUTSIDE the fence, visual only) -------------
# Offsets d are measured from the lawn edge (fence centre line).
TRACK = dict(pave_in=(0.50, 0.75), hedge=(0.08, 0.50, 0.75), track=(0.75, 3.25), pave_out=(3.25, 4.45),
             lines=(0.80, 1.62, 2.43, 3.20))
JOGGERS = [  # name, offset d of the running line, speed [m/s], direction (+1 = CCW)
    ('jogger_1', 1.20, 1.9, +1),
    ('jogger_2', 2.85, 1.6, -1),
]
ASSET = 'model://park_assets/meshes/'

GZ_PKG = os.path.join(ROOT, 'src', 'lawn_mower_gazebo')
NAV_PKG = os.path.join(ROOT, 'src', 'lawn_mower_navigation')
MISSION_PKG = os.path.join(ROOT, 'src', 'lawn_mower_mission')


def predock(name):
    _, mx, my, yaw, _ = STATIONS[name]
    return (mx + PREDOCK_DIST * math.cos(yaw), my + PREDOCK_DIST * math.sin(yaw),
            yaw + math.pi)


def keep_out_zones():
    out = []
    for _, mx, my, yaw, _ in STATIONS.values():
        out.append((mx + 0.9 * math.cos(yaw), my + 0.9 * math.sin(yaw), 2.0))
    return out


# --------------------------------------------------------------------------
# Occupancy map
# --------------------------------------------------------------------------
def build_map():
    w = int(round(MAP_SIZE[0] / MAP_RES))
    h = int(round(MAP_SIZE[1] / MAP_RES))
    xs = MAP_ORIGIN[0] + (np.arange(w) + 0.5) * MAP_RES
    ys = MAP_ORIGIN[1] + (np.arange(h) + 0.5) * MAP_RES
    X, Y = np.meshgrid(xs, ys)          # row 0 = lowest y
    occ = np.zeros((h, w), dtype=np.int16)

    def box(cx, cy, yaw, sx, sy):
        dx, dy = X - cx, Y - cy
        lx = dx * math.cos(yaw) + dy * math.sin(yaw)
        ly = -dx * math.sin(yaw) + dy * math.cos(yaw)
        occ[(np.abs(lx) <= sx / 2) & (np.abs(ly) <= sy / 2)] = 100

    # outside the fence = unknown, fence = occupied
    inside = ((X > LAWN['x_min'] - FENCE_T / 2) & (X < LAWN['x_max'] + FENCE_T / 2)
              & (Y > LAWN['y_min'] - FENCE_T / 2) & (Y < LAWN['y_max'] + FENCE_T / 2))
    occ[~inside] = -1
    for (cx, cy, yaw, sx, sy) in fence_segments():
        box(cx, cy, yaw, sx, sy)
    for (tx, ty, r) in TREES:
        occ[np.hypot(X - tx, Y - ty) <= r] = 100
    for (_, bx, by, yaw, sx, sy, _, _) in BOXES:
        box(bx, by, yaw, sx, sy)
    for name in STATIONS:
        hx, hy, yaw = housing_pose(name)
        box(hx, hy, yaw, HOUSING[0], HOUSING[1])
    return occ


def fence_segments():
    x0, x1, y0, y1 = LAWN['x_min'], LAWN['x_max'], LAWN['y_min'], LAWN['y_max']
    L, W = x1 - x0, y1 - y0
    return [((x0 + x1) / 2, y1, 0.0, L + FENCE_T, FENCE_T),
            ((x0 + x1) / 2, y0, 0.0, L + FENCE_T, FENCE_T),
            (x0, (y0 + y1) / 2, 0.0, FENCE_T, W + FENCE_T),
            (x1, (y0 + y1) / 2, 0.0, FENCE_T, W + FENCE_T)]


def housing_pose(name):
    _, mx, my, yaw, _ = STATIONS[name]
    back = 0.01 + HOUSING[0] / 2        # marker is 1 cm in front of the housing
    return mx - back * math.cos(yaw), my - back * math.sin(yaw), yaw


def write_map(occ):
    os.makedirs(os.path.join(NAV_PKG, 'maps'), exist_ok=True)
    img = np.full(occ.shape, 254, dtype=np.uint8)
    img[occ == 100] = 0
    img[occ < 0] = 205
    img = np.flipud(img)                 # PGM row 0 = top (max y)
    path = os.path.join(NAV_PKG, 'maps', 'lawn.pgm')
    with open(path, 'wb') as f:
        f.write(b'P5\n# lawn_mower generated map\n%d %d\n255\n' % (img.shape[1], img.shape[0]))
        f.write(img.tobytes())
    with open(os.path.join(NAV_PKG, 'maps', 'lawn.yaml'), 'w') as f:
        f.write('image: lawn.pgm\nmode: trinary\nresolution: %.3f\n'
                'origin: [%.3f, %.3f, 0.0]\nnegate: 0\noccupied_thresh: 0.65\n'
                'free_thresh: 0.25\n' % (MAP_RES, MAP_ORIGIN[0], MAP_ORIGIN[1]))


# --------------------------------------------------------------------------
# ArUco marker models
# --------------------------------------------------------------------------
def write_marker_model(mid):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if hasattr(cv2.aruco, 'generateImageMarker'):
        m = cv2.aruco.generateImageMarker(d, mid, MARKER_PX)
    else:
        m = cv2.aruco.drawMarker(d, mid, MARKER_PX)
    img = cv2.copyMakeBorder(m, MARKER_BORDER, MARKER_BORDER, MARKER_BORDER, MARKER_BORDER,
                             cv2.BORDER_CONSTANT, value=255)
    name = f'aruco_marker_{mid}'
    base = os.path.join(GZ_PKG, 'models', name)
    os.makedirs(os.path.join(base, 'materials', 'textures'), exist_ok=True)
    os.makedirs(os.path.join(base, 'meshes'), exist_ok=True)
    cv2.imwrite(os.path.join(base, 'materials', 'textures', f'marker_{mid}.png'), img)
    s = MARKER_SIZE * (MARKER_PX + 2 * MARKER_BORDER) / MARKER_PX / 2.0
    # Quad in the model's YZ plane facing +X. Seen from +X: right = +Y, up = +Z.
    obj = (f'# ArUco board {mid}, faces +X\nmtllib marker.mtl\n'
           f'v 0 {-s:.5f} {-s:.5f}\nv 0 {s:.5f} {-s:.5f}\nv 0 {s:.5f} {s:.5f}\nv 0 {-s:.5f} {s:.5f}\n'
           'vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 1 0 0\nusemtl marker\n'
           'f 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n')
    with open(os.path.join(base, 'meshes', 'marker.obj'), 'w') as f:
        f.write(obj)
    with open(os.path.join(base, 'meshes', 'marker.mtl'), 'w') as f:
        f.write(f'newmtl marker\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\n'
                f'map_Kd ../materials/textures/marker_{mid}.png\n')
    with open(os.path.join(base, 'model.config'), 'w') as f:
        f.write(f'<?xml version="1.0"?>\n<model>\n  <name>{name}</name>\n  <version>1.0</version>\n'
                f'  <sdf version="1.9">model.sdf</sdf>\n'
                f'  <description>ArUco DICT_4X4_50 id {mid}, {MARKER_SIZE} m</description>\n'
                '</model>\n')
    with open(os.path.join(base, 'model.sdf'), 'w') as f:
        f.write(f'''<?xml version="1.0"?>
<sdf version="1.9">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <visual name="marker">
        <geometry><mesh><uri>model://{name}/meshes/marker.obj</uri></mesh></geometry>
        <material>
          <ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse><specular>0 0 0 1</specular>
          <pbr><metal>
            <albedo_map>model://{name}/materials/textures/marker_{mid}.png</albedo_map>
            <roughness>1.0</roughness><metalness>0.0</metalness>
          </metal></pbr>
        </material>
        <cast_shadows>false</cast_shadows>
      </visual>
    </link>
  </model>
</sdf>
''')


# --------------------------------------------------------------------------
# SDF world
# --------------------------------------------------------------------------
def material(rgb, a=1.0):
    r, g, b = rgb
    return (f'<material><ambient>{r} {g} {b} {a}</ambient><diffuse>{r} {g} {b} {a}</diffuse>'
            f'<specular>0.1 0.1 0.1 1</specular></material>')


def mesh_visual(uri, z=0.0, name='v', shadows=True):
    return (f'<visual name="{name}"><pose>0 0 {z:.4f} 0 0 0</pose>'
            f'<geometry><mesh><uri>{uri}</uri></mesh></geometry>'
            f'<cast_shadows>{str(shadows).lower()}</cast_shadows></visual>')


def static_box(name, x, y, z, yaw, sx, sy, sz, rgb, collide=True, visual=None):
    col = (f'<collision name="c"><geometry><box><size>{sx} {sy} {sz}</size></box></geometry>'
           '</collision>') if collide else ''
    if visual is not None:
        return f'''
    <model name="{name}">
      <static>true</static>
      <pose>{x:.3f} {y:.3f} {z:.3f} 0 0 {yaw:.4f}</pose>
      <link name="link">
        {col}
        {visual}
      </link>
    </model>'''
    return f'''
    <model name="{name}">
      <static>true</static>
      <pose>{x:.3f} {y:.3f} {z:.3f} 0 0 {yaw:.4f}</pose>
      <link name="link">
        {col}
        <visual name="v"><geometry><box><size>{sx} {sy} {sz}</size></box></geometry>
          {material(rgb)}</visual>
      </link>
    </model>'''


def tree(i, x, y, r):
    return f'''
    <model name="tree_{i}">
      <static>true</static>
      <pose>{x} {y} 0 0 0 0</pose>
      <link name="link">
        <collision name="trunk_c"><pose>0 0 1.0 0 0 0</pose>
          <geometry><cylinder><radius>{r}</radius><length>2.0</length></cylinder></geometry>
        </collision>
        {mesh_visual(ASSET + f'tree_{i}.obj', name='tree')}
      </link>
    </model>'''


def seated_person(i, x, y, yaw, prefix='seated_person', collide=True, blanket='blanket_red'):
    """Seated articulated silhouette, with separate collision shapes.
    V6: the collision shapes of the in-lawn people are unchanged; prefix /
    collide=False give visual-only picnic visitors outside the fence."""
    skin = [(0.85,.52,.33),(.55,.29,.16),(.95,.68,.47),(.72,.45,.30),(.90,.62,.42)][i % 5]
    shirt = [(.86,.08,.07),(.035,.23,.9),(.99,.47,.02),(.15,.55,.35),(.55,.15,.6)][i % 5]
    denim, dark = (.06,.10,.22), (.035,.022,.018)
    pieces = []
    def part(name, p, shape, rgb, rot='0 0 0', solid=True):
        core = (f'<pose>{p[0]} {p[1]} {p[2]} {rot}</pose>'
                f'<geometry>{shape}</geometry>')
        pieces.append(f'<visual name="{name}">{core}{material(rgb)}</visual>')
        if solid and collide:
            pieces.append(f'<collision name="{name}_c">{core}</collision>')
    def ball(name,p,r,color,solid=False):
        part(name,p,f'<sphere><radius>{r}</radius></sphere>',color,solid=solid)
    def limb(name,a,b,r,color):
        dx,dy,dz=[v-u for u,v in zip(a,b)]
        ang=math.atan2(math.hypot(dx,dy),dz)
        theta=math.atan2(dy,dx)
        part(name,[(u+v)/2 for u,v in zip(a,b)],
             f'<cylinder><radius>{r}</radius><length>{math.dist(a,b)}</length></cylinder>',
             color,f'0 {ang} {theta}')
    pieces.append('<visual name="mat"><pose>.32 0 .013 0 0 0</pose>'
                  '<geometry><box><size>1.44 .98 .018</size></box></geometry>'
                  '<material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse>'
                  '<specular>0 0 0 1</specular><pbr><metal><albedo_map>'
                  f'model://park_assets/materials/textures/{blanket}.png</albedo_map>'
                  '<roughness>1.0</roughness><metalness>0.0</metalness></metal></pbr>'
                  '</material></visual>')
    limb('shirt',(0,0,.17),(-.055,0,.63),.186,shirt)
    ball('hip',(0,0,.155),.145,denim,True)
    limb('neck',(-.055,0,.60),(-.055,0,.74),.069,skin)
    ball('head',(-.05,0,.795),.134,skin,True)
    ball('hair',(-.08,0,.85),.122,dark)
    ball('nose',(.082,0,.786),.023,skin)
    for s,label in [(-1,'R'),(1,'L')]:
        ball('eye'+label,(.071,.046*s,.812),.012,dark)
        knee=(.32,.145*s,.29 if s==1 else .19)
        foot=(.65,.16*s,.103)
        limb('thigh'+label,(0,.091*s,.16),knee,.087,denim)
        ball('knee'+label,knee,.088,denim)
        limb('shin'+label,knee,foot,.07,denim)
        part('shoe'+label,(.708,.16*s,.105),'<box><size>.19 .135 .14</size></box>',dark)
        elbow=(.07,.235*s,.35)
        limb('sleeve'+label,(-.04,.176*s,.575),elbow,.065,shirt)
        hand=(.31,.16*s,knee[2]+.093)
        limb('arm'+label,elbow,hand,.046,skin)
        ball('hand'+label,hand,.055,skin)
    return (f'<model name="{prefix}_{i}"><static>true</static>'
            f'<pose>{x} {y} 0 0 0 {yaw}</pose><link name="body">'
            + ''.join(pieces) + '</link></model>')


def walker(name, pts, speed):
    """Actor walking back and forth along a polyline (loops forever)."""
    seq = pts + pts[-2::-1]
    t = 0.0
    wps = []
    for k in range(len(seq) - 1):
        (x0, y0), (x1, y1) = seq[k], seq[k + 1]
        yaw = math.atan2(y1 - y0, x1 - x0)
        if k > 0:                       # turn on the spot
            t += 1.0
        wps.append((t, x0, y0, yaw))
        t += math.hypot(x1 - x0, y1 - y0) / speed
        wps.append((t, x1, y1, yaw))
    # close the loop with a turn back to the first heading
    t += 1.0
    wps.append((t, seq[0][0], seq[0][1], wps[0][3]))
    wp_xml = '\n'.join(
        f'          <waypoint><time>{tt:.2f}</time><pose>{x:.2f} {y:.2f} 1.0 0 0 {yaw:.3f}</pose>'
        '</waypoint>' for (tt, x, y, yaw) in wps)
    return f'''
    <actor name="{name}">
      <skin><filename>{ACTOR_MESH}</filename><scale>1.0</scale></skin>
      <animation name="walking">
        <filename>{ACTOR_MESH}</filename>
        <interpolate_x>true</interpolate_x>
      </animation>
      <script>
        <loop>true</loop>
        <delay_start>0.0</delay_start>
        <auto_start>true</auto_start>
        <trajectory id="0" type="walking">
{wp_xml}
        </trajectory>
      </script>
    </actor>'''


def jogger(name, d, speed, direction):
    """Actor running laps on the track OUTSIDE the fence. Closed loop: the
    last waypoint equals the first one, so the loop restarts without a jump."""
    ring = ga.rounded_ring((LAWN['x_min'], LAWN['x_max'], LAWN['y_min'], LAWN['y_max']), d, 6)
    if direction < 0:
        ring = ring[::-1]
    ring = ring + ring[:1]
    t, wps = 0.0, []
    for k in range(len(ring) - 1):
        (x0, y0), (x1, y1) = ring[k], ring[k + 1]
        yaw = math.atan2(y1 - y0, x1 - x0)
        wps.append((t, x0, y0, yaw))
        t += math.hypot(x1 - x0, y1 - y0) / speed
    wps.append((t, ring[-1][0], ring[-1][1], wps[0][3]))
    # unwrap the yaw so the interpolation never spins through 2 pi
    out, prev = [], None
    for (tt, x, y, yaw) in wps:
        if prev is not None:
            while yaw - prev > math.pi:
                yaw -= 2 * math.pi
            while yaw - prev < -math.pi:
                yaw += 2 * math.pi
        out.append((tt, x, y, yaw))
        prev = yaw
    wp_xml = '\n'.join(
        f'          <waypoint><time>{tt:.2f}</time><pose>{x:.3f} {y:.3f} 1.0 0 0 {yaw:.3f}</pose>'
        '</waypoint>' for (tt, x, y, yaw) in out)
    return f'''
    <actor name="{name}">
      <skin><filename>{ACTOR_MESH}</filename><scale>1.0</scale></skin>
      <animation name="walking">
        <filename>{ACTOR_MESH}</filename>
        <interpolate_x>true</interpolate_x>
      </animation>
      <script>
        <loop>true</loop>
        <delay_start>0.0</delay_start>
        <auto_start>true</auto_start>
        <trajectory id="0" type="walking">
{wp_xml}
        </trajectory>
      </script>
    </actor>'''


def grass_tile(pi, pj, x, y, size, h0):
    # Hidden below the short lawn until the patch reaches 8 cm.
    z = (h0 if h0 >= .08 else -.010) - GRASS_TILE_T / 2
    return f'''
    <model name="grass_tile_{pi}_{pj}">
      <pose>{x:.2f} {y:.2f} {z:.3f} 0 0 0</pose>
      <link name="link">
        <gravity>false</gravity>
        <inertial><mass>1.0</mass><inertia><ixx>1</ixx><iyy>1</iyy><izz>1</izz></inertia></inertial>
        {mesh_visual(ASSET + f'grass_tuft_{(pi * 7 + pj * 3) % 4}.obj', shadows=False)}
      </link>
    </model>'''


# --------------------------------------------------------------------------
# V6 park meshes (visual only)
# --------------------------------------------------------------------------
# V6.1 compact plaza: paved park ring between the track (d = 3.25) and a
# perimeter railing at d = PLAZA_D; muted plain ground beyond it.
PLAZA_D = 8.5
PICNIC_LAWNS = [(-11.0, -1.9, 15.8, 18.3), (-23.3, -20.9, -1.6, 2.2)]   # x0, x1, y0, y1
PICNIC_PEOPLE = [  # x, y, yaw, blanket  (outside the fence, visual only)
    (-8.8, 16.7, -0.3, 'blanket_red'), (-7.3, 17.1, 2.6, 'blanket_red'),
    (-3.6, 16.9, -1.2, 'blanket_blue'), (-22.6, 0.4, 0.2, 'blanket_blue'),
]
LAMPS = ([(x, 14.75) for x in (-16, -8, 0, 8, 16)] + [(x, -14.75) for x in (-16, -8, 0, 8, 16)]
         + [(19.75, y) for y in (-8, 0, 8)] + [(-19.75, y) for y in (-8, 0, 8)])
BENCHES_OUT = ([(x, 15.2, 0.0) for x in (-12, -4, 4, 12)] + [(x, -15.2, 0.0) for x in (-12, -4, 4, 12)]
               + [(20.2, y, math.pi / 2) for y in (-4, 4)] + [(-20.2, y, math.pi / 2) for y in (-4, 4)])
FEATURES = dict(table=[(7.0, 17.0, 0.0), (12.5, 17.0, 0.0)], pergola=[(7.0, 17.0, 0.0)],
                kiosk=[(21.8, -3.0, math.pi)], bike=[(22.0, 5.0, math.pi / 2)],
                fountain=[(0.0, 17.0)], flower=[(-22.0, -5.5, 1.0), (-22.0, 5.5, 1.0),
                                                (-20.8, 12.8, 0.9), (20.8, -12.8, 0.9)],
                basket=[(-8.1, 16.3, 0.4), (-4.4, 16.5, 1.0), (-21.9, -0.3, 0.0)],
                sign=[(-20.6, -12.0, 0.0)])


def _keepaway(x, y, r=3.0):
    pts = ([(p[0], p[1]) for p in PICNIC_PEOPLE] + LAMPS + [(b[0], b[1]) for b in BENCHES_OUT]
           + [(f[0], f[1]) for v in FEATURES.values() for f in v])
    return all(math.hypot(x - a, y - b) > r for a, b in pts)


def write_park_meshes():
    """Writes every park / decor mesh; returns {name: triangles}."""
    lawn = (LAWN['x_min'], LAWN['x_max'], LAWN['y_min'], LAWN['y_max'])
    mdir = os.path.join(GZ_PKG, 'models', 'park_assets', 'meshes')
    tri = {}
    # ground: park lawn frame around the field + short lawn inside (z as V5)
    g = ga.Mesh()
    X0, X1, Y0, Y1 = -40.0, 40.0, -30.0, 30.0
    x0, x1, y0, y1 = lawn

    def flat(mat, a, b, c, d, z, tile):
        q = [(a, c), (b, c), (b, d), (a, d)]
        g.quad(mat, [(x, y, z) for x, y in q], [(x / tile, y / tile) for x, y in q], n=(0, 0, 1))
    flat('ground_out', X0, X1, Y0, y0, 0.0, 3.0)
    flat('ground_out', X0, X1, y1, Y1, 0.0, 3.0)
    flat('ground_out', X0, x0, y0, y1, 0.0, 3.0)
    flat('ground_out', x1, X1, y0, y1, 0.0, 3.0)
    flat('lawn_short', x0, x1, y0, y1, 0.001, 2.5)
    ga.ring_strip(g, 'pavers', lawn, *TRACK['pave_in'], 0.010, 1.0)
    ga.ring_strip(g, 'rubber', lawn, *TRACK['track'], 0.012, 2.0)
    ga.ring_strip(g, 'pavers', lawn, TRACK['pave_out'][0], TRACK['pave_out'][1], 0.010, 1.0)
    ga.ring_strip(g, 'plaza', lawn, TRACK['pave_out'][1], PLAZA_D + 0.3, 0.010, 1.6)
    for (a, b, c, d) in PICNIC_LAWNS:
        flat('lawn_park', a, b, c, d, 0.014, 3.0)
    ga.track_lines(g, lawn, TRACK['lines'])
    tri['park_ground'] = ga.write_mesh(g, os.path.join(mdir, 'park_ground.obj'),
                                       {'plaza': 'stone.png', 'ground_out': (0.36, 0.42, 0.30)})
    # boundary wall (exact fence boxes) + hedge behind it
    w = ga.Mesh()
    ga.stone_wall(w, fence_segments(), FENCE_H, FENCE_T)
    ga.hedge_ring(w, lawn, *TRACK['hedge'])
    tri['park_wall'] = ga.write_mesh(w, os.path.join(mdir, 'park_wall.obj'))
    # furniture
    d = ga.Mesh()
    for (x, y) in LAMPS:
        ga.lamp(d, x, y)
    for k, (x, y, yaw) in enumerate(BENCHES_OUT):
        ga.bench(d, x, y, yaw, length=1.8, depth=0.55, apron=False)
        if k % 2 == 0:
            ga.bin_(d, x + 1.3 * math.cos(yaw), y + 1.3 * math.sin(yaw))
    for f in FEATURES['table']:
        ga.table(d, *f)
    for f in FEATURES['pergola']:
        ga.pergola(d, *f)
    for f in FEATURES['kiosk']:
        ga.kiosk(d, *f)
    for f in FEATURES['bike']:
        ga.bike_rack(d, *f)
    for f in FEATURES['fountain']:
        ga.fountain(d, *f)
    for f in FEATURES['flower']:
        ga.flower_bed_round(d, *f)
    for f in FEATURES['basket']:
        ga.basket(d, *f)
    for f in FEATURES['sign']:
        ga.sign_board(d, *f, 'sign_park', w=2.4, h=0.6)
    ga.railing_ring(d, lawn, PLAZA_D)
    tri['park_decor'] = ga.write_mesh(d, os.path.join(mdir, 'park_decor.obj'),
                                      {'wood_dark': 'wood.png'})
    # distant trees + shrubs
    t = ga.Mesh()
    r = np.random.default_rng(4848)
    n_trees = 0
    tree_ring = ga.rounded_ring(lawn, 7.4, 2)
    cand = []
    for k in range(len(tree_ring)):
        (xa, ya), (xb, yb) = tree_ring[k], tree_ring[(k + 1) % len(tree_ring)]
        nseg = max(1, int(math.dist((xa, ya), (xb, yb)) / 6.5))
        cand += [(xa + (xb - xa) * i / nseg, ya + (yb - ya) * i / nseg) for i in range(nseg)]
    for (x, y) in cand:
        if n_trees >= 16 or not _keepaway(x, y, 2.6) or any(
                a - 1 <= x <= b + 1 and c - 1 <= y <= dd + 1 for (a, b, c, dd) in PICNIC_LAWNS):
            continue
        ga.place_tree(t, x, y, r.uniform(0.85, 1.15), n_trees % 6, r.uniform(0, 6.28))
        n_trees += 1
    ring = ga.rounded_ring(lawn, 5.6, 3)          # shrubs beyond the outer pavement
    for k in range(0, len(ring) * 3):
        (xa, ya), (xb, yb) = ring[k // 3], ring[(k // 3 + 1) % len(ring)]
        f = (k % 3) / 3.0
        x, y = xa + f * (xb - xa), ya + f * (yb - ya)
        if k % 2 == 0 and _keepaway(x, y, 1.8):
            ga.shrub(t, x, y, r.uniform(0.45, 0.8), k)
    tri['park_trees'] = ga.write_mesh(t, os.path.join(mdir, 'park_trees.obj'))
    # inside-lawn boxes: visuals on the exact V5 outline
    for (name, x, y, yaw, sx, sy, sz, rgb) in BOXES:
        if name.startswith('bench'):
            m = ga.lawn_bench_mesh(sx, sy, sz)
        elif name == 'flower_bed':
            m = ga.planter_mesh(sx, sy, sz)
        elif name == 'shed':
            m = ga.shed_mesh(sx, sy, sz)
        else:
            m = ga.container_mesh(sx, sy, sz)
        tri['box_' + name] = ga.write_mesh(m, os.path.join(mdir, f'box_{name}.obj'))
    accent = {'charger': (0.15, 0.75, 0.30), 'unloader': (0.95, 0.75, 0.10)}
    for name in STATIONS:
        tri['station_' + name] = ga.write_mesh(
            ga.station_mesh(name, *HOUSING), os.path.join(mdir, f'station_{name}.obj'),
            {'accent': accent[name]})
        tri['dock_pad_' + name] = ga.write_mesh(
            ga.dock_pad_mesh(1.0, 0.9, name), os.path.join(mdir, f'dock_pad_{name}.obj'))
    return tri


def park_model(name, mesh, shadows=True):
    return f'''
    <model name="{name}">
      <static>true</static>
      <link name="link">
        {mesh_visual(ASSET + mesh, shadows=shadows)}
      </link>
    </model>'''


def build_world(field):
    parts = []
    # V6: fence collision unchanged; its visual is the park_wall mesh
    for i, (cx, cy, yaw, sx, sy) in enumerate(fence_segments()):
        parts.append(static_box(f'fence_{i}', cx, cy, FENCE_H / 2, yaw, sx, sy, FENCE_H,
                                (0.75, 0.75, 0.72), visual=''))
    parts.append(park_model('park_wall', 'park_wall.obj'))
    parts.append(park_model('park_decor', 'park_decor.obj'))
    parts.append(park_model('park_trees', 'park_trees.obj'))
    for i, (x, y, r) in enumerate(TREES):
        parts.append(tree(i, x, y, r))
    for (name, x, y, yaw, sx, sy, sz, rgb) in BOXES:
        parts.append(static_box(name, x, y, sz / 2, yaw, sx, sy, sz, rgb,
                                visual=mesh_visual(ASSET + f'box_{name}.obj', -sz / 2)))
    for name, (mid, mx, my, yaw, rgb) in STATIONS.items():
        hx, hy, _ = housing_pose(name)
        parts.append(static_box(f'{name}_station', hx, hy, HOUSING[2] / 2, yaw,
                                HOUSING[0], HOUSING[1], HOUSING[2], rgb,
                                visual=mesh_visual(ASSET + f'station_{name}.obj', -HOUSING[2] / 2)))
        px, py = mx + 0.6 * math.cos(yaw), my + 0.6 * math.sin(yaw)
        parts.append(static_box(f'{name}_dock_pad', px, py, 0.003, yaw, 1.0, 0.9, 0.006,
                                rgb, collide=False,
                                visual=mesh_visual(ASSET + f'dock_pad_{name}.obj', 0.0035, shadows=False)))
        parts.append(f'''
    <include>
      <uri>model://aruco_marker_{mid}</uri>
      <name>{name}_marker</name>
      <pose>{mx:.3f} {my:.3f} {CAMERA_HEIGHT} 0 0 {yaw:.4f}</pose>
    </include>''')
    for i, (x, y, yaw) in enumerate(SEATED_PEOPLE):
        parts.append(seated_person(i, x, y, yaw, blanket=('blanket_red', 'blanket_blue')[i % 2]))
    for (name, pts, speed) in WALKERS:
        parts.append(walker(name, pts, speed))
    for i, (x, y, yaw, bl) in enumerate(PICNIC_PEOPLE):
        parts.append(seated_person(i + 3, x, y, yaw, prefix='picnic_person', collide=False,
                                   blanket=bl))
    for (name, dd, speed, direction) in JOGGERS:
        parts.append(jogger(name, dd, speed, direction))
    valid = field.patch_valid()
    heights = field.patch_heights()
    n_tiles = 0
    for pj in range(field.py):
        for pi in range(field.px):
            if valid[pj, pi]:
                x, y = field.patch_center(pi, pj)
                parts.append(grass_tile(pi, pj, x, y, field.patch * 0.98, heights[pj, pi]))
                n_tiles += 1

    world = f'''<?xml version="1.0"?>
<!-- GENERATED by tools/generate_world.py - edit the generator, not this file. -->
<sdf version="1.9">
  <world name="lawn">
    <physics name="1ms" type="ignored">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>

    <scene>
      <ambient>0.55 0.56 0.58 1</ambient>
      <background>0.62 0.78 0.95 1</background>
      <shadows>true</shadows>
      <grid>false</grid>
      <sky></sky>
    </scene>

    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 30 0 0 0</pose>
      <diffuse>1.0 0.96 0.88 1</diffuse>
      <specular>0.3 0.3 0.28 1</specular>
      <direction>-0.5 0.35 -0.8</direction>
    </light>

    <model name="ground">
      <static>true</static>
      <link name="link">
        <collision name="c"><geometry><plane><normal>0 0 1</normal><size>80 60</size></plane>
          </geometry>
          <surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface>
        </collision>
        {mesh_visual(ASSET + 'park_ground.obj', name='park_ground', shadows=False)}
      </link>
    </model>
{''.join(parts)}
  </world>
</sdf>
'''
    with open(os.path.join(GZ_PKG, 'worlds', 'lawn.sdf'), 'w') as f:
        f.write(world)
    return n_tiles


def write_layout(field):
    ch, un = predock('charger'), predock('unloader')
    ko = [v for z in keep_out_zones() for v in z]
    txt = f'''# GENERATED by tools/generate_world.py - station poses and keep-out zones.
grass_manager:
  ros__parameters:
    lawn_x_min: {LAWN['x_min']}
    lawn_x_max: {LAWN['x_max']}
    lawn_y_min: {LAWN['y_min']}
    lawn_y_max: {LAWN['y_max']}
    keep_out: [{', '.join(f'{v:.3f}' for v in ko)}]
    tile_thickness: {GRASS_TILE_T}

mission_manager:
  ros__parameters:
    lawn_x_min: {LAWN['x_min']}
    lawn_x_max: {LAWN['x_max']}
    lawn_y_min: {LAWN['y_min']}
    lawn_y_max: {LAWN['y_max']}
    charger_predock: [{ch[0]:.3f}, {ch[1]:.3f}, {ch[2]:.4f}]
    charger_marker_id: {STATIONS['charger'][0]}
    unloader_predock: [{un[0]:.3f}, {un[1]:.3f}, {un[2]:.4f}]
    unloader_marker_id: {STATIONS['unloader'][0]}

docking_server:
  ros__parameters:
    marker_size: {MARKER_SIZE}
'''
    with open(os.path.join(MISSION_PKG, 'config', 'layout.yaml'), 'w') as f:
        f.write(txt)
    with open(os.path.join(NAV_PKG, 'config', 'spawn.yaml'), 'w') as f:
        f.write(f'# GENERATED: robot spawn pose = AMCL initial pose\nx: {ROBOT_SPAWN[0]}\n'
                f'y: {ROBOT_SPAWN[1]}\nyaw: {ROBOT_SPAWN[2]}\n')


def main():
    assets = ga.main()
    assets.update(write_park_meshes())
    print('assets: %d meshes, %d triangles' % (len(assets), sum(assets.values())))
    occ = build_map()
    write_map(occ)
    for (mid, *_rest) in STATIONS.values():
        write_marker_model(mid)
    field = GrassField(LAWN['x_min'], LAWN['x_max'], LAWN['y_min'], LAWN['y_max'], seed=7, initial_height=(.03,.065))
    field.mask_from_occupancy(occ, MAP_RES, MAP_ORIGIN[0], MAP_ORIGIN[1], clearance=0.35,
                              keep_out=keep_out_zones(), boundary_patches=BOUNDARY_PATCHES)
    field.seed_overgrown(5)
    n = build_world(field)
    write_layout(field)
    print(f'world: {n} grass tiles, map {occ.shape[1]}x{occ.shape[0]}, '
          f'charger pre-dock {predock("charger")}, unloader pre-dock {predock("unloader")}')


if __name__ == '__main__':
    main()
