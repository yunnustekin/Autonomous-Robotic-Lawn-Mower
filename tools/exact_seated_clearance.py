"""Dense-sampled exact clearance between the robot footprint and one seated
person's SDF collision primitives (parts below 0.40 m), for a time window of a
clearance CSV. Observation only.
Usage: python3 tools/exact_seated_clearance.py <clearance.csv> <seated_person_N> <t0> <t1>
"""
import csv
import math
import sys
import xml.etree.ElementTree as et
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit  # noqa: E402


def primitives(model):
    mx, my, _, _, _, myaw = audit._pose(model.findtext('pose'))
    c, s = math.cos(myaw), math.sin(myaw)
    out = []
    for col in model.iter('collision'):
        px, py, pz, _, pitch, yaw = audit._pose(col.findtext('pose'))
        g = col.find('geometry')
        pts = []
        if g.find('box') is not None:
            sx, sy, sz = map(float, g.findtext('box/size').split())
            if pz - sz / 2 <= audit.MAX_Z:
                pts = [(px + (i / 20 - .5) * sx, py + (j / 20 - .5) * sy)
                       for i in range(21) for j in range(21)]
        elif g.find('sphere') is not None:
            r = float(g.findtext('sphere/radius'))
            if pz - r <= audit.MAX_Z:
                pts = [(px + r * math.cos(a / 36 * 2 * math.pi),
                        py + r * math.sin(a / 36 * 2 * math.pi)) for a in range(36)]
        elif g.find('cylinder') is not None:
            r = float(g.findtext('cylinder/radius'))
            ln = float(g.findtext('cylinder/length'))
            ax = (math.sin(pitch) * math.cos(yaw), math.sin(pitch) * math.sin(yaw),
                  math.cos(pitch))
            for k in range(21):
                t = (k / 20 - .5) * ln
                if pz + ax[2] * t - r <= audit.MAX_Z:
                    pts += [(px + ax[0] * t + r * math.cos(a / 24 * 2 * math.pi),
                             py + ax[1] * t + r * math.sin(a / 24 * 2 * math.pi))
                            for a in range(24)]
        if pts:
            out.append((col.get('name'), [(mx + c * x - s * y, my + s * x + c * y)
                                          for x, y in pts]))
    return out


def main():
    csv_path, name, t0, t1 = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
    world = et.parse(Path(__file__).resolve().parents[1]
                     / 'src/lawn_mower_gazebo/worlds/lawn.sdf').find('world')
    model = [m for m in world.findall('model') if m.get('name') == name][0]
    prims = primitives(model)
    best = None
    for r in csv.DictReader(open(csv_path)):
        t = float(r['world_s'])
        if not t0 <= t <= t1:
            continue
        rob = (float(r['robot_x']), float(r['robot_y']), float(r['robot_yaw']))
        for pname, pts in prims:
            d = min(audit.rect_clearance(x, y, rob) for x, y in pts)
            if best is None or d < best[0]:
                best = (round(d, 4), pname, t, rob)
    print(f'{name}: exact-sampled min footprint clearance in [{t0}, {t1}] s = {best}')


if __name__ == '__main__':
    main()
