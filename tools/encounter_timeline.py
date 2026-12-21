"""Per-encounter timeline (observation only): robot pose (Gazebo), person
position (script for walkers / SDF origin for seated) and footprint clearance
at 2 Hz around every interval where the clearance falls below a threshold,
plus the guard / escape log lines and blade state in the same window.
Usage: python3 tools/encounter_timeline.py <clearance.csv> <run.log> <auto.csv> [threshold=0.5]
"""
import csv
import re
import sys
import xml.etree.ElementTree as et
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit  # noqa: E402


def main():
    cpath, log, auto = sys.argv[1:4]
    thr = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
    rows = list(csv.DictReader(open(cpath)))
    names = sorted({k[:-8] for k in rows[0] if k.endswith('_clear_m') and k != 'min_clear_m'})
    world = et.parse(Path(__file__).resolve().parents[1]
                     / 'src/lawn_mower_gazebo/worlds/lawn.sdf').find('world')
    tracks = audit.actor_tracks(world)
    blade = [(float(r['sim_s']), r['blade_rad_s'], r['state']) for r in csv.DictReader(open(auto))
             if r.get('sim_s') and r.get('state')]
    ansi = re.compile(r'\x1b\[[0-9;]*m')
    guard = []
    for line in open(log, errors='replace'):
        line = ansi.sub('', line)
        m = re.search(r'(ESCAPE|YIELD_PREDICT|STOP_PREDICT|YIELD)[^s]*sim=([0-9.]+)', line)
        if m:
            guard.append((float(m.group(2)), line.split(']: ', 1)[-1].strip()[:90]))
    for n in names:
        ts = [(float(r['world_s']), float(r[n + '_clear_m'])) for r in rows]
        iv = audit.overlap_intervals([t for t, _ in ts], [c < thr for _, c in ts])
        for a, b in iv:
            print(f'=== {n}: clearance < {thr} m from {a:.1f} to {b:.1f} s')
            for r in rows:
                t = float(r['world_s'])
                if a - 4 <= t <= b + 2 and abs(t * 2 - round(t * 2)) < 0.03:
                    pos = ('%.2f,%.2f' % audit.actor_at(tracks[n], t)) if n in tracks else 'seated'
                    bl = min(blade, key=lambda x: abs(x[0] - t)) if blade else ('', '', '')
                    print(f'  {t:6.1f} robot ({float(r["robot_x"]):6.2f},{float(r["robot_y"]):6.2f},'
                          f'{float(r["robot_yaw"]):5.2f}) person ({pos}) clear '
                          f'{float(r[n + "_clear_m"]):6.2f} blade {bl[1]} {bl[2]}')
            for t, g in guard:
                if a - 4 <= t <= b + 2:
                    print(f'    guard {t:.1f}: {g}')


if __name__ == '__main__':
    main()
