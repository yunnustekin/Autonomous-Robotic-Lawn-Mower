"""Summarize one V4 run from its launch log, automatic CSV and clearance CSV.

Locale-independent (pure Python). Writes <log>.filtered.txt next to the log.
Usage: python3 tools/analyze_run.py results/<mode>_<stamp>.log
"""
import csv
import re
import sys
from pathlib import Path

PATTERNS = {
    'invalid_joint_velocity': 'Invalid joint velocity',
    'reject_twist': 'REJECT_TWIST',
    'rejected_marker_pose': 'Rejected invalid marker pose',
    'nonfinite_dock_velocity': 'nonfinite',
    'wait_candidates': 'WAIT_CANDIDATES',
    'yield': 'YIELD sim=',
    'yield_predict': 'YIELD_PREDICT sim=',
    'stop_predict': 'STOP_PREDICT sim=',
    'escape': 'ESCAPE',
    'unconfirmed_return_pause': 'unconfirmed LiDAR return',
    'stranded': '-> [STRANDED]',
    'traceback': 'Traceback',
    'process_died': 'process has died',
    'failed_to_make_progress': 'Failed to make progress',
    'grass_pose_failed': 'Grass pose failed',
    'blade_paused': 'blade paused',
    'undock_wait_rear': 'undock paused',
    'event': 'EVENT ',
    'self_filter': 'SELF_FILTER',
}
KEEP = re.compile(r'\] -> \[|dock finished|EVENT |VISUAL |GRASS sim|TEST |new route|'
                  r'Traceback|process has died|REJECT_TWIST|Invalid joint|WAIT_CANDIDATES|'
                  r'YIELD|PREDICT|ESCAPE|SELF_FILTER|blade paused|Failed to make progress|undock paused')
ANSI = re.compile(r'\x1b\[[0-9;]*m')


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main():
    log = Path(sys.argv[1])
    stamp = log.stem.split('_', 1)[1]
    mode = log.stem.split('_', 1)[0]
    counts = dict.fromkeys(PATTERNS, 0)
    kept, last_kept = [], None
    with log.open(errors='ignore') as f:
        for line in f:
            line = ANSI.sub('', line.rstrip())
            for k, p in PATTERNS.items():
                if p in line:
                    counts[k] += 1
            if KEEP.search(line) and line != last_kept:
                if 'Invalid joint' in line and counts['invalid_joint_velocity'] > 5:
                    continue
                kept.append(line[:260])
                last_kept = line
    out = log.with_suffix('.filtered.txt')
    out.write_text('\n'.join(kept) + '\n')
    print(f'run={log.name} filtered_lines={len(kept)} -> {out.name}')
    for k, v in counts.items():
        print(f'  {k}: {v}')
    docks = [line for line in kept if 'dock finished' in line]
    print('  docking results:')
    for d in docks:
        print('    ' + d.split(']: ', 1)[-1])
    vis = [line for line in kept if 'VISUAL ' in line]
    if vis:
        print('  last visual: ' + vis[-1].split('VISUAL ', 1)[-1])

    auto = log.parent / f'auto_{mode}_{stamp}.csv'
    if auto.exists():
        rows = [r for r in csv.DictReader(auto.open()) if r.get('state')]
        if rows:
            t0, t1 = fnum(rows[0]['sim_s']), fnum(rows[-1]['sim_s'])
            blade_on = [r for r in rows if (fnum(r['blade_rad_s']) or 0) > 0]
            near = [(fnum(r['person_m']), r) for r in rows
                    if fnum(r['person_m']) is not None and fnum(r['person_m']) < 1e6]
            bad = [r for r in blade_on if fnum(r['person_m']) is not None
                   and fnum(r['person_m']) < 1.65]
            print(f'  auto csv: rows={len(rows)} sim={t0}..{t1} soc_end={rows[-1]["soc"]} '
                  f'bin_end={rows[-1]["bin"]} cut_m3_end={rows[-1]["cut_m3"]}')
            print(f'  blade-on rows={len(blade_on)}; blade-on with LiDAR person point '
                  f'< 1.65 m: {len(bad)}')
            if near:
                m = min(near, key=lambda a: a[0])
                print(f'  min LiDAR person distance={m[0]:.3f} m at {m[1]["sim_s"]} s '
                      f'state={m[1]["state"]} blade={m[1]["blade_rad_s"]}')
            states = []
            for r in rows:
                if not states or states[-1][1] != r['state']:
                    states.append((r['sim_s'], r['state']))
            print('  state sequence: ' + ' '.join(s for _, s in states[:60]))
    cands = [c for c in sorted(log.parent.glob('clearance_*.csv'))
             if stamp <= c.stem.split('_', 1)[1] <= stamp[:9] + '235959']
    if len(sys.argv) > 2:
        cands = [Path(sys.argv[2])]
    if cands:
        sys.path.insert(0, str(Path(__file__).parent))
        import audit
        print(f'  clearance file {cands[0].name} (ground truth, observation only):')
        audit.summarize(str(cands[0]))
        # V5: blade state versus ground-truth clearance (1 Hz telemetry rows
        # matched to the nearest audit sample; observation only)
        if auto.exists():
            import bisect
            gt = [(float(r['world_s']), float(r['min_clear_m']), r['min_person'])
                  for r in csv.DictReader(cands[0].open())]
            gts = [g[0] for g in gt]
            on = 0
            close = []
            for r in csv.DictReader(auto.open()):
                t, b = fnum(r.get('sim_s')), fnum(r.get('blade_rad_s'))
                if t is None or not b or not gts:
                    continue
                k = bisect.bisect_left(gts, t)
                cand = [gt[j] for j in (k - 1, k) if 0 <= j < len(gt)]
                g = min(cand, key=lambda a: abs(a[0] - t))
                if abs(g[0] - t) > 0.5:
                    continue
                on += 1
                if g[1] < 1.33:     # 1.65 m from the axle ~ 1.33 m from the outline
                    close.append((round(t, 1), g[1], g[2]))
            print(f'  blade-on telemetry rows matched to ground truth: {on}; with '
                  f'footprint clearance < 1.33 m: {len(close)} {close[:8]}')

if __name__ == '__main__':
    main()
