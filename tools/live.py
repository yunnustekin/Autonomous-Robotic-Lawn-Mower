"""ME48B canlı terminal paneli (salt okunur).  Kullanım: bash demo.sh live

Sabit konumlu, titremeyen, ~4 Hz güncellenen terminal paneli. Yalnızca var
olan ROS konularını dinler; hiçbir şey yayınlamaz, hiçbir parametre veya
servis çağırmaz. Hiç gelmemiş veri "—", 3 s'den eski veri "eski" olarak
gösterilir (geçerli sıfırdan ayrı tutulur). Çıkış: Ctrl+C veya q.
"""
import json
import math
import os
import re
import select
import shutil
import signal
import traceback
import sys
import termios
import threading
import time
import tty

STALE = 3.0
ANSI = re.compile(r'\x1b\[[0-9;]*m')
C = dict(r='\x1b[31m', g='\x1b[32m', y='\x1b[33m', b='\x1b[34m', m='\x1b[35m', c='\x1b[36m',
         w='\x1b[37m', d='\x1b[2m', B='\x1b[1m', x='\x1b[0m')

STATE_TR = {
    'WAIT_SYSTEM': ('Sistem bekleniyor', 'y'), 'PLAN': ('Rota planlanıyor', 'c'),
    'GOTO_PATCH': ('Parsele gidiyor', 'c'), 'MOW_PATCH': ('Biçiyor', 'g'),
    'GOTO_STATION': ('İstasyona gidiyor', 'y'), 'DOCK': ('Yanaşıyor', 'y'),
    'SERVICE': ('Serviste (şarj/boşaltma)', 'm'), 'UNDOCK': ('İstasyondan çıkıyor', 'y'),
    'STRANDED': ('MAHSUR KALDI', 'r'), 'IDLE': ('Boşta', 'd'),
    'STANDBY': ('Hazır · yeni hedef bekleniyor (şarjda)', 'g'),
}
GUARD_TR = {
    'OK': ('Normal sürüş', 'g'), 'IDLE': ('Komut yok (boşta)', 'd'),
    'SLOW_PERSON': ('Yavaşlıyor: insan yakın', 'y'), 'STOP_PERSON': ('Durdu: insan önünde', 'r'),
    'YIELD_PREDICT': ('Yol veriyor (tahmin)', 'y'), 'STOP_PREDICT': ('Durdu (tahmin)', 'r'),
    'ESCAPE': ('KAÇIŞ manevrası', 'm'), 'WAIT_CANDIDATES': ('Bekliyor: algı verisi eski', 'r'),
    'REJECT_TWIST': ('Geçersiz komut reddedildi', 'r'),
}


class Data:
    """Last value + wall-clock arrival time per key (thread safe enough for
    single assignments under the GIL)."""

    def __init__(self):
        self.v, self.t = {}, {}
        self.transitions = []           # (sim_s, state)
        self.events = []
        self.cut = None                 # m3 summed since monitor start

    def put(self, k, val):
        if k == 'clock' and val != self.v.get('clock'):
            self.clock_moved = time.monotonic()     # sim time advanced
        self.v[k], self.t[k] = val, time.monotonic()

    clock_moved = None

    def get(self, k):
        if k not in self.v:
            return None, 'none'
        return self.v[k], 'stale' if time.monotonic() - self.t[k] > STALE else 'ok'


def ros_thread(d, stop):
    import rclpy
    from geometry_msgs.msg import PoseArray
    from nav2_msgs.action import NavigateToPose
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import BatteryState, LaserScan, Image, Imu
    from nav_msgs.msg import Odometry
    from std_msgs.msg import Float32, Float64, String
    from tf2_ros import Buffer, TransformListener

    from rclpy.signals import SignalHandlerOptions
    # V6: rclpy must not install its own SIGINT handler from this worker
    # thread; Ctrl+C is handled by the main thread, which then stops and
    # joins this thread before the interpreter exits (no C++ terminate).
    rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
    n = Node(f'mower_live_{os.getpid()}')
    tfb = Buffer()
    TransformListener(tfb, n)

    def sim_now():
        v, _ = d.get('clock')
        return v

    def on_state(m):
        prev, _ = d.get('state')
        if m.data != prev:
            d.transitions.append((sim_now(), m.data))
            del d.transitions[:-12]
        d.put('state', m.data)

    def on_vol(m):
        d.cut = (d.cut or 0.0) + m.data
        d.put('cut', d.cut)

    def on_event(m):
        d.events.append((sim_now(), m.data))
        del d.events[:-6]

    def on_target(m):
        try:
            d.put('target', json.loads(m.data))
        except ValueError:
            pass

    subs = [
        (Clock, 'clock', lambda m: d.put('clock', m.clock.sec + m.clock.nanosec * 1e-9), 'sensor'),
        (String, 'mission/state', on_state, 10),
        (String, 'mission/target', on_target, 10),
        (String, 'mission/event', on_event, 10),
        (BatteryState, 'battery_state', lambda m: d.put('soc', m.percentage), 'sensor'),
        (Float32, 'bin_level', lambda m: d.put('bin', m.data), 'sensor'),
        (Float64, 'blade_cmd', lambda m: d.put('blade', m.data), 'sensor'),
        (String, 'blade/status', lambda m: d.put('bstat', m.data), 10),
        (Float32, 'people/nearest_distance', lambda m: d.put('person', m.data), 'sensor'),
        (String, 'drive_guard/status', lambda m: d.put('guard', m.data), 10),
        (PoseArray, 'grass/overgrown', lambda m: d.put('overgrown', len(m.poses)), 10),
        (Float32, 'grass/mowed_fraction', lambda m: d.put('below8', m.data), 10),
        (Float64, 'grass/mowed_volume', on_vol, 50),
        (String, 'dock/status', lambda m: d.put('dock', m.data), 10),
        (NavigateToPose.Impl.FeedbackMessage, 'navigate_to_pose/_action/feedback',
         lambda m: d.put('goal_dist', m.feedback.distance_remaining), 10),
        (LaserScan, 'scan', lambda m: d.put('s_scan', 1), 'sensor'),
        (Imu, 'imu', lambda m: d.put('s_imu', 1), 'sensor'),
        (Image, 'camera/image_raw', lambda m: d.put('s_cam', 1), 'sensor'),
        (Odometry, 'odometry/filtered', lambda m: d.put('s_odom', 1), 'sensor'),
    ]
    for cls, topic, cb, qos in subs:
        n.create_subscription(cls, topic, cb, qos_profile_sensor_data if qos == 'sensor' else qos)

    def tf_tick():
        try:
            tr = tfb.lookup_transform('map', 'base_footprint', rclpy.time.Time())
            q = tr.transform.rotation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            d.put('pose', (tr.transform.translation.x, tr.transform.translation.y, yaw))
        except Exception:               # noqa: BLE001 - TF not available yet
            pass
    n.create_timer(0.25, tf_tick)
    from rclpy.executors import ExternalShutdownException
    try:
        while rclpy.ok() and not stop.is_set():
            rclpy.spin_once(n, timeout_sec=0.1)
    except ExternalShutdownException:
        pass
    except Exception:                   # noqa: BLE001 - reported after the screen is restored
        d.error = traceback.format_exc()
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


# ---------------------------------------------------------------- rendering
def col(text, c):
    return f'{C[c]}{text}{C["x"]}'


def vlen(s):
    return len(ANSI.sub('', s))


def fit(s, width):
    """Pad / cut a string with ANSI codes to exactly `width` visible chars."""
    out, n, i = [], 0, 0
    while i < len(s) and n < width:
        m = ANSI.match(s, i)
        if m:
            out.append(m.group())
            i = m.end()
            continue
        out.append(s[i])
        n += 1
        i += 1
    return ''.join(out) + C['x'] + ' ' * (width - n)


def bar(frac, width, low_bad=True):
    frac = max(0.0, min(1.0, frac))
    full = int(round(frac * width))
    bad = frac < 0.25 if low_bad else frac > 0.85
    warn = frac < 0.4 if low_bad else frac > 0.65
    c = 'r' if bad else 'y' if warn else 'g'
    return col('█' * full, c) + col('░' * (width - full), 'd')


def na(status):
    return col('— veri yok', 'd') if status == 'none' else None


def stale_tag(status):
    return col(' (eski)', 'y') if status == 'stale' else ''


def mmss(s):
    s = int(s)
    return f'{s // 60:02d}:{s % 60:02d}'


def fields(d, barw, compact=False):
    """Return dict of labelled lines (label, value) in priority order."""
    L = {}
    v, st = d.get('clock')
    paused = (st == 'ok' and d.clock_moved is not None
              and time.monotonic() - d.clock_moved > 2.0)
    L['time'] = ('Sim. zamanı', na(st) or col(mmss(v), 'B')
                 + ('' if compact and paused else f' ({v:.0f} s)') + stale_tag(st)
                 + (col(' DURAKLATILDI', 'y') if paused else ''))
    v, st = d.get('state')
    if st == 'none':
        L['state'] = ('Görev', na(st))
    else:
        tr, c = STATE_TR.get(v, (v, 'w'))
        L['state'] = ('Görev', col(tr, c) + col(f' [{v}]', 'd') + stale_tag(st))
    v, st = d.get('guard')
    if st == 'none':
        L['safety'] = ('Güvenlik', na(st))
    else:
        tr, c = GUARD_TR.get(v, (v, 'w'))
        L['safety'] = ('Güvenlik', col(tr, c) + stale_tag(st))
    v, st = d.get('soc')
    L['soc'] = ('Batarya', na(st) or bar(v, barw) + f' {v * 100:5.1f} %' + stale_tag(st))
    v, st = d.get('bin')
    L['bin'] = ('Çim haznesi', na(st) or bar(v, barw, low_bad=False) + f' {v * 100:5.1f} %'
                + stale_tag(st))
    v, st = d.get('blade')
    if st == 'none':
        L['blade'] = ('Bıçak', na(st))
    else:
        on = v > 0
        L['blade'] = ('Bıçak', (col('DÖNÜYOR', 'g') if on else col('DURDU', 'y'))
                      + f' {v:.1f} rad/s' + stale_tag(st))
    v, st = d.get('bstat')
    L['bstat'] = ('Bıçak nedeni', na(st) or col(v, 'd') + stale_tag(st))
    v, st = d.get('person')
    if st == 'none':
        L['person'] = ('Yakın insan', na(st))
    elif not math.isfinite(v):
        L['person'] = ('Yakın insan', col('algılanmadı', 'g') + stale_tag(st))
    else:
        c = 'r' if v < 1.65 else 'y' if v < 3.0 else 'g'
        L['person'] = ('Yakın insan', col(f'{v:.2f} m', c)
                       + ('' if compact else col(' (LiDAR, bıçak ekseninden)', 'd')) + stale_tag(st))
    v, st = d.get('target')
    if st == 'none':
        L['target'] = ('Hedef parsel', col('— yeni hedefte gelir', 'd'))
        L['remain'] = ('Rota kalan', col('— yeni hedefte gelir', 'd'))
    elif not v:
        L['target'] = ('Hedef parsel', col('yok (rota bitti)', 'd'))
        L['remain'] = ('Rota kalan', '0 parsel')
    else:
        L['target'] = ('Hedef parsel', col(f'{tuple(v.get("patch", []))}', 'B')
                       + f'  ({v.get("x", 0):.1f}, {v.get("y", 0):.1f}) m')
        L['remain'] = ('Rota kalan', f'{len(v.get("remaining", []))} parsel')
    v, st = d.get('overgrown')
    L['overgrown'] = ('Uzun çimli', na(st) or f'{v} parsel' + stale_tag(st))
    v, st = d.get('goal_dist')
    if st == 'none':
        L['goal'] = ('Hedefe mesafe', col('— (Nav2 hedefi yok)', 'd'))
    elif st == 'stale':
        L['goal'] = ('Hedefe mesafe', col(f'{v:.2f} m (eski: Nav2 hedefi yok)', 'd'))
    else:
        L['goal'] = ('Hedefe mesafe', f'{v:.2f} m' + ('' if compact else col(' (Nav2)', 'd')))
    v, st = d.get('pose')
    L['pose'] = ('Konum (map)', na(st) or (f'x {v[0]:.2f} y {v[1]:.2f} m' if compact else
                 f'x {v[0]:6.2f}  y {v[1]:6.2f} m  ψ {math.degrees(v[2]):4.0f}°') + stale_tag(st))
    v, st = d.get('cut')
    L['cut'] = ('Kesim/izleme', na(st) or f'{v:.3f} m³'
                + ('' if compact else col(' (bu panel açıldığından beri)', 'd')) + stale_tag(st))
    v, st = d.get('below8')
    L['below8'] = ('8 cm altı çim', na(st) or f'{v * 100:.1f} %' + stale_tag(st))
    v, st = d.get('dock')
    if st != 'none':
        try:
            j = json.loads(v)
            txt = f'{j.get("station", "?")} ID {j.get("marker_id", "?")} {j.get("phase", "")}'
            if j.get('d') is not None:
                txt += f' d={j["d"]:.2f} m'
            L['dock'] = ('Yanaşma', txt + stale_tag(st))
        except (ValueError, TypeError, KeyError):
            pass
    parts = []
    for k, name in (('clock', 'saat'), ('s_scan', 'LiDAR'), ('s_imu', 'IMU'), ('s_cam', 'kamera'),
                    ('s_odom', 'EKF'), ('state', 'görev'), ('soc', 'batarya')):
        _, st = d.get(k)
        parts.append(col(name, 'g' if st == 'ok' else 'y' if st == 'stale' else 'r'))
    L['link'] = ('Bağlantı', ' '.join(parts))
    return L


def render(d, cols, rows):
    compact = cols < 100 or rows < 24
    barw = 10 if compact else 20
    L = fields(d, barw, compact)
    lines = []
    title = ' ME48B Çim Biçme Robotu · Canlı Panel '
    tail = 'salt okunur · q/Ctrl+C çıkış '
    lines.append(col(fit(title + ' ' * max(0, cols - len(title) - len(tail)) + tail, cols), 'B'))
    # priority-ordered pairs (left, right)
    pairs = [('time', 'state'), ('soc', 'safety'), ('bin', 'person'), ('blade', 'target'),
             ('cut', 'goal'), ('below8', 'remain'), ('pose', 'overgrown')]
    if 'dock' in L:
        pairs.append(('dock', None))
    singles = ['bstat', 'link']
    if cols >= 70:
        half = cols // 2
        lw = 14 if compact else 17
        for a, b in pairs:
            la, va = L[a]
            left = fit(col(fit(la, lw - 1), 'c') + ' ' + va, half - 1)
            right = ''
            if b:
                lb, vb = L[b]
                right = col(fit(lb, lw - 1), 'c') + ' ' + vb
            lines.append(left + col('│', 'd') + fit(right, cols - half))
    else:                               # very narrow: one column
        lw = 14
        for a, b in pairs:
            for k in (a, b):
                if k:
                    la, va = L[k]
                    lines.append(fit(col(fit(la, lw - 1), 'c') + ' ' + va, cols))
    for k in singles:
        la, va = L[k]
        lines.append(fit(col(fit(la, 13), 'c') + ' ' + va, cols))
    # recent transitions / events fill the remaining rows
    lines.append(col(fit('─ Son görev geçişleri ' + '─' * cols, cols), 'd'))
    free = rows - len(lines)
    items = [(t, f'{STATE_TR.get(s, (s,))[0]}', 'w') for t, s in d.transitions]
    items += [(t, f'olay: {e}', 'y') for t, e in d.events]
    items.sort(key=lambda a: (a[0] is None, a[0] or 0))
    if not items:
        items = [(None, 'henüz geçiş görülmedi (izleme başladıktan sonra kaydedilir)', 'd')]
    for t, txt, c in items[-max(free, 0):] if free > 0 else []:
        stamp = mmss(t) if t is not None else '--:--'
        lines.append(fit(col(stamp, 'd') + '  ' + col(txt, c), cols))
    lines = lines[:rows]
    while len(lines) < rows:
        lines.append(' ' * cols)
    return lines


def main():
    if '--selftest' in sys.argv:        # offline render check, no ROS
        d = Data()
        for k, v in dict(clock=754.2, state='MOW_PATCH', guard='ESCAPE', soc=0.31, bin=0.72,
                         blade=0.0, bstat='PAUSED: person point 1.20 m', person=1.2,
                         target={'patch': [7, 5], 'x': 0.0, 'y': 1.0, 'remaining': [[4, 6]]},
                         overgrown=5, goal_dist=0.0, pose=(-0.8, 1.2, 1.5), cut=0.0,
                         below8=0.94).items():
            d.put(k, v)
        d.transitions = [(700.0, 'GOTO_PATCH'), (720.5, 'MOW_PATCH')]
        for cols, rows in ((80, 14), (80, 18), (120, 30), (60, 20)):
            print(f'--- {cols}x{rows}')
            for line in render(d, cols, rows):
                assert vlen(line) == cols, (cols, vlen(line), line)
                print(ANSI.sub('', line))
        return
    d, stop = Data(), threading.Event()
    th = threading.Thread(target=ros_thread, args=(d, stop), daemon=True)
    th.start()
    out = sys.stdout
    fd = sys.stdin.fileno() if sys.stdin.isatty() else None
    old = termios.tcgetattr(fd) if fd is not None else None
    signal.signal(signal.SIGWINCH, lambda *_: None)    # size is re-read every frame
    try:
        if fd is not None:
            tty.setcbreak(fd)
        out.write('\x1b[?1049h\x1b[?25l\x1b[2J')         # alternate screen, hide cursor
        prev = None
        while True:
            size = shutil.get_terminal_size((80, 18))
            lines = render(d, max(size.columns, 40), max(size.lines, 8))
            if size != prev:
                out.write('\x1b[2J')
                prev = size
            # overwrite in place: home cursor, no clear -> no flicker
            out.write('\x1b[H' + '\r\n'.join(lines) + C['x'])
            out.flush()
            if fd is not None and select.select([sys.stdin], [], [], 0.25)[0]:
                if sys.stdin.read(1) in ('q', 'Q'):
                    break
            elif fd is None:
                time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)   # a 2nd Ctrl+C cannot break the cleanup
        stop.set()
        if old is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
        out.write('\x1b[0m\x1b[?25h\x1b[?1049l')
        out.flush()
        th.join(timeout=3.0)            # ROS node destroyed + context shut down in order
        if getattr(d, 'error', None):
            sys.stderr.write('live.py: ROS thread error:\n' + d.error)


if __name__ == '__main__':
    main()
