"""Pre-dock pose alternatives for bounded station recovery (pure Python).

All alternatives keep the nominal heading toward the marker, so the camera
still looks straight at it. They step further back from the station along its
normal and sideways by a small amount that keeps the 18 cm marker inside the
60 degree camera field of view. Each candidate must still be collision-free
in the static map (checked by the caller); the visual servo then removes the
remaining offset, and the unchanged alignment gate decides success.
"""
import math

# (extra distance back from the station [m], lateral offset [m])
OFFSETS = ((0.0, 0.0), (0.4, 0.0), (0.4, 0.3), (0.4, -0.3))


def predock_candidates(x, y, yaw, offsets=OFFSETS):
    out = []
    c, s = math.cos(yaw), math.sin(yaw)
    for back, lat in offsets:
        out.append((x - back * c - lat * s, y - back * s + lat * c, yaw))
    return out


def marker_in_view(cand, nominal, hfov=1.047, standoff=1.5, margin=0.7):
    """True if the marker (`standoff` ahead of the nominal pose) lies within
    `margin` x half the horizontal field of view seen from `cand`."""
    mx = nominal[0] + standoff * math.cos(nominal[2])
    my = nominal[1] + standoff * math.sin(nominal[2])
    bearing = math.atan2(my - cand[1], mx - cand[0]) - cand[2]
    bearing = math.atan2(math.sin(bearing), math.cos(bearing))
    return abs(bearing) <= margin * hfov / 2.0
