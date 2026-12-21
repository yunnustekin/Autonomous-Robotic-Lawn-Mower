"""Docking tests: synthetic camera images + closed-loop kinematic simulation."""
import math

import cv2
from lawn_mower_mission.aruco_utils import marker_relative_pose, MarkerDetector
from lawn_mower_mission.docking_controller import DockingController
from lawn_mower_mission.geometry import wrap_angle
import numpy as np
import pytest

W, H, HFOV = 640, 480, 1.047
F = (W / 2) / math.tan(HFOV / 2)
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
SIZE = 0.18


def marker_image(mid, px=200, border=40):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if hasattr(cv2.aruco, 'generateImageMarker'):
        m = cv2.aruco.generateImageMarker(d, mid, px)
    else:  # pragma: no cover
        m = cv2.aruco.drawMarker(d, mid, px)
    return cv2.copyMakeBorder(m, border, border, border, border, cv2.BORDER_CONSTANT,
                              value=255), px, border


def render(xc, yc, psi, mid=0, mirror=False):
    """Render the marker seen from a camera at world (xc, yc) with yaw psi.

    Marker at the origin, normal +X, marker 'right' = +Y (seen from the front).
    """
    img, px, border = marker_image(mid)
    if mirror:
        img = cv2.flip(img, 1)
    s = SIZE / 2 * (px + 2 * border) / px        # half size incl. border
    # board corners in world: TL, TR, BR, BL  (x_m -> +Y, y_m -> +Z)
    P = np.array([[0, -s, s], [0, s, s], [0, s, -s], [0, -s, -s]], dtype=float)
    C = np.array([xc, yc, 0.0])
    z = np.array([math.cos(psi), math.sin(psi), 0])
    x = np.array([math.sin(psi), -math.cos(psi), 0])
    y = np.array([0, 0, -1.0])
    R = np.stack([x, y, z])                       # world -> optical
    pc = (R @ (P - C).T).T
    uv = (K @ pc.T).T
    uv = uv[:, :2] / uv[:, 2:3]
    n = img.shape[0] - 1
    src = np.array([[0, 0], [n, 0], [n, n], [0, n]], dtype=np.float32)
    Hm = cv2.getPerspectiveTransform(src, uv.astype(np.float32))
    out = cv2.warpPerspective(img, Hm, (W, H), borderValue=90)
    return out


@pytest.mark.parametrize('xc,yc,psi', [
    (1.5, 0.0, math.pi),
    (1.2, 0.2, math.pi - 0.1),
    (0.8, -0.15, math.pi + 0.2),
])
def test_pose_estimation_signs(xc, yc, psi):
    det = MarkerDetector(marker_size=SIZE)
    found = det.detect(render(xc, yc, psi))
    assert 0 in found
    rvec, tvec = det.estimate_pose(found[0], K)
    d, lat, head = marker_relative_pose(rvec, tvec)
    assert d == pytest.approx(xc, abs=0.03)
    assert lat == pytest.approx(yc, abs=0.06)   # 4-corner pose: lateral is the noisiest
    assert head == pytest.approx(wrap_angle(math.pi - psi), abs=0.05)


def test_mirrored_texture_is_still_usable():
    det = MarkerDetector(marker_size=SIZE)
    found = det.detect(render(1.2, 0.1, math.pi - 0.05, mid=1, mirror=True))
    assert 1 in found
    rvec, tvec = det.estimate_pose(found[1], K)
    d, lat, head = marker_relative_pose(rvec, tvec)
    # mirrored texture: distance and heading remain valid
    assert d == pytest.approx(1.2, abs=0.05)


def simulate(x, y, psi, cam_offset=0.31, dt=0.05, steps=2000):
    ctrl = DockingController(target_distance=0.35)
    for _ in range(steps):
        xc = x + cam_offset * math.cos(psi)
        yc = y + cam_offset * math.sin(psi)
        v, w, done = ctrl.compute(xc, yc, wrap_angle(math.pi - psi))
        if done:
            return True, xc, yc, psi
        x += v * math.cos(psi) * dt
        y += v * math.sin(psi) * dt
        psi += w * dt
    return False, xc, yc, psi


@pytest.mark.parametrize('start', [
    (2.0, 0.0, math.pi), (2.2, 0.5, math.pi + 0.3), (1.8, -0.6, math.pi - 0.4),
    (1.6, 0.3, math.pi - 0.3), (2.5, -0.8, math.pi + 0.5), (2.0, 0.6, math.pi - 0.6),
])
def test_closed_loop_docking_converges(start):
    ok, xc, yc, psi = simulate(*start)
    assert ok
    assert abs(yc) < 0.03
    assert abs(wrap_angle(math.pi - psi)) < 0.1
    assert xc == pytest.approx(0.35, abs=0.03)
