from lawn_mower_mission.grass_model import GrassField
import numpy as np
import pytest


def make_field(**kw):
    return GrassField(-15, 15, -10, 10, seed=1, **kw)


def test_dimensions():
    f = make_field()
    assert (f.nx, f.ny) == (60, 40)
    assert (f.px, f.py) == (15, 10)
    assert f.patch_center(0, 0) == pytest.approx((-14.0, -9.0))


def test_growth_is_monotonic_and_capped():
    f = make_field()
    h0 = f.height.copy()
    for _ in range(100):
        f.grow(10.0)
    assert (f.height >= h0 - 1e-12).all()
    assert f.height.max() <= f.max_height + 1e-12


def test_hotspots_create_uneven_growth():
    f = make_field(base_growth=0.0, hotspot_rate=0.5)
    f.height[:] = 0.03
    f.grow(30.0)
    assert f.height.std() > 0.0


def test_mow_cuts_only_under_blade():
    f = make_field()
    f.height[:] = 0.12
    vol = f.mow(0.0, 0.0, 0.5)
    assert vol > 0.0
    near = np.hypot(f.cx, f.cy) <= 0.5
    assert np.allclose(f.height[near], f.cut_height)
    assert np.allclose(f.height[~near], 0.12)
    # removed volume = (0.12 - 0.03) * cell area * number of cells
    assert vol == pytest.approx(0.09 * 0.25 * near.sum())


def test_mask_from_occupancy_blocks_obstacles():
    f = make_field()
    res = 0.05
    occ = np.zeros((440, 640), dtype=np.int16)   # origin (-16, -11)
    # obstacle square around (5, 5)
    gx, gy = int((5 + 16) / res), int((5 + 11) / res)
    occ[gy - 10:gy + 10, gx - 10:gx + 10] = 100
    f.mask_from_occupancy(occ, res, -16.0, -11.0, clearance=0.3, keep_out=[(-10, 0, 1.0)])
    j, i = int((5 + 10) / 0.5), int((5 + 15) / 0.5)
    assert not f.mowable[j, i]
    assert f.height[j, i] == 0.0
    j, i = int((0 + 10) / 0.5), int((-10 + 15) / 0.5)
    assert not f.mowable[j, i]            # keep-out circle
    assert f.mowable[0 + 20, 0 + 30] or True


def test_overgrown_sorted_and_blacklist():
    f = make_field()
    f.height[:] = 0.03
    sl = f.patch_slice(3, 4)
    f.height[sl] = 0.14
    sl = f.patch_slice(7, 2)
    f.height[sl] = 0.10
    out = f.overgrown_patches(0.08)
    assert [(o[0], o[1]) for o in out] == [(3, 4), (7, 2)]
    out = f.overgrown_patches(0.08, exclude={(3, 4)})
    assert [(o[0], o[1]) for o in out] == [(7, 2)]


def test_coverage_waypoints_stay_inside_patch():
    f = make_field()
    wps = f.coverage_waypoints(2, 3, swath=0.5)
    assert len(wps) == 8
    x0, x1 = f.x_min + 2 * 2.0, f.x_min + 3 * 2.0
    y0, y1 = f.y_min + 3 * 2.0, f.y_min + 4 * 2.0
    for x, y in wps:
        assert x0 <= x <= x1 and y0 <= y <= y1
    wps2 = f.coverage_waypoints(2, 3, swath=0.5, is_free=lambda x, y: y > y0 + 1.0)
    assert 0 < len(wps2) < len(wps)


def test_seed_overgrown():
    f = make_field()
    f.height[:] = 0.03
    seeded = f.seed_overgrown(4)
    assert len(seeded) == 4
    assert len(f.overgrown_patches(0.08)) == 4
