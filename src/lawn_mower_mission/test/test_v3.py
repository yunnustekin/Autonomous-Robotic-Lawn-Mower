import math
import cv2
import numpy as np
import pytest
from lawn_mower_mission.aruco_utils import MarkerDetector
from lawn_mower_mission.drive_guard import checked, limit_approach
from lawn_mower_mission.grass_model import GrassField


@pytest.mark.parametrize('bad', [math.inf, -math.inf, math.nan])
def test_drive_reject(bad):
    assert checked(.2, bad) == checked(bad, .1) == (0., 0.)


def test_drive_limit():
    assert checked(2.,-3.) == (.6,-1.5)
    assert checked(-.1,.4) == (-.1,.4)
    assert limit_approach(.4,[(.6,.3)]) == 0.
    assert limit_approach(-.2,[(.6,.3)]) == -.2
    assert limit_approach(.4,[(1.1,.1)]) == .12
    assert limit_approach(.4,[(1.0,1.)]) == .4
    assert limit_approach(-.2,[(-.7,0)]) == 0.


def test_pnp_invalid_first_valid_fallback(monkeypatch):
    d=MarkerDetector()
    K=np.array([[500.,0,320],[0,500,240],[0,0,1.]])
    rv=np.array([math.pi,0.,0.])
    tv=np.array([0.,0.,.4])
    corners=cv2.projectPoints(d.obj_pts,rv,tv,K,None)[0].reshape(4,2)
    output=iter([(True,np.full(3,np.nan),tv),(True,rv,tv)])
    monkeypatch.setattr(cv2,'solvePnP',lambda *a,**kw:next(output))
    assert np.allclose(d.estimate_pose(corners,K)[1],tv)
    monkeypatch.setattr(cv2,'solvePnP',lambda *a,**kw:(True,rv,np.full(3,np.nan)))
    assert d.estimate_pose(corners,K) is None
    assert d.estimate_pose(corners*np.nan,K) is None


def test_mow_one_patch():
    f=GrassField(-1,1,-1,1,initial_height=(.12,.12))
    assert len(f.overgrown_patches(.08))==1
    for x,y in zip(f.cx.flat,f.cy.flat):
        f.mow(x,y,.25)
    assert not f.overgrown_patches(.08)
    assert np.allclose(f.height,.03)
