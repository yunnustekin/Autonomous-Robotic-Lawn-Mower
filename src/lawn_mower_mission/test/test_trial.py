import math

import pytest

from lawn_mower_mission.energy_model import BatteryModel, BinModel, needs_service
from lawn_mower_mission.trial import blade_allowed, Trial


@pytest.mark.parametrize('mode', ['normal', 'charge', 'unload'])
def test_interrupt(mode):
    b, h = BatteryModel(0.6), BinModel()
    trial = Trial(mode)
    assert not trial.observe(0.001, b, h)
    assert trial.observe(0.005, b, h) == (mode != 'normal')
    expected = mode if mode != 'normal' else None
    assert needs_service(b.soc, h.level, 0.06, 0.12) == expected
    b.soc, h.level = 1.0, 0.0
    assert not trial.observe(0.04, b, h)
    assert (b.soc, h.level) == (1.0, 0.0)


def test_blade():
    assert blade_allowed(True, math.inf, 1.5, 0.1, True)
    for age in [-1, 0.76, math.inf]:
        assert not blade_allowed(True, math.inf, 1.5, age, True)
    for distance in [0.1, 1.5, math.nan]:
        assert not blade_allowed(True, distance, 1.5, 0.1, True)
    assert not blade_allowed(True, 2, 1.5, 0.1, False)


def test_alignment():
    from lawn_mower_mission.trial import aligned
    assert aligned(0.37, 0.35, 0.04, -0.03)
    assert not aligned(0.20, 0.35, 0.04, 0.0)
    assert not aligned(0.36, 0.35, 0.20, 0.0)
    assert not aligned(0.36, 0.35, 0.02, 0.4)


def test_restart_margin():
    assert not blade_allowed(True, 1.65, 1.65, .01, True, True)
    assert blade_allowed(True, 1.75, 1.65, .01, True, True)
    assert not blade_allowed(True, 1.75, 1.65, .01, True, False)
    assert blade_allowed(True, 1.86, 1.65, .01, True, False)
