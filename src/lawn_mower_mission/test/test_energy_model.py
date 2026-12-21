from lawn_mower_mission.energy_model import BatteryModel, BinModel, needs_service
import pytest


def test_battery_drain_and_charge():
    b = BatteryModel(soc=0.5)
    b.step(10.0, speed=0.0, blade_on=False)
    idle = 0.5 - b.soc
    b2 = BatteryModel(soc=0.5)
    b2.step(10.0, speed=0.5, blade_on=True)
    assert 0.5 - b2.soc > idle > 0
    b.charging = True
    for _ in range(1000):
        b.step(1.0)
    assert b.soc == 1.0


def test_battery_never_negative():
    b = BatteryModel(soc=0.01)
    b.step(1000.0, speed=1.0, blade_on=True)
    assert b.soc == 0.0 and b.empty


def test_bin_fill_and_empty():
    bn = BinModel(capacity_m3=1.0)
    bn.add(0.4)
    assert bn.level == pytest.approx(0.4)
    bn.add(5.0)
    assert bn.full
    bn.unloading = True
    for _ in range(100):
        bn.step(1.0)
    assert bn.level == 0.0


def test_needs_service_priorities():
    assert needs_service(0.9, 0.2, 0.05) is None
    assert needs_service(0.9, 0.97, 0.05) == 'unload'
    assert needs_service(0.15, 0.97, 0.05) == 'charge'   # charge has priority
    assert needs_service(0.3, 0.0, 0.25, soc_reserve=0.1) == 'charge'


def test_energy_per_meter_positive():
    assert BatteryModel().energy_per_meter(0.4) > 0
