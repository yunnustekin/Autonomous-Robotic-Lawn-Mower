"""V6.1 end-of-work servicing tests.

Idle timer, service order, energy priority, standby, automatic resumption and
stale grass data.
"""
from lawn_mower_mission.end_of_work import (after_service, end_of_work_service,
                                            grass_present, IDLE_TIME, IdleTimer)

R, E, FULL = 0.12, 0.02, 0.98


def test_idle_timer_needs_30s_of_fresh_zero_targets():
    t = IdleTimer()
    for k in range(0, 30):
        t.update(100.0 + k, 0, 100.0 + k)
        assert not t.expired(100.0 + k)
    t.update(130.0, 0, 130.0)
    assert t.expired(130.0) and IDLE_TIME == 30.0


def test_idle_timer_resets_when_targets_appear():
    t = IdleTimer()
    for k in range(25):
        t.update(float(k), 0, float(k))
    t.update(25.0, 2, 25.0)                 # new grass -> reset
    for k in range(26, 50):
        t.update(float(k), 0, float(k))
    assert not t.expired(49.0)              # only 23 s since the reset
    t.update(56.0, 0, 56.0)
    assert t.expired(56.0)


def test_missing_or_stale_grass_data_never_counts_as_no_grass():
    t = IdleTimer()
    for k in range(100):                    # no message at all
        t.update(float(k), None, None)
    assert not t.expired(99.0)
    for k in range(100, 200):               # last message at 100 s, now stale
        t.update(float(k), 0, 100.0)
    assert not t.expired(199.0)
    assert not grass_present(10.0, 3, 0.0)  # stale "grass" is not grass either
    assert grass_present(10.0, 3, 9.5)


def test_blacklisted_or_unreachable_targets_keep_timer_reset():
    # the timer uses the RAW overgrown count: 1 blacklisted target is still grass
    t = IdleTimer()
    for k in range(60):
        t.update(float(k), 1, float(k))
    assert not t.expired(59.0)


def test_service_order_unload_first_when_affordable():
    assert end_of_work_service(0.6, 0.9, 0.1, R, E) == 'unload'
    assert end_of_work_service(0.6, 0.01, 0.1, R, E) == 'charge'      # bin already empty


def test_energy_priority_charge_first_then_unload_then_charger():
    assert end_of_work_service(0.20, 0.9, 0.15, R, E) == 'charge'     # detour unaffordable
    # after charging: bin still full -> unload, then back to the charger
    assert after_service('charge', FULL, 0.9, 0.15, R, E, FULL, False) == 'unload'
    assert after_service('unload', 0.9, 0.0, 0.15, R, E, FULL, False) == 'charge'
    assert after_service('charge', FULL, 0.0, 0.15, R, E, FULL, False) == 'standby'


def test_standby_only_after_charging_with_empty_bin():
    assert after_service('charge', FULL, 0.01, 0.1, R, E, FULL, False) == 'standby'
    assert after_service('unload', 0.6, 0.0, 0.1, R, E, FULL, False) == 'charge'


def test_new_grass_resumes_after_current_service():
    for kind in ('charge', 'unload'):
        assert after_service(kind, 0.7, 0.5, 0.1, R, E, FULL, True) == 'resume'
