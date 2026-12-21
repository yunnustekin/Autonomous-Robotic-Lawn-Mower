import random

from lawn_mower_mission.route_planner import (nearest_neighbor_order, plan_route,

                                              route_cost, two_opt)


def test_nn_on_a_line():
    targets = [(3, 0), (1, 0), (2, 0)]
    assert nearest_neighbor_order((0, 0), targets) == [1, 2, 0]


def test_two_opt_never_worse_than_nn():
    rng = random.Random(3)
    for _ in range(20):
        targets = [(rng.uniform(-15, 15), rng.uniform(-10, 10)) for _ in range(8)]
        nn = nearest_neighbor_order((0, 0), targets)
        opt, cost = two_opt((0, 0), targets, nn)
        assert cost <= route_cost((0, 0), targets, nn) + 1e-9
        assert sorted(opt) == list(range(8))


def test_plan_route_limits_and_energy():
    targets = [(i * 2.0, 0.0) for i in range(1, 11)]
    assert len(plan_route((0, 0), targets, max_targets=4)) == 4
    # energy only for going out a few metres and back
    route = plan_route((0, 0), targets, max_targets=10, energy_per_meter=0.01,
                       available_energy=0.1, return_point=(0, 0))
    assert route == [0, 1]       # 2 m out + 2 m ... (4 m out, 4 m back = 0.08)
    assert plan_route((0, 0), [], max_targets=3) == []
