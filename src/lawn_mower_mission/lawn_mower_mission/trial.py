"""Simulation-only event injection and blade command interlock."""


def blade_allowed(request, distance, limit, sample_age, mowing, running=True,
                  since_close=float('inf'), hold=0.0):
    """Blade interlock. V4: `since_close` = seconds since a person point was
    last seen inside the restart distance; the blade stays off for `hold` s
    after that, so a person that vanishes from the LiDAR at very close range
    (occlusion, sensor inside the actor mesh) cannot restart the blade."""
    limit = limit if running else limit + 0.20
    return (request and mowing and 0 <= sample_age <= 0.75 and distance > limit
            and since_close >= hold)


# V4 targeted people tests: a long-grass patch is placed where the robot must
# work next to a seated person / across a walker corridor. Only the grass
# model is changed; navigation, perception and safety logic are untouched.
TARGET_PATCHES = {
    'seated': [(3, 8), (5, 6)],  # V5: (3,8) centre (-8, 7) next to seated_person_2
    #                              (feet at ~(-8.7, 7.7)); (5,6) next to seated_person_0
    'crossing': [(7, 5)],    # centre (0, 1); walker_2 walks along x = -1
}


class Trial:
    """Inject a single labelled fault after 5 litres of simulated mowing."""

    def __init__(self, mode):
        if mode not in ('normal', 'charge', 'unload', 'service', 'seated', 'crossing',
                        'endofwork'):
            raise ValueError(mode)
        self.mode = mode
        self.total = 0.0
        self.fired = False

    def observe(self, volume, battery, bin_model):
        self.total += max(0.0, volume)
        if self.fired or self.mode not in ('charge', 'unload', 'service') or self.total < 0.005:
            return False
        if self.mode == 'charge':
            battery.soc = min(battery.soc, 0.12)
        elif self.mode == 'service':     # V5: both at once -> energy rule: charge, then unload
            battery.soc = min(battery.soc, 0.20)
            bin_model.level = 1.0
        else:
            bin_model.level = 1.0
        self.fired = True
        return True


ENDOFWORK_BIN = 0.30    # V6.1 test-only start: no long grass, bin partly full


def aligned(distance, target, lateral, heading):
    """Final confirmation from marker geometry, metres and radians."""
    return (abs(distance - target) <= 0.06 and abs(lateral) <= 0.10
            and abs(heading) <= 0.25)
