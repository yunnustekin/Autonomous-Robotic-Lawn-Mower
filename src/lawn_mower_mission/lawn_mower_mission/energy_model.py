"""Simulated battery and grass-bin models (pure Python, unit-testable)."""


class BatteryModel:
    """State of charge in [0, 1]. Drain = idle + motion + blade terms (per second).

    The rates are deliberately "fast" so that a full charge/discharge cycle
    happens within a few minutes of simulated time (good for the demo video).
    """

    def __init__(self, soc=1.0, idle_rate=0.0005, motion_rate=0.002,
                 blade_rate=0.0015, charge_rate=0.02):
        self.soc = soc
        self.idle_rate = idle_rate          # 1/s
        self.motion_rate = motion_rate      # 1/s per (m/s)
        self.blade_rate = blade_rate        # 1/s while blade spins
        self.charge_rate = charge_rate      # 1/s while connected to charger
        self.charging = False

    def step(self, dt, speed=0.0, blade_on=False):
        if self.charging:
            self.soc = min(1.0, self.soc + self.charge_rate * dt)
        else:
            drain = self.idle_rate + self.motion_rate * abs(speed)
            if blade_on:
                drain += self.blade_rate
            self.soc = max(0.0, self.soc - drain * dt)
        return self.soc

    @property
    def empty(self):
        return self.soc <= 0.0

    def energy_per_meter(self, cruise_speed, blade_on=True):
        """SOC used per metre travelled at cruise_speed (for route planning)."""
        per_s = self.idle_rate + self.motion_rate * cruise_speed
        if blade_on:
            per_s += self.blade_rate
        return per_s / max(cruise_speed, 1e-3)


class BinModel:
    """Grass collection bin, fill level in [0, 1]."""

    def __init__(self, capacity_m3=1.5, level=0.0, empty_rate=0.1):
        self.capacity = capacity_m3
        self.level = level
        self.empty_rate = empty_rate        # fraction / s while unloading
        self.unloading = False

    def add(self, volume_m3):
        self.level = min(1.0, self.level + volume_m3 / self.capacity)
        return self.level

    def step(self, dt):
        if self.unloading:
            self.level = max(0.0, self.level - self.empty_rate * dt)
        return self.level

    @property
    def full(self):
        return self.level >= 1.0


def needs_service(soc, bin_level, soc_needed_to_return, soc_reserve=0.1,
                  bin_threshold=0.95):
    """Decide whether the mower must interrupt mowing.

    Returns 'charge', 'unload' or None. Charging has priority because an
    empty battery strands the robot. The robot goes to charge when its SOC
    would drop below the reserve after driving back to the charger.
    """
    if soc - soc_needed_to_return <= soc_reserve:
        return 'charge'
    if bin_level >= bin_threshold:
        return 'unload'
    return None


def service_decision(soc, bin_level, soc_to_charger, soc_via_unloader,
                     soc_reserve=0.1, bin_threshold=0.95):
    """V4 station selection with an energy budget for the unloading detour.

    soc_to_charger:    SOC needed to drive from here to the charger.
    soc_via_unloader:  SOC needed for here -> unloader -> charger.
    Returns 'charge', 'unload' or None. An unloading trip is only started if
    the robot can still reach the charger afterwards with the reserve left;
    otherwise it charges first (the full bin triggers unloading after that).
    """
    if soc - soc_to_charger <= soc_reserve:
        return 'charge'
    if bin_level >= bin_threshold:
        if soc - soc_via_unloader <= soc_reserve:
            return 'charge'
        return 'unload'
    return None
