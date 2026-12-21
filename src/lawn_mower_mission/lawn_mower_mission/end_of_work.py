"""V6.1 end-of-work servicing logic (pure Python, no ROS).

When fresh grass data reports *zero* overgrown targets continuously for
IDLE_TIME simulated seconds, the robot empties the bin (if needed and
affordable) and then charges, staying docked at the charger in STANDBY until
new targets appear. Missing / stale grass data, blacklisted or unreachable
targets never count as "no grass".
"""

IDLE_TIME = 30.0        # s of continuous, fresh "zero targets" before servicing
GRASS_STALE = 3.0       # s: grass/overgrown is published at 1 Hz


class IdleTimer:
    """Measures how long fresh grass data has continuously reported zero targets."""

    def __init__(self, idle_time=IDLE_TIME, stale=GRASS_STALE):
        self.idle_time = idle_time
        self.stale = stale
        self.since = None

    def reset(self):
        self.since = None

    def update(self, now, n_targets, data_time):
        """Return the continuous idle duration (0 when not idle).

        n_targets: raw number of overgrown patches in the last message (None
        if no message yet); data_time: receive time of that message.
        """
        fresh = data_time is not None and n_targets is not None and now - data_time <= self.stale
        if not fresh or n_targets > 0:
            self.since = None
            return 0.0
        if self.since is None:
            self.since = now
        return now - self.since

    def expired(self, now):
        return self.since is not None and now - self.since >= self.idle_time


def grass_present(now, n_targets, data_time, stale=GRASS_STALE):
    """Return True only for fresh data reporting at least one overgrown patch."""
    return (data_time is not None and n_targets is not None
            and now - data_time <= stale and n_targets > 0)


def end_of_work_service(soc, bin_level, soc_via_unloader, soc_reserve, bin_empty_level):
    """Return the first station of the end-of-work sequence: 'unload' or 'charge'.

    Unload first if the bin is above the empty level AND the unloader -> charger
    trip keeps the reserve (existing V4 energy-budget rule); otherwise charge
    first (the sequence then unloads and returns to the charger).
    """
    if bin_level > bin_empty_level and soc - soc_via_unloader > soc_reserve:
        return 'unload'
    return 'charge'


def after_service(kind, soc, bin_level, soc_via_unloader, soc_reserve, bin_empty_level,
                  charge_full, grass):
    """Return the next step after a completed end-of-work service at `kind`.

    Returns one of
      'resume'  - new grass: undock and plan a fresh route
      'standby' - stay docked at the charger (READY)
      'unload'  - undock and go to the unloader
      'charge'  - undock and go to the charger
    """
    if grass:
        return 'resume'
    if kind == 'charge':
        if bin_level > bin_empty_level and soc - soc_via_unloader > soc_reserve:
            return 'unload'                 # charged first, bin still to empty
        return 'standby'
    return 'charge'                         # unloaded: finish at the charger
