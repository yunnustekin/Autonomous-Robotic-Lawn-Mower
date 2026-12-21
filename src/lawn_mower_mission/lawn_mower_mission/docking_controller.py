"""Visual-servoing docking control law (pure Python, unit-testable).

Inputs come from aruco_utils.marker_relative_pose():
  distance  forward distance camera -> marker plane [m]
  lateral   camera offset from the marker normal (+ = robot must go left) [m]
  heading   heading error (+ = robot must turn left) [rad]

Control law: the polar-coordinate kinematic position controller for a
differential-drive robot (Siegwart, Nourbakhsh & Scaramuzza, "Introduction to
Autonomous Mobile Robots", sec. 3.6 - also Lecture 6 "Motion Control"):

    rho   = distance to goal
    alpha = angle between robot heading and the line to the goal
    beta  = goal orientation relative to that line
    v = k_rho * rho,   w = k_alpha * alpha + k_beta * beta

which is locally exponentially stable for k_rho > 0, k_beta < 0 and
k_alpha - k_rho > 0. The goal pose is: camera `target_distance` in front of
the marker, on its normal, facing it. The controller is applied to the wheel
axle centre (the camera sits `cam_offset` ahead of it).
"""
import math

from .geometry import wrap_angle


class DockingController:

    def __init__(self, target_distance=0.35, cam_offset=0.31,
                 k_rho=0.5, k_alpha=1.5, k_beta=-0.6,
                 v_max=0.15, w_max=0.6, final_radius=0.25,
                 position_tolerance=0.015):
        assert k_rho > 0 and k_beta < 0 and k_alpha - k_rho > 0, 'unstable gains'
        self.target_distance = target_distance
        self.cam_offset = cam_offset
        self.k_rho = k_rho
        self.k_alpha = k_alpha
        self.k_beta = k_beta
        self.v_max = v_max
        self.w_max = w_max
        self.final_radius = final_radius
        self.pos_tol = position_tolerance
        self.phase = 'APPROACH'

    def reset(self):
        self.phase = 'APPROACH'

    @staticmethod
    def _clip(v, lim):
        return max(-lim, min(lim, v))

    def goal_frame_pose(self, distance, lateral, heading):
        """Axle-centre pose (x, y, theta) in the goal frame.

        Goal frame: origin at the goal axle position, x pointing into the
        marker, y to the left (as seen facing the marker).
        """
        theta = -heading
        cx = -(distance - self.target_distance)     # camera behind goal -> x < 0
        cy = -lateral                               # marker right = goal -y
        x = cx - self.cam_offset * math.cos(theta) + self.cam_offset
        y = cy - self.cam_offset * math.sin(theta)
        return x, y, theta

    def compute(self, distance, lateral, heading):
        """Return (v, w, done)."""
        remaining = distance - self.target_distance
        # hard stop when (nearly) touching the station, otherwise stop when
        # the pose is reached; a slight overshoot is corrected by reversing
        if remaining <= -0.05 or (remaining <= 0.0 and abs(heading) < 0.1):
            self.phase = 'DOCKED'
            return 0.0, 0.0, True
        x, y, theta = self.goal_frame_pose(distance, lateral, heading)
        rho = math.hypot(x, y)
        if rho < self.pos_tol:
            self.phase = 'DOCKED'
            return 0.0, 0.0, True
        self.phase = 'FINAL' if rho < self.final_radius else 'APPROACH'
        # vector from robot to goal is (-x, -y)
        alpha = wrap_angle(math.atan2(-y, -x) - theta)
        beta = wrap_angle(-theta - alpha)
        if abs(alpha) > math.pi / 2:
            # goal is behind the robot (overshoot): back up slowly
            alpha_b = wrap_angle(alpha + math.pi)
            beta_b = wrap_angle(-theta - alpha_b)
            v = -min(self.k_rho * rho, 0.5 * self.v_max)
            w = self.k_alpha * alpha_b + self.k_beta * beta_b
            return v, self._clip(w, self.w_max), False
        v = min(self.k_rho * rho, self.v_max)
        w = self.k_alpha * alpha + self.k_beta * beta
        # keep the commanded curvature when the angular speed saturates
        if abs(w) > self.w_max:
            v *= self.w_max / abs(w)
            w = math.copysign(self.w_max, w)
        return v, w, False
