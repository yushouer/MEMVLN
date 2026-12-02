"""Non-blocking, sim-time driven settle / optional yaw scan for VLN recovery.

The state machine only proposes commands. Server must gate each proposed scan
command through its *existing full safety_monitor* before application.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import time


def _bool_env(name, default="off"):
    return os.getenv(name, default).strip().lower() in ("1", "on", "true", "yes")


def _float_env(name, default, minimum, maximum):
    v = float(os.getenv(name, str(default)))
    if not math.isfinite(v) or not (minimum <= v <= maximum):
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
    return v


def _yaw_delta(a, b):
    return math.atan2(math.sin(a-b), math.cos(a-b))


def _xyz(pose):
    return float(pose["x"]), float(pose["y"]), float(pose["yaw"])


@dataclass(frozen=True)
class Step:
    command: tuple[float, float] = (0.0, 0.0)
    events: tuple[str, ...] = ()
    start_vlm: bool = False
    failure: str | None = None


class NavRecoveryV33:
    """Phases idle -> settle -> [scan -> settle_after_scan] -> await -> idle.

    Any timeout or geometry surprise stops/fails closed. No background timers,
    blocking sleeps, oracle target, or changes to A*/MPC/safety thresholds.
    """
    def __init__(self, *, stable_s=0.4, xy_tol_m=0.01, yaw_tol_deg=2.0,
                 settle_timeout_s=6.0, scan_deg=20.0, scan_w=0.3,
                 scan_timeout_s=4.0, scan_xy_tol_m=0.03):
        self.stable_s = float(stable_s)
        self.xy_tol_m = float(xy_tol_m)
        self.yaw_tol_rad = math.radians(float(yaw_tol_deg))
        self.settle_timeout_s = float(settle_timeout_s)
        self.scan_angle_rad = math.radians(float(scan_deg))
        self.scan_w = float(scan_w)
        self.scan_timeout_s = float(scan_timeout_s)
        self.scan_xy_tol_m = float(scan_xy_tol_m)
        if not (0.05 <= self.stable_s <= 10 and
                0 < self.xy_tol_m <= 0.1 and
                0 < self.yaw_tol_rad <= 0.35 and
                self.settle_timeout_s > self.stable_s and
                0 < self.scan_angle_rad <= math.radians(45) and
                0 < self.scan_w <= 0.5 and
                self.scan_timeout_s >= self.scan_angle_rad / self.scan_w and
                0 < self.scan_xy_tol_m <= 0.1):
            raise ValueError("Unsafe/invalid Navigation Recovery V3.3 config")
        self.reset()

    @classmethod
    def from_env(cls):
        return cls(
            stable_s=_float_env('VLN_NAV33_STABLE_S', 0.4, .05, 10),
            xy_tol_m=_float_env('VLN_NAV33_XY_TOL_M', .01, .001, .1),
            yaw_tol_deg=_float_env('VLN_NAV33_YAW_TOL_DEG', 2.0, .1, 15),
            settle_timeout_s=_float_env('VLN_NAV33_SETTLE_TIMEOUT_S', 6, .1, 30),
            scan_deg=_float_env('VLN_NAV33_SCAN_DEG', 20, 1, 45),
            scan_w=_float_env('VLN_NAV33_SCAN_W', .3, .01, .5),
            scan_timeout_s=_float_env('VLN_NAV33_SCAN_TIMEOUT_S', 4, .5, 15),
            scan_xy_tol_m=_float_env('VLN_NAV33_SCAN_XY_TOL_M', .03, .005, .1),
        )

    @property
    def active(self):
        return self.phase != "idle"

    def reset(self):
        self.phase = "idle"
        self.attempt = 0
        self.scan_required = False
        self.phase_wall_start = None
        self.anchor_sim = None
        self.anchor_pose = None
        self.scan_start_pose = None
        self.scan_sign = 1.0

    def _set_phase(self, phase, pose, sim_s, wall_s):
        self.phase = phase
        self.phase_wall_start = wall_s
        self.anchor_sim = sim_s
        self.anchor_pose = _xyz(pose)

    def arm(self, attempt, pose, sim_s, wall_s=None, *, scan=False):
        if self.active:
            raise RuntimeError("recovery already active")
        if wall_s is None:
            wall_s = time.monotonic()
        self.attempt = int(attempt)
        self.scan_required = bool(scan)
        self.scan_sign = 1.0 if (self.attempt % 2 == 0) else -1.0
        self._set_phase("settle", pose, sim_s, wall_s)

    def _stable(self, pose, sim_s):
        x, y, yaw = _xyz(pose)
        ax, ay, ayaw = self.anchor_pose
        dxy = math.hypot(x-ax, y-ay)
        dtheta = abs(_yaw_delta(yaw, ayaw))
        if dxy > self.xy_tol_m or dtheta > self.yaw_tol_rad:
            self.anchor_pose = (x, y, yaw)
            self.anchor_sim = sim_s
            return False
        return sim_s - self.anchor_sim >= self.stable_s

    def advance(self, pose, sim_s, wall_s=None):
        if wall_s is None:
            wall_s = time.monotonic()
        if self.phase == "idle":
            return Step()
        if self.phase == "await":
            return Step()
        if not math.isfinite(sim_s) or not all(math.isfinite(v) for v in _xyz(pose)):
            self.phase = "failed"
            return Step(failure="nav33_invalid_pose")
        if self.phase == "failed":
            return Step(failure="nav33_failed")
        if self.phase in ("settle", "settle_after_scan"):
            if wall_s - self.phase_wall_start > self.settle_timeout_s:
                self.phase = "failed"
                return Step(failure="nav33_settle_timeout")
            if not self._stable(pose, sim_s):
                return Step()
            if self.phase == "settle" and self.scan_required:
                self._set_phase("scan", pose, sim_s, wall_s)
                self.scan_start_pose = _xyz(pose)
                return Step(command=(0.0, self.scan_sign*self.scan_w),
                            events=("nav33_settle_confirmed", "nav33_scan_start"))
            self._set_phase("await", pose, sim_s, wall_s)
            return Step(events=("nav33_settle_confirmed",), start_vlm=True)
        if self.phase == "scan":
            x, y, yaw = _xyz(pose)
            sx, sy, syaw = self.scan_start_pose
            if math.hypot(x-sx, y-sy) > self.scan_xy_tol_m:
                self.phase = "failed"
                return Step(failure="nav33_scan_drift")
            if wall_s - self.phase_wall_start > self.scan_timeout_s:
                self.phase = "failed"
                return Step(failure="nav33_scan_timeout")
            turned = self.scan_sign*_yaw_delta(yaw, syaw)
            if turned >= self.scan_angle_rad:
                self._set_phase("settle_after_scan", pose, sim_s, wall_s)
                return Step(events=("nav33_scan_complete",))
            if turned < -math.radians(5):
                self.phase = "failed"
                return Step(failure="nav33_scan_wrong_direction")
            return Step(command=(0.0, self.scan_sign*self.scan_w))
        raise RuntimeError("Unknown nav33 phase")

    def accept_vlm(self):
        if self.phase != "await":
            raise RuntimeError("VLN result during non-await phase")
        self.reset()
