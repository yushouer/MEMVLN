"""Conservative non-oracle VLN path-direction monitor.

Checks short-horizon direction of a *safe A* waypoint path* in the world frame.
Does not know the target location. This is a fail-stop guard, not a planner:
when a heading reversal is suspicious, HOLD the robot and ask for another
observation; persistent rejection must terminate the run via caller watchdog.

Initial-heading guard is episode-specific and can reject legitimate U-turns.
Use 'observe' first, then 'hold' for controlled scene experiments.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Mapping, Sequence


@dataclass(frozen=True)
class PathDecision:
    accept: bool
    reason: str
    heading_deg: float | None
    initial_change_deg: float | None
    previous_change_deg: float | None
    cross_track_m: float | None


class PathConsistencyGuard:
    def __init__(
        self,
        *,
        mode: str = "observe",
        lookahead_m: float = 0.45,
        max_initial_turn_deg: float = 125.0,
        max_step_turn_deg: float = 110.0,
        max_cross_track_m: float = 0.9,
    ) -> None:
        if mode not in ("observe", "hold"):
            raise ValueError("Path consistency mode must be observe or hold")
        if not (0.05 <= lookahead_m <= 2.0):
            raise ValueError("Invalid lookahead")
        if not (0.0 < max_initial_turn_deg <= 180.0 and
                0.0 < max_step_turn_deg <= 180.0 and
                max_cross_track_m > 0.0):
            raise ValueError("Invalid path consistency thresholds")
        self.mode = mode
        self.lookahead_m = float(lookahead_m)
        self.max_initial_turn_deg = float(max_initial_turn_deg)
        self.max_step_turn_deg = float(max_step_turn_deg)
        self.max_cross_track_m = float(max_cross_track_m)
        self.reset()

    def reset(self) -> None:
        self._first_direction: tuple[float, float] | None = None
        self._last_direction: tuple[float, float] | None = None

    @staticmethod
    def _angle_deg(a, b):
        dot = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1]))
        return math.degrees(math.acos(dot))

    @staticmethod
    def _current_xy(current_pose):
        if isinstance(current_pose, Mapping):
            return (float(current_pose["x"]), float(current_pose["y"]))
        return tuple(map(float, current_pose[:2]))

    def assess(
        self,
        safe_waypoints: Sequence[Sequence[float]],
        capture_pose: Sequence[float],
        current_pose,
        *,
        commit: bool = True,
    ) -> PathDecision:
        try:
            x, y, yaw = map(float, capture_pose)
            cx, cy = self._current_xy(current_pose)
            pts = [tuple(map(float, p)) for p in safe_waypoints]
            if (not pts or len(capture_pose) != 3 or
                    not all(len(p) == 3 for p in pts) or
                    not all(math.isfinite(v) for v in
                            (x, y, yaw, cx, cy, *(k for p in pts for k in p)))):
                raise ValueError("bad path or pose")
        except (TypeError, KeyError, ValueError, IndexError) as exc:
            return PathDecision(False, "invalid_waypoints", None, None, None, None)

        c, s = math.cos(yaw), math.sin(yaw)
        world = [(x, y)] + [
            (x + c * p[0] - s * p[1], y + s * p[0] + c * p[1])
            for p in pts
        ]
        # Find closest projection of the real robot onto the proposed polyline.
        # This is essential because capture_pose can be 0.4-0.8s old.
        cum = [0.0]
        for a, b in zip(world[:-1], world[1:]):
            cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        nearest = None
        for i, (a, b) in enumerate(zip(world[:-1], world[1:])):
            dx, dy = b[0] - a[0], b[1] - a[1]
            denom = dx * dx + dy * dy
            if denom < 1e-12:
                continue
            t = max(0.0, min(1.0, ((cx-a[0])*dx + (cy-a[1])*dy) / denom))
            proj = (a[0] + t*dx, a[1] + t*dy)
            dist = math.hypot(cx-proj[0], cy-proj[1])
            # Prefer later progress when projections are tied.
            if nearest is None or dist < nearest[0] - 1e-9 or (
                abs(dist - nearest[0]) < 1e-9 and i > nearest[1]
            ):
                nearest = (dist, i, cum[i] + t*(cum[i+1]-cum[i]), proj)
        if nearest is None:
            return PathDecision(False, "zero_length_path", None, None, None, None)
        dist, _, arc_s, projected = nearest
        if dist > self.max_cross_track_m:
            return PathDecision(
                self.mode != "hold", "path_too_far_from_robot", None, None, None, dist
            )
        # Work with the forward arc of the path, not vector to the endpoint.
        target_s = min(cum[-1], arc_s + self.lookahead_m)
        if target_s - arc_s < 0.12:
            return PathDecision(True, "short_remaining_path", None, None, None, dist)
        ahead = world[-1]
        for i in range(len(world)-1):
            if target_s <= cum[i+1] + 1e-9:
                seg = cum[i+1] - cum[i]
                t = 0.0 if seg < 1e-12 else (target_s - cum[i])/seg
                a, b = world[i], world[i+1]
                ahead = (a[0] + t*(b[0]-a[0]), a[1] + t*(b[1]-a[1]))
                break
        dx, dy = ahead[0] - projected[0], ahead[1] - projected[1]
        norm = math.hypot(dx, dy)
        if norm < 0.05:
            return PathDecision(True, "degenerate_lookahead", None, None, None, dist)
        direction = (dx/norm, dy/norm)
        angle = math.degrees(math.atan2(direction[1], direction[0]))
        initial_change = (self._angle_deg(self._first_direction, direction)
                          if self._first_direction is not None else 0.0)
        previous_change = (self._angle_deg(self._last_direction, direction)
                           if self._last_direction is not None else 0.0)
        if initial_change > self.max_initial_turn_deg:
            reason = "initial_direction_reversal"
        elif previous_change > self.max_step_turn_deg:
            reason = "abrupt_direction_reversal"
        else:
            reason = "consistent"
        suspicious = reason != "consistent"
        accept = not (self.mode == "hold" and suspicious)
        if accept and commit:
            if self._first_direction is None:
                self._first_direction = direction
            self._last_direction = direction
        return PathDecision(accept, reason, angle, initial_change, previous_change, dist)

    # BEGIN PATH GUARD V3.4: commit accepted candidate only after all checks.
    def commit_decision(self, decision: PathDecision) -> None:
        if not decision.accept:
            raise ValueError("Cannot commit a rejected direction")
        if decision.heading_deg is None:
            return  # Original assess() also leaves history unchanged.
        if not math.isfinite(decision.heading_deg):
            raise ValueError("Nonfinite direction")
        theta = math.radians(decision.heading_deg)
        direction = (math.cos(theta), math.sin(theta))
        if self._first_direction is None:
            self._first_direction = direction
        self._last_direction = direction
    # END PATH GUARD V3.4


def make_path_guard() -> PathConsistencyGuard | None:
    mode = os.environ.get("VLN_PATH_CONSISTENCY", "off").strip().lower()
    if mode in ("", "off"):
        return None
    if mode not in ("observe", "hold"):
        raise ValueError("VLN_PATH_CONSISTENCY must be off, observe, or hold")
    return PathConsistencyGuard(
        mode=mode,
        lookahead_m=float(os.environ.get("VLN_PATH_LOOKAHEAD_M", "0.45")),
        max_initial_turn_deg=float(os.environ.get("VLN_MAX_INITIAL_TURN_DEG", "125")),
        max_step_turn_deg=float(os.environ.get("VLN_MAX_PATH_JUMP_DEG", "110")),
        max_cross_track_m=float(os.environ.get("VLN_MAX_PATH_CROSSTRACK_M", "0.9")),
    )
