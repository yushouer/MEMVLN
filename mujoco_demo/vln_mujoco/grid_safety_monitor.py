"""Conservative clearance-based safety monitor for a fixed MuJoCo scene.

This module uses the *precomputed* `clearance` field saved in the same NPZ
as the inflated A* occupancy grid. The planner retains the occupancy grid;
the monitor uses distance lower bounds to avoid treating inflated grid cells
as physical collisions.

Assumptions: static scene, fixed robot Z, translation-only circular base
footprint (yaw does not change its collision geometry), matched scene/map,
no unmodelled obstacles. This is not a certified hardware safety system.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

from .grid_astar_planner import SceneGrid
from .safety_monitor import SafetyCheck


class GridSafetyMonitor:
    """Check command hold + two braking hypotheses against a distance map."""

    def __init__(
        self,
        map_path,
        *,
        reaction_s=0.15,
        brake_a=2.0,
        dt=0.02,
        safety_margin_m=0.15,
    ):
        self.grid = SceneGrid(map_path)
        with np.load(Path(map_path)) as data:
            if "clearance" not in data:
                raise ValueError(
                    "Grid Monitor V2 requires an NPZ with 'clearance'. "
                    "Regenerate it with build_scene_grid_full.py."
                )
            self.clearance = np.asarray(data["clearance"], dtype=float)

        if (
            self.clearance.shape != self.grid.occupied.shape
            or not np.isfinite(self.clearance).all()
        ):
            raise ValueError("Invalid clearance field in map")

        self.reaction_s = float(reaction_s)
        self.brake_a = float(brake_a)
        self.dt = float(dt)
        self.safety_margin_m = float(safety_margin_m)
        if (
            not all(math.isfinite(v) for v in (
                self.reaction_s, self.brake_a, self.dt,
                self.safety_margin_m,
            ))
            or self.reaction_s < 0
            or self.brake_a <= 0
            or self.dt <= 0
            or self.safety_margin_m < 0
        ):
            raise ValueError("Invalid safety monitor parameters")

    def clearance_lower_bound(self, point) -> float:
        """Lower-bound clearance at an arbitrary XY using nearby samples.

        For a translated rigid circular robot in a static scene, Euclidean
        signed clearance is 1-Lipschitz: d(p) >= d(c) - ||p-c||.
        Taking the maximum over 3x3 cell-center samples tightens the bound.
        Each saved clearance was capped at the query range, conservatively.
        """
        cell = self.grid.world_to_cell(point)
        if cell is None:
            return float("-inf")  # Outside known map: fail closed.

        x, y = map(float, point)
        cy, cx = cell
        best = float("-inf")
        for iy in range(max(0, cy - 1), min(self.grid.height, cy + 2)):
            dy = y - float(self.grid.ys[iy])
            for ix in range(max(0, cx - 1), min(self.grid.width, cx + 2)):
                dx = x - float(self.grid.xs[ix])
                lower = float(self.clearance[iy, ix]) - math.hypot(dx, dy)
                best = max(best, lower)
        return best

    def _rollout(self, pose, v, w, *, steer_during_brake):
        x, y, yaw = pose
        min_lb = self.clearance_lower_bound((x, y))
        if min_lb < self.safety_margin_m:
            return False, min_lb, "initial_clearance"

        def step(speed, angular, h):
            nonlocal x, y, yaw, min_lb
            mid_yaw = yaw + 0.5 * angular * h
            nx = x + speed * math.cos(mid_yaw) * h
            ny = y + speed * math.sin(mid_yaw) * h
            distance = math.hypot(nx - x, ny - y)
            n = max(1, math.ceil(distance / min(self.grid.resolution / 6, 0.02)))
            # Nearest sampled point on each straight approximation is <=
            # distance/(2*n) away; include this in the safety margin.
            between_sample_m = distance / (2 * n)
            for j in range(n + 1):
                t = j / n
                px = x + (nx - x) * t
                py = y + (ny - y) * t
                lb = self.clearance_lower_bound((px, py))
                min_lb = min(min_lb, lb)
                if lb < self.safety_margin_m + between_sample_m:
                    # BEGIN UACC V1
                    enabled = os.getenv(
                        "VLN_SAFETY_ADAPTIVE_CERT", "off"
                    ).strip().lower() in ("on", "1", "true", "yes")

                    if not enabled:
                        return False

                    # Require the shared ACSR implementation.
                    acsr_enabled = os.getenv(
                        "VLN_ADAPTIVE_CLEARANCE_CERT", "off"
                    ).strip().lower() in ("on", "1", "true", "yes")

                    if not acsr_enabled:
                        return False

                    # Do not accept insufficient sampled clearance.
                    if not math.isfinite(lb) or lb < self.safety_margin_m:
                        return False

                    # Certify the complete prediction segment.
                    if not self.grid.segment_clearance_safe(
                        (x, y), (nx, ny), self.safety_margin_m
                    ):
                        return False

                    # Preserve sampled-clearance diagnostics.
                    for k in range(n + 1):
                        ratio = k / n
                        sample_lb = self.clearance_lower_bound((
                            x + (nx - x) * ratio,
                            y + (ny - y) * ratio,
                        ))

                        if (not math.isfinite(sample_lb)
                                or sample_lb < self.safety_margin_m):
                            return False

                        min_lb = min(min_lb, sample_lb)

                    break
                    # END UACC V1
            x, y, yaw = nx, ny, yaw + angular * h
            return True

        hold_steps = math.ceil(self.reaction_s / self.dt)
        if hold_steps:
            h = self.reaction_s / hold_steps
            for _ in range(hold_steps):
                if not step(v, w, h):
                    return False, min_lb, "command_hold"

        speed = v
        while speed > 1e-9:
            h = min(self.dt, speed / self.brake_a)
            next_speed = max(0.0, speed - self.brake_a * h)
            mid_speed = (speed + next_speed) / 2
            angular = w if steer_during_brake else 0.0
            if not step(mid_speed, angular, h):
                return False, min_lb, "braking"
            speed = next_speed
        return True, min_lb, "clear"

    def check(self, pose, command) -> SafetyCheck:
        try:
            x, y, yaw = map(float, pose)
            v, w = map(float, command)
        except (TypeError, ValueError):
            return SafetyCheck(True, float("-inf"), "invalid_input")
        if (
            not all(math.isfinite(a) for a in (x, y, yaw, v, w))
            or not (0 <= v <= 1.5)
            or abs(w) > 4.0
        ):
            return SafetyCheck(True, float("-inf"), "invalid_or_unsupported_command")

        lowest = float("inf")
        for steer in (False, True):
            safe, lower_bound, phase = self._rollout(
                (x, y, yaw), v, w, steer_during_brake=steer
            )
            lowest = min(lowest, lower_bound)
            if not safe:
                return SafetyCheck(
                    True, lowest, f"predicted_clearance_risk_{phase}"
                )
        return SafetyCheck(False, lowest, "grid_clear")


class GridAndCylinderSafetyMonitor:
    """Combine distance-field screening with the original cylinder guard."""

    def __init__(self, map_path, cylinder_monitor):
        self.grid_monitor = GridSafetyMonitor(map_path)
        self.cylinder_monitor = cylinder_monitor

    def check(self, pose, command) -> SafetyCheck:
        grid_result = self.grid_monitor.check(pose, command)
        if grid_result.blocked:
            return grid_result
        cylinder_result = self.cylinder_monitor.check(pose, command)
        if cylinder_result.blocked:
            return cylinder_result
        return SafetyCheck(
            False,
            min(grid_result.min_clearance_m, cylinder_result.min_clearance_m),
            "safe",
        )
