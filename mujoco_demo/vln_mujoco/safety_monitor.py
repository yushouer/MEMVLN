"""V1: online safety monitor for the controlled cylinder obstacle."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class SafetyCheck:
    blocked: bool
    min_clearance_m: float
    reason: str


class CylinderSafetyMonitor:
    def __init__(
        self,
        x: float,
        y: float,
        radius: float,
        robot_radius: float = 0.092,
        margin: float = 0.15,
        lookahead_s: float = 0.60,
        dt: float = 0.025,
    ):
        self.ox = float(x)
        self.oy = float(y)
        self.radius = float(radius)
        self.robot_radius = float(robot_radius)
        self.margin = float(margin)
        self.lookahead_s = float(lookahead_s)
        self.dt = float(dt)

        values = (
            self.ox, self.oy, self.radius,
            self.robot_radius, self.margin,
            self.lookahead_s, self.dt,
        )
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Safety parameters must be finite")
        if min(self.radius, self.robot_radius,
               self.lookahead_s, self.dt) <= 0:
            raise ValueError("Invalid safety configuration")
        if self.margin < 0:
            raise ValueError("Safety margin must be nonnegative")

    def check(self, pose, command) -> SafetyCheck:
        """Roll out command hold followed by controlled braking."""
        try:
            x, y, yaw = map(float, pose)
            v, w = map(float, command)
        except (TypeError, ValueError):
            return SafetyCheck(True, float("-inf"), "invalid_input")

        if not all(math.isfinite(a) for a in (x, y, yaw, v, w)):
            return SafetyCheck(True, float("-inf"), "invalid_input")
        if v < 0:
            return SafetyCheck(True, float("-inf"), "reverse_unsupported")

        # V2 parameters for the current 10 Hz simulation controller.
        reaction_s = 0.15
        braking_a = 2.0
        dt = 0.02

        min_clearance = float("inf")

        def measure():
            nonlocal min_clearance
            d = (
                math.hypot(x - self.ox, y - self.oy)
                - self.robot_radius
                - self.radius
            )
            min_clearance = min(min_clearance, d)

        def advance(speed, angular, h):
            nonlocal x, y, yaw
            heading_mid = yaw + 0.5 * angular * h
            x += speed * math.cos(heading_mid) * h
            y += speed * math.sin(heading_mid) * h
            yaw += angular * h

        # Phase 1: hold the proposed velocity command.
        hold_steps = math.ceil(reaction_s / dt)
        hold_dt = reaction_s / hold_steps

        for _ in range(hold_steps):
            measure()
            advance(v, w, hold_dt)

        # Phase 2: decelerate until the robot stops.
        speed = v
        while speed > 1e-9:
            measure()
            next_speed = max(0.0, speed - braking_a * dt)
            average_speed = 0.5 * (speed + next_speed)
            advance(average_speed, w, dt)
            speed = next_speed

        measure()

        blocked = min_clearance < self.margin

        return SafetyCheck(
            blocked=blocked,
            min_clearance_m=min_clearance,
            reason="predicted_obstacle_risk" if blocked else "safe",
        )


def make_safety_monitor():
    mode = os.environ.get("VLN_SAFETY_MODE", "off").strip().lower()

    if mode in {"", "off"}:
        return None

    if mode == "grid_stop":
        from pathlib import Path
        from .grid_safety_monitor import (
            GridAndCylinderSafetyMonitor,
            GridSafetyMonitor,
        )

        default_map = (
            Path(__file__).resolve().parents[1]
            / "experiments/maps/scene_grid_full.npz"
        )
        map_path = os.environ.get(
            "VLN_GRID_MAP", str(default_map)
        )
        spec = os.environ.get("VLN_TEST_OBSTACLE", "").strip()
        if not spec:
            return GridSafetyMonitor(map_path)

        try:
            values = tuple(map(float, spec.split(",")))
        except ValueError as exc:
            raise ValueError("Expected x,y,radius") from exc

        if len(values) != 3:
            raise ValueError("Expected x,y,radius")

        return GridAndCylinderSafetyMonitor(
            map_path,
            CylinderSafetyMonitor(*values),
        )

    if mode != "stop":
        raise ValueError(f"Unsupported VLN_SAFETY_MODE: {mode}")

    spec = os.environ.get("VLN_TEST_OBSTACLE", "").strip()
    if not spec:
        raise ValueError(
            "Safety V1 requires VLN_TEST_OBSTACLE=x,y,radius"
        )

    try:
        x, y, radius = map(float, spec.split(","))
    except ValueError as exc:
        raise ValueError(
            "VLN_TEST_OBSTACLE must be x,y,radius"
        ) from exc

    return CylinderSafetyMonitor(x, y, radius)
