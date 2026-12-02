"""Optional safety-HOLD stagnation watchdog; never authorizes motion.

The timer is in simulator seconds. A streak is consecutive safety-HOLD
observations, separated by <= max_gap_s, with < max_travel_m accumulated
XY displacement. A streak is reset at navigation/recovery boundaries.
"""

from __future__ import annotations

import math
import os
from typing import Mapping


class SafetyStagnationTracker:
    def __init__(
        self,
        *,
        enabled: bool = False,
        timeout_s: float = 8.0,
        min_holds: int = 5,
        max_travel_m: float = 0.05,
        max_gap_s: float = 2.0,
    ) -> None:
        if not (math.isfinite(timeout_s) and 1 <= timeout_s <= 300):
            raise ValueError("Invalid safety stall timeout")
        if not (isinstance(min_holds, int) and 2 <= min_holds <= 1000):
            raise ValueError("Invalid safety stall minimum HOLD count")
        if not (math.isfinite(max_travel_m) and 0 < max_travel_m <= 1.0):
            raise ValueError("Invalid safety stall travel limit")
        if not (math.isfinite(max_gap_s) and 0 < max_gap_s <= 30):
            raise ValueError("Invalid safety stall HOLD gap")
        self.enabled = bool(enabled)
        self.timeout_s = float(timeout_s)
        self.min_holds = min_holds
        self.max_travel_m = float(max_travel_m)
        self.max_gap_s = float(max_gap_s)
        self.reset()

    @classmethod
    def from_env(cls) -> "SafetyStagnationTracker":
        enabled = os.getenv("VLN_SAFETY_STALL_WATCHDOG", "off").strip().lower() in (
            "on", "1", "yes", "true"
        )
        if not enabled:
            return cls(enabled=False)
        return cls(
            enabled=True,
            timeout_s=float(os.getenv("VLN_SAFETY_STALL_TIMEOUT_S", "8")),
            min_holds=int(os.getenv("VLN_SAFETY_STALL_MIN_HOLDS", "5")),
            max_travel_m=float(os.getenv("VLN_SAFETY_STALL_MAX_TRAVEL_M", "0.05")),
            max_gap_s=float(os.getenv("VLN_SAFETY_STALL_MAX_GAP_S", "2")),
        )

    def reset(self) -> None:
        self._first_time: float | None = None
        self._last_time: float | None = None
        self._last_xy: tuple[float, float] | None = None
        self.hold_count = 0
        self.travel_m = 0.0
        self.duration_s = 0.0

    def _new_streak(self, t: float, xy: tuple[float, float]) -> None:
        self._first_time = t
        self._last_time = t
        self._last_xy = xy
        self.hold_count = 0
        self.travel_m = 0.0
        self.duration_s = 0.0

    def on_hold(self, sim_time: float, pose: Mapping[str, float]) -> bool:
        """Return True only when a continuous low-progress HOLD streak timed out."""
        if not self.enabled:
            return False
        try:
            t = float(sim_time)
            xy = (float(pose["x"]), float(pose["y"]))
        except (TypeError, ValueError, KeyError):
            self.reset()
            return False
        if not all(math.isfinite(v) for v in (t, *xy)):
            self.reset()
            return False

        if (self._last_time is None or t < self._last_time
                or t - self._last_time > self.max_gap_s):
            self._new_streak(t, xy)
        else:
            assert self._last_xy is not None
            self.travel_m += math.hypot(xy[0] - self._last_xy[0],
                                        xy[1] - self._last_xy[1])
            if self.travel_m >= self.max_travel_m:
                self._new_streak(t, xy)

        self._last_time = t
        self._last_xy = xy
        self.hold_count += 1
        assert self._first_time is not None
        self.duration_s = max(0.0, t - self._first_time)
        return (self.duration_s >= self.timeout_s
                and self.hold_count >= self.min_holds
                and self.travel_m < self.max_travel_m)
