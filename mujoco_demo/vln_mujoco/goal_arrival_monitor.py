"""Optional fixed-goal observation/termination for controlled MuJoCo experiments.

This is an ORACLE-ASSISTED geometric monitor: goal coordinates originate in
experiment config, not in vision or the VLM. Never label it as a VLM-only win.
It does not certify collision safety; use the independent clearance evaluator.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class ArrivalEvent:
    kind: str  # entered | confirmed | exited
    sim_time: float
    distance_m: float
    dwell_s: float
    samples: int

    def payload(self) -> dict:
        return asdict(self)


class GoalArrivalMonitor:
    def __init__(self, goal_xy, tolerance_m=0.35, mode="observe", *,
                 min_dwell_s=0.25, min_samples=3, min_sample_dt_s=0.05):
        self.goal_xy = tuple(float(v) for v in goal_xy)
        self.tolerance_m = float(tolerance_m)
        self.mode = str(mode).lower().strip()
        self.min_dwell_s = float(min_dwell_s)
        self.min_samples = int(min_samples)
        self.min_sample_dt_s = float(min_sample_dt_s)
        if (len(self.goal_xy) != 2 or not all(map(math.isfinite, self.goal_xy))
            or not math.isfinite(self.tolerance_m) or self.tolerance_m <= 0
            or self.mode not in {"observe", "stop"}
            or not math.isfinite(self.min_dwell_s) or self.min_dwell_s < 0
            or self.min_samples < 2
            or not math.isfinite(self.min_sample_dt_s) or self.min_sample_dt_s <= 0):
            raise ValueError("Invalid fixed-goal arrival monitor configuration")
        self.reset()

    def reset(self):
        self.entry_sim_time: float | None = None
        self.samples_inside = 0
        self.last_sample_time: float | None = None
        self.last_inside_time: float | None = None
        self.confirmed = False

    def update(self, pose: Mapping[str, float], sim_time: float) -> list[ArrivalEvent]:
        try:
            x, y = float(pose["x"]), float(pose["y"])
            stamp = float(sim_time)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Missing/invalid pose or sim_time") from exc
        if not all(map(math.isfinite, (x, y, stamp))):
            raise ValueError("Nonfinite pose or sim_time")
        if self.last_sample_time is not None:
            if stamp < self.last_sample_time - 1e-8:
                # Sim time may rewind on reset; do not combine separate episodes.
                self.reset()
            elif stamp - self.last_sample_time < self.min_sample_dt_s - 1e-8:
                return []
        self.last_sample_time = stamp
        distance = math.hypot(x - self.goal_xy[0], y - self.goal_xy[1])
        inside = distance <= self.tolerance_m
        events: list[ArrivalEvent] = []
        if not inside:
            if self.entry_sim_time is not None:
                dwell = max(0.0, (self.last_inside_time or self.entry_sim_time)
                            - self.entry_sim_time)
                events.append(ArrivalEvent("exited", stamp, distance, dwell,
                                           self.samples_inside))
            self.entry_sim_time = None
            self.last_inside_time = None
            self.samples_inside = 0
            self.confirmed = False
            return events
        if self.entry_sim_time is None:
            self.entry_sim_time = stamp
            self.samples_inside = 0
            self.confirmed = False
            events.append(ArrivalEvent("entered", stamp, distance, 0.0, 1))
        self.samples_inside += 1
        self.last_inside_time = stamp
        dwell = max(0.0, stamp - self.entry_sim_time)
        if (not self.confirmed and self.samples_inside >= self.min_samples
                and dwell >= self.min_dwell_s):
            self.confirmed = True
            events.append(ArrivalEvent("confirmed", stamp, distance, dwell,
                                       self.samples_inside))
        return events


def make_goal_arrival_monitor() -> GoalArrivalMonitor | None:
    mode = os.environ.get("VLN_GOAL_ARRIVAL_MODE", "off").strip().lower()
    if mode in ("", "off"):
        return None
    if mode not in ("observe", "stop"):
        raise ValueError("VLN_GOAL_ARRIVAL_MODE must be off, observe, or stop")
    default = (Path(__file__).resolve().parents[1]
               / "experiments/goals/ashcan_a.json")
    path = Path(os.environ.get("VLN_GOAL_CONFIG", str(default)))
    data = json.loads(path.read_text(encoding="utf-8"))
    return GoalArrivalMonitor(
        goal_xy=data["approach_xy"],
        tolerance_m=data.get("goal_tolerance_m", 0.35),
        mode=mode,
        min_dwell_s=float(os.environ.get("VLN_GOAL_ARRIVAL_DWELL_S", "0.25")),
        min_samples=int(os.environ.get("VLN_GOAL_ARRIVAL_MIN_SAMPLES", "3")),
    )
