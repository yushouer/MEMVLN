"""Bounded VLN model-stop verification / passive re-observation.

This module uses the fixed experimental goal approach point ONLY to classify
model_stop and decide whether to request a fresh VLM observation. It does not
feed oracle XY coordinates into the model or planner.

No collision guarantee is made here: independent clearance evaluation is required.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class StopDecision:
    action: str  # retry | finish
    status: str
    distance_m: float
    attempt: int


class GoalStopGate:
    def __init__(self, goal_xy, tolerance_m=0.35, max_retries=2):
        self.goal_xy = tuple(float(v) for v in goal_xy)
        self.tolerance_m = float(tolerance_m)
        self.max_retries = int(max_retries)
        if (len(self.goal_xy) != 2
                or not all(math.isfinite(v) for v in self.goal_xy)
                or not math.isfinite(self.tolerance_m)
                or self.tolerance_m <= 0
                or self.max_retries < 0):
            raise ValueError("Invalid goal-stop verification settings")
        self.attempts = 0

    def reset(self) -> None:
        self.attempts = 0

    def on_model_stop(self, pose: Mapping[str, float]) -> StopDecision:
        try:
            x, y = float(pose["x"]), float(pose["y"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid robot pose for goal verification") from exc
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("Nonfinite robot pose for goal verification")
        dist = math.hypot(x - self.goal_xy[0], y - self.goal_xy[1])
        if dist <= self.tolerance_m:
            return StopDecision("finish", "goal_reached_candidate", dist, self.attempts)
        if self.attempts < self.max_retries:
            self.attempts += 1
            return StopDecision("retry", "premature_stop_retry", dist, self.attempts)
        return StopDecision("finish", "premature_stop_exhausted", dist, self.attempts)


def make_goal_stop_gate() -> GoalStopGate | None:
    mode = os.environ.get("VLN_STOP_RECOVERY", "off").strip().lower()
    if mode in {"", "off"}:
        return None
    if mode != "reobserve":
        raise ValueError("VLN_STOP_RECOVERY must be 'off' or 'reobserve'")
    default_file = Path(__file__).resolve().parents[1] / "experiments/goals/ashcan_a.json"
    path = Path(os.environ.get("VLN_GOAL_CONFIG", str(default_file)))
    config = json.loads(path.read_text(encoding="utf-8"))
    return GoalStopGate(
        goal_xy=config["approach_xy"],
        tolerance_m=config.get("goal_tolerance_m", 0.35),
        max_retries=int(os.environ.get("VLN_MAX_STOP_RETRIES", "2")),
    )
