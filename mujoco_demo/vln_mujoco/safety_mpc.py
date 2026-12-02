"""Safety-constrained MPC for a static circular obstacle."""

import math
import os
import time

import numpy as np

from .mpc import (
    MPCController,
    MpcTracker,
    MpcSolveResult,
    HORIZON,
    MPC_DT_S,
    W_MAX,
    A_MAX_V,
    A_MAX_W,
    Q_WEIGHTS,
    R_WEIGHTS,
    OBJNAV_V_MAX,
    project_world_to_local,
    project_local_to_world,
)


class SafeMPCController(MPCController):
    """Original MPC plus circular obstacle constraints."""

    def __init__(self):
        super().__init__(
            horizon=HORIZON,
            dt_s=MPC_DT_S,
            w_max=W_MAX,
            a_max_v=A_MAX_V,
            a_max_w=A_MAX_W,
            q_weights=Q_WEIGHTS,
            r_weights=R_WEIGHTS,
        )

        # Local obstacle: x, y, inflated radius
        self.obstacle = self.opti.parameter(3)

        for k in range(1, self.horizon + 1):
            dx = self.states[k, 0] - self.obstacle[0]
            dy = self.states[k, 1] - self.obstacle[1]

            self.opti.subject_to(
                dx * dx + dy * dy >= self.obstacle[2] ** 2
            )

    def solve(self, pose, reference, previous, v_max, obstacle):
        self.opti.set_value(
            self.obstacle,
            np.asarray(obstacle, dtype=np.float64)
        )
        return super().solve(pose, reference, previous, v_max)


class SafeMpcTracker(MpcTracker):
    def __init__(self, obstacle_world, margin=0.15):
        super().__init__()
        self.controller = SafeMPCController()

        self.obstacle_world = tuple(map(float, obstacle_world))
        self.margin = float(margin)
        self.robot_radius = 0.092

    def _solve(self, generation, pose, reference, previous):
        started = time.perf_counter()

        local_reference = project_world_to_local(reference, pose)

        ox, oy, radius = self.obstacle_world

        # World obstacle -> robot-local frame
        dx = ox - pose[0]
        dy = oy - pose[1]

        c = math.cos(pose[2])
        s = math.sin(pose[2])

        local_ox = c * dx + s * dy
        local_oy = -s * dx + c * dy

        inflated_radius = radius + self.robot_radius + self.margin

        command, local_prediction = self.controller.solve(
            np.zeros(3),
            local_reference,
            previous,
            OBJNAV_V_MAX,
            (local_ox, local_oy, inflated_radius),
        )

        prediction = project_local_to_world(local_prediction, pose)

        return MpcSolveResult(
            generation=generation,
            command=command,
            reference=reference,
            prediction=prediction,
            solve_ms=(time.perf_counter() - started) * 1000.0,
        )


def make_mpc_tracker():
    mode = os.environ.get("VLN_MPC_MODE", "original").lower()

    if mode == "original":
        return MpcTracker()

    if mode != "cylinder":
        raise ValueError(f"Unsupported VLN_MPC_MODE: {mode}")

    spec = os.environ.get("VLN_TEST_OBSTACLE", "")
    if not spec:
        raise ValueError("VLN_TEST_OBSTACLE is required")

    values = tuple(map(float, spec.split(",")))
    if len(values) != 3 or not all(math.isfinite(v) for v in values):
        raise ValueError("Invalid cylinder specification")
    if values[2] <= 0:
        raise ValueError("Obstacle radius must be positive")

    return SafeMpcTracker(values)
