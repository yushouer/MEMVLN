"""V3 prototype: circular-obstacle local waypoint replanning."""

from __future__ import annotations

import heapq
import math
import numpy as np


class CylinderLocalPlanner:
    def __init__(
        self,
        x: float,
        y: float,
        radius: float,
        robot_radius: float = 0.092,
        margin: float = 0.15,
        ring_buffer: float = 0.05,
        samples: int = 64,
        step_m: float = 0.08,
    ):
        self.center = np.array([x, y], dtype=float)
        self.safe_radius = radius + robot_radius + margin
        self.ring_radius = self.safe_radius + ring_buffer
        self.samples = int(samples)
        self.step_m = float(step_m)
        self.last_status = "init"

        if (
            not np.all(np.isfinite(self.center))
            or not math.isfinite(self.safe_radius)
            or not math.isfinite(self.ring_radius)
            or self.safe_radius <= 0
            or self.ring_radius <= self.safe_radius
            or self.samples < 16
            or self.step_m <= 0
        ):
            raise ValueError("Invalid local planner parameters")

    def segment_clear(self, a, b):
        """Check minimum distance from a line segment to the circle."""
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        delta = b - a
        length2 = float(delta @ delta)

        if length2 < 1e-12:
            closest = a
        else:
            t = float(np.clip(
                np.dot(self.center - a, delta) / length2,
                0.0, 1.0
            ))
            closest = a + t * delta

        return (
            np.linalg.norm(closest - self.center)
            >= self.safe_radius + 1e-4
        )

    def _shortest_route(self, start, goal):
        """Search a visibility graph around the inflated circle."""
        angles = np.linspace(
            0.0, 2.0 * math.pi,
            self.samples, endpoint=False
        )

        ring = self.center + self.ring_radius * np.column_stack(
            (np.cos(angles), np.sin(angles))
        )

        nodes = np.vstack((start, goal, ring))
        graph = [[] for _ in range(len(nodes))]

        def add_edge(i, j):
            if self.segment_clear(nodes[i], nodes[j]):
                cost = float(np.linalg.norm(nodes[i] - nodes[j]))
                graph[i].append((j, cost))
                graph[j].append((i, cost))

        # Start and goal are nodes 0 and 1.
        add_edge(0, 1)

        for k in range(self.samples):
            idx = k + 2
            add_edge(0, idx)
            add_edge(1, idx)
            add_edge(idx, 2 + (k + 1) % self.samples)

        # Dijkstra shortest path
        dist = [float("inf")] * len(nodes)
        parent = [-1] * len(nodes)
        dist[0] = 0.0
        queue = [(0.0, 0)]

        while queue:
            cost, u = heapq.heappop(queue)

            if cost > dist[u] + 1e-9:
                continue
            if u == 1:
                break

            for v, weight in graph[u]:
                new_cost = cost + weight
                if new_cost < dist[v] - 1e-9:
                    dist[v] = new_cost
                    parent[v] = u
                    heapq.heappush(queue, (new_cost, v))

        if not math.isfinite(dist[1]):
            return None

        indices = []
        u = 1
        while u >= 0:
            indices.append(u)
            u = parent[u]

        return nodes[indices[::-1]]

    def plan(self, waypoints, capture_pose):
        """Return safe body-frame waypoints, or None on failure."""
        wp = np.asarray(waypoints, dtype=float)
        pose = np.asarray(capture_pose, dtype=float)

        if (
            wp.ndim != 2
            or wp.shape[1] != 3
            or len(wp) == 0
            or pose.shape != (3,)
            or not np.isfinite(wp).all()
            or not np.isfinite(pose).all()
        ):
            self.last_status = "invalid_input"
            return None

        c, s = math.cos(pose[2]), math.sin(pose[2])
        rot = np.array([[c, -s], [s, c]])

        # VLM body-frame positions -> world frame.
        world_xy = wp[:, :2] @ rot.T + pose[:2]
        original_path = np.vstack((pose[:2], world_xy))

        # Keep the original trajectory when it is already safe.
        if all(
            self.segment_clear(a, b)
            for a, b in zip(original_path[:-1], original_path[1:])
        ):
            self.last_status = "original_safe"
            return tuple(map(tuple, wp.tolist()))

        start = original_path[0]
        goal = original_path[-1]

        if (
            np.linalg.norm(start - self.center)
            <= self.safe_radius + 1e-3
        ):
            self.last_status = "start_too_close"
            return None

        if (
            np.linalg.norm(goal - self.center)
            <= self.safe_radius + 1e-3
        ):
            self.last_status = "goal_blocked"
            return None

        route = self._shortest_route(start, goal)

        if route is None or not all(
            self.segment_clear(a, b)
            for a, b in zip(route[:-1], route[1:])
        ):
            self.last_status = "no_safe_route"
            return None

        # Resample the chosen route for the MPC tracker.
        points = [route[0]]
        for a, b in zip(route[:-1], route[1:]):
            length = float(np.linalg.norm(b - a))
            n = max(1, math.ceil(length / self.step_m))

            for j in range(1, n + 1):
                points.append(a + (b - a) * (j / n))

        positions = np.asarray(points)[1:]

        # World positions -> capture-time body coordinates.
        local_xy = (positions - pose[:2]) @ rot

        # Derive heading from the direction of each path segment.
        local_waypoints = []

        for i, (local, world) in enumerate(zip(local_xy, positions)):
            previous = points[i]
            heading = math.atan2(
                world[1] - previous[1],
                world[0] - previous[0],
            )

            local_yaw = math.atan2(
                math.sin(heading - pose[2]),
                math.cos(heading - pose[2]),
            )

            local_waypoints.append(
                (float(local[0]), float(local[1]), local_yaw)
            )

        self.last_status = "detour"
        return tuple(local_waypoints)



def make_local_planner():
    import os
    from pathlib import Path

    mode = os.environ.get(
        "VLN_LOCAL_PLANNER", "off"
    ).strip().lower()

    if mode == "off":
        return None

    if mode == "circle":
        spec = os.environ.get("VLN_TEST_OBSTACLE", "")
        values = tuple(map(float, spec.split(",")))

        if len(values) != 3:
            raise ValueError(
                "VLN_TEST_OBSTACLE must be x,y,radius"
            )

        return CylinderLocalPlanner(*values)

    if mode == "grid_astar":
        from .grid_astar_planner import GridAStarPlanner

        default_map = (
            Path(__file__).resolve().parents[1]
            / "experiments/maps/scene_grid_full.npz"
        )

        map_path = os.environ.get(
            "VLN_GRID_MAP", str(default_map)
        )

        # Explicit geometry/semantic-ablation choice; default remains 0.4 m.
        projection_radius = float(os.environ.get(
            'VLN_GOAL_PROJECTION_MAX_M', '0.4'
        ))
        if not (0 < projection_radius <= 0.8):
            raise ValueError('VLN_GOAL_PROJECTION_MAX_M must be in (0, 0.8]')
        return GridAStarPlanner(
            grid_path=map_path,
            step_m=0.08,
            max_goal_projection_m=projection_radius,
            max_path_length_m=8.0,
        )

    raise ValueError(
        f"Unsupported VLN_LOCAL_PLANNER={mode}"
    )
