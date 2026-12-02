"""Fixed-map grid A* local replanning for LightNav-0's body-frame waypoints.

Safety scope: geometric grid screening only. Not a certified collision-avoidance system.
"""
from __future__ import annotations

import heapq
import math
import os
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from .grid_reachability import GridReachability


class SceneGrid:
    def __init__(self, npz_path: str | Path):
        with np.load(npz_path) as data:
            self.xs = np.asarray(data["xs"], dtype=float)
            self.ys = np.asarray(data["ys"], dtype=float)
            self.occupied = np.asarray(data["occupied"], dtype=bool)
            self.resolution = float(data["resolution"])
            self.clearance = (np.asarray(data["clearance"], dtype=float)
                              if "clearance" in data else None)
        if (
            self.xs.ndim != 1 or self.ys.ndim != 1
            or self.occupied.shape != (len(self.ys), len(self.xs))
            or min(len(self.xs), len(self.ys)) < 2
            or not math.isfinite(self.resolution)
            or self.resolution <= 0
            or not np.allclose(np.diff(self.xs), self.resolution, atol=1e-6)
            or not np.allclose(np.diff(self.ys), self.resolution, atol=1e-6)
        ):
            raise ValueError("Invalid occupancy grid")
        if self.clearance is not None and (
            self.clearance.shape != self.occupied.shape
            or not np.isfinite(self.clearance).all()
        ):
            raise ValueError("Invalid clearance field")
        self.height, self.width = self.occupied.shape

    def world_to_cell(self, point: Sequence[float]):
        x, y = map(float, point)
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        fx = (x - self.xs[0]) / self.resolution
        fy = (y - self.ys[0]) / self.resolution
        # xs/ys represent cell centers. Half-cell outside is the map boundary.
        if not (-0.5 <= fx < self.width - 0.5 and
                -0.5 <= fy < self.height - 0.5):
            return None
        ix = min(self.width - 1, max(0, math.floor(fx + 0.5)))
        iy = min(self.height - 1, max(0, math.floor(fy + 0.5)))
        return (iy, ix)

    def cell_to_world(self, cell):
        iy, ix = cell
        return np.array([self.xs[ix], self.ys[iy]], dtype=float)

    def is_free(self, cell):
        return (cell is not None and
                0 <= cell[0] < self.height and
                0 <= cell[1] < self.width and
                not self.occupied[cell])

    def point_free(self, point):
        return self.is_free(self.world_to_cell(point))

    def segment_free(self, a, b):
        """Conservative sampled grid line check; not continuous geometry proof."""
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        steps = max(1, math.ceil(float(np.linalg.norm(b - a)) /
                                 (self.resolution / 4)))
        return all(self.point_free(a + (b - a) * (i / steps))
                   for i in range(steps + 1))

    def path_free(self, path):
        path = np.asarray(path, dtype=float)
        return len(path) > 0 and all(
            self.segment_free(a, b)
            for a, b in zip(path[:-1], path[1:])
        ) and self.point_free(path[0])

    def clearance_lower_bound(self, point) -> float:
        """Conservative fixed-yaw circular-footprint clearance lower bound.

        Uses the precomputed collision-geometry clearance at nearby cell centers.
        Under a fixed-height rigid translated circular robot in a static scene,
        signed clearance is 1-Lipschitz in XY translation.
        """
        cell = self.world_to_cell(point)
        if cell is None or self.clearance is None:
            return -math.inf
        x, y = map(float, point)
        cy, cx = cell
        return max(
            float(self.clearance[iy, ix]) - math.hypot(
                x - float(self.xs[ix]), y - float(self.ys[iy]))
            for iy in range(max(0, cy - 1), min(self.height, cy + 2))
            for ix in range(max(0, cx - 1), min(self.width, cx + 2))
        )

    def _segment_clearance_safe_fixed(self, a, b, margin=0.15):
        """Conservative check for a short start-to-free-cell bridge.

        We deliberately do NOT relax the A* occupancy map. Only the initial
        connecting segment can cross inflated grid cells, and only where the
        clearance lower bound certifies the full sampled segment.
        """
        a, b = np.asarray(a, float), np.asarray(b, float)
        length = float(np.linalg.norm(b - a))
        n = max(1, math.ceil(length / min(0.02, self.resolution / 6)))
        between_sample_buffer = length / (2 * n)
        return all(
            self.clearance_lower_bound(a + (b - a) * (i / n))
            >= margin + between_sample_buffer + 1e-6
            for i in range(n + 1)
        )


    # BEGIN ACSR V1
    def segment_clearance_safe(self, a, b, margin=0.15):
        """Adaptive Lipschitz clearance certification."""

        enabled = os.getenv(
            "VLN_ADAPTIVE_CLEARANCE_CERT", "off"
        ).strip().lower() in ("on", "1", "true", "yes")

        if not enabled:
            return self._segment_clearance_safe_fixed(a, b, margin)

        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)

        if not np.isfinite(a).all() or not np.isfinite(b).all():
            return False

        # Preserve the original fast certification.
        if self._segment_clearance_safe_fixed(a, b, margin):
            return True

        # Only certify new segments within known map bounds.
        for p in (a, b):
            if not (
                self.xs.min() <= p[0] <= self.xs.max()
                and self.ys.min() <= p[1] <= self.ys.max()
            ):
                return False

        threshold = margin + 1e-6
        max_depth = 6

        def certify(p, q, lp, lq, depth):
            if not math.isfinite(lp) or not math.isfinite(lq):
                return False

            if min(lp, lq) < threshold:
                return False

            length = float(np.linalg.norm(q - p))
            lower = (lp + lq - length) / 2.0

            if lower >= threshold:
                return True

            if depth >= max_depth:
                return False

            mid = (p + q) / 2.0
            lm = self.clearance_lower_bound(mid)

            return (
                certify(p, mid, lp, lm, depth + 1)
                and certify(mid, q, lm, lq, depth + 1)
            )

        length = float(np.linalg.norm(b - a))

        n = max(1, math.ceil(
            length / min(0.02, self.resolution / 6)
        ))

        points = [
            a + (b - a) * (i / n)
            for i in range(n + 1)
        ]

        lbs = [
            self.clearance_lower_bound(p)
            for p in points
        ]

        return all(
            certify(
                points[i], points[i + 1],
                lbs[i], lbs[i + 1], 0
            )
            for i in range(n)
        )

    # END ACSR V1

    def nearest_free(self, point, max_distance_m=0.4):
        """Project a blocked goal only a small distance; never project start."""
        p = np.asarray(point, dtype=float)
        if self.world_to_cell(p) is None:
            return None
        cells = np.argwhere(~self.occupied)
        if len(cells) == 0:
            return None
        centers = np.column_stack((self.xs[cells[:, 1]], self.ys[cells[:, 0]]))
        distances = np.linalg.norm(centers - p, axis=1)
        idx = int(np.argmin(distances))
        if distances[idx] > max_distance_m:
            return None
        return tuple(map(int, cells[idx]))

    def astar(self, start, goal):
        if not (self.is_free(start) and self.is_free(goal)):
            return None
        def h(a):
            return math.hypot(a[0] - goal[0], a[1] - goal[1])
        best = {start: 0.0}
        parents = {start: None}
        queue = [(h(start), 0.0, start)]
        moves = [(dy, dx) for dy in (-1, 0, 1)
                 for dx in (-1, 0, 1) if (dx, dy) != (0, 0)]
        while queue:
            _, cost, curr = heapq.heappop(queue)
            if cost > best[curr] + 1e-9:
                continue
            if curr == goal:
                result = []
                while curr is not None:
                    result.append(curr)
                    curr = parents[curr]
                return result[::-1]
            cy, cx = curr
            for dy, dx in moves:
                nxt = (cy + dy, cx + dx)
                if not self.is_free(nxt):
                    continue
                if dx and dy:
                    if not self.is_free((cy, cx + dx)) or not self.is_free((cy + dy, cx)):
                        continue
                new = cost + math.hypot(dy, dx)
                if new + 1e-9 < best.get(nxt, math.inf):
                    best[nxt] = new
                    parents[nxt] = curr
                    heapq.heappush(queue, (new + h(nxt), new, nxt))
        return None


class GridAStarPlanner:
    """A* with an optional clearance-certified multi-segment start bridge.

    The VLM waypoints remain expressed in their capture-time body frame.
    Replanning may START at the latest robot pose, but the returned points are
    converted back into the ORIGINAL capture frame for MpcTracker compatibility.

    V3 is deliberately fail-closed: a short path is output only if each bridge
    segment clears the same conservative lower-bound margin as GridSafetyMonitor.
    """

    def __init__(self, grid_path, *, step_m=0.08, max_goal_projection_m=0.4,
                 max_path_length_m=8.0, max_start_bridge_m=0.45,
                 safety_margin_m=0.15, max_curved_bridge_m=0.90,
                 curved_step_m=0.04, max_curved_nodes=2500,
                 capture_drift_tolerance_m=0.08):
        self.grid = SceneGrid(grid_path)
        # BEGIN NAVIGATION RECOVERY V3.2
        self.reachability = GridReachability(self.grid)
        # END NAVIGATION RECOVERY V3.2
        self.step_m = float(step_m)
        self.max_goal_projection_m = float(max_goal_projection_m)
        # Opt-in only: do not alter historical behaviour by default.
        self.disconnected_projection_enabled = os.getenv(
            'VLN_DISCONNECTED_PROJECTION', 'off'
        ).strip().lower() in ('on', '1', 'true', 'yes')
        self.max_path_length_m = float(max_path_length_m)
        self.max_start_bridge_m = float(max_start_bridge_m)
        self.safety_margin_m = float(safety_margin_m)
        self.max_curved_bridge_m = float(max_curved_bridge_m)
        self.curved_step_m = float(curved_step_m)
        self.max_curved_nodes = int(max_curved_nodes)
        self.capture_drift_tolerance_m = float(capture_drift_tolerance_m)
        if (min(self.step_m, self.max_goal_projection_m, self.max_path_length_m,
                self.max_start_bridge_m, self.max_curved_bridge_m,
                self.curved_step_m) <= 0 or self.safety_margin_m < 0
                or self.max_curved_nodes < 1
                or self.capture_drift_tolerance_m < 0):
            raise ValueError("Invalid planner parameters")
        self.last_status = 'init'
        self.last_goal_projected = False
        self.last_goal_projection_reason = 'none'
        self.last_goal_projection_distance_m = 0.0
        self.last_goal_original_xy = None
        self.last_goal_projected_xy = None
        self.last_nodes = 0
        self.last_path_length_m = 0.0
        self.last_start_recovered = False
        self.last_start_lb_m = None
        self.last_bridge_method = 'none'
        self.last_bridge_length_m = 0.0
        self.last_capture_drift_m = 0.0

    def _direct_bridge(self, start_xy, goal_cell):
        """Preserve original V2 behavior: certified straight connection."""
        free_cells = np.argwhere(~self.grid.occupied)
        choices = []
        for iy, ix in free_cells:
            cell = (int(iy), int(ix))
            target = self.grid.cell_to_world(cell)
            length = float(np.linalg.norm(target - start_xy))
            if length > self.max_start_bridge_m:
                continue
            if not self.grid.segment_clearance_safe(
                start_xy, target, self.safety_margin_m
            ):
                continue
            possible = self.grid.astar(cell, goal_cell)
            if possible is None:
                continue
            nodes = np.asarray([self.grid.cell_to_world(c) for c in possible])
            route_length = length + sum(
                float(np.linalg.norm(b - a)) for a, b in zip(nodes[:-1], nodes[1:])
            )
            choices.append((route_length, cell, possible))
        if not choices:
            return None
        _, cell, possible = min(choices, key=lambda item: item[0])
        target = self.grid.cell_to_world(cell)
        return [np.asarray(start_xy, float), target], possible

    def _curved_bridge(self, start_xy, goal_cell):
        """Search a fine XY lattice through certified safe clearance space.

        Unlike V2's one-segment bridge, this can move *around* an inflated
        grid cell before joining a true A* free cell. Every lattice EDGE,
        including the final link to the free cell center, must be certified.
        The explored curve is bounded in length, area, and number of nodes.
        """
        grid = self.grid
        start_xy = np.asarray(start_xy, float)
        fine = min(self.curved_step_m, grid.resolution / 3.0)
        max_length = self.max_curved_bridge_m
        max_radius = max_length  # bounded local search
        moves = [(di, dj) for di in (-1, 0, 1)
                 for dj in (-1, 0, 1) if di or dj]
        cache = {(0, 0): tuple(start_xy)}
        safe_cache = {}

        def pos(node):
            value = cache.get(node)
            if value is None:
                value = tuple(start_xy + fine * np.asarray(node, float))
                cache[node] = value
            return np.asarray(value, float)

        def safe_node(node):
            value = safe_cache.get(node)
            if value is not None:
                return value
            p = pos(node)
            value = (grid.world_to_cell(p) is not None and
                     grid.clearance_lower_bound(p) >= self.safety_margin_m + 1e-6)
            safe_cache[node] = value
            return value

        if not safe_node((0, 0)):
            return None

        # Dijkstra, so short/smooth connector candidates are found first.
        distances = {(0, 0): 0.0}
        parents = {(0, 0): None}
        queue = [(0.0, (0, 0))]
        explored = 0
        winner = None
        best_cost = math.inf
        while queue and explored < self.max_curved_nodes:
            cost, node = heapq.heappop(queue)
            if cost > distances.get(node, math.inf) + 1e-9:
                continue
            explored += 1
            p = pos(node)
            cell = grid.world_to_cell(p)
            if grid.is_free(cell):
                center = grid.cell_to_world(cell)
                final_dist = float(np.linalg.norm(center - p))
                if (cost + final_dist <= max_length + 1e-9
                        and grid.segment_clearance_safe(
                            p, center, self.safety_margin_m)):
                    possible = grid.astar(cell, goal_cell)
                    if possible is not None:
                        way = [grid.cell_to_world(c) for c in possible]
                        tail_length = sum(float(np.linalg.norm(b-a))
                                          for a, b in zip(way[:-1], way[1:]))
                        total = cost + final_dist + tail_length
                        if total < best_cost:
                            winner = (node, center, possible)
                            best_cost = total
                        # Find a few options, but prevent an unbounded search.
                        if explored >= 80 and winner is not None:
                            break
            for di, dj in moves:
                nxt = (node[0] + di, node[1] + dj)
                new_cost = cost + fine * math.hypot(di, dj)
                if (new_cost > max_length + 1e-9
                        or new_cost >= distances.get(nxt, math.inf) - 1e-9):
                    continue
                q = pos(nxt)
                if (np.linalg.norm(q - start_xy) > max_radius + 1e-9
                        or not safe_node(nxt)):
                    continue
                if not grid.segment_clearance_safe(p, q, self.safety_margin_m):
                    continue
                distances[nxt] = new_cost
                parents[nxt] = node
                heapq.heappush(queue, (new_cost, nxt))

        if winner is None:
            return None
        last_node, center, grid_cells = winner
        lattice_nodes = []
        node = last_node
        while node is not None:
            lattice_nodes.append(pos(node))
            node = parents[node]
        lattice_nodes.reverse()
        if float(np.linalg.norm(lattice_nodes[-1] - center)) > 1e-7:
            lattice_nodes.append(np.asarray(center, float))
        return lattice_nodes, grid_cells

    @staticmethod
    def _parse_pose(pose):
        if isinstance(pose, Mapping):
            return np.asarray([pose['x'], pose['y'], pose['yaw']], dtype=float)
        return np.asarray(pose, dtype=float)

    def plan(self, waypoints, capture_pose, current_pose=None):
        self.last_status = 'invalid_input'
        self.last_goal_projected = False
        self.last_goal_projection_reason = 'none'
        self.last_goal_projection_distance_m = 0.0
        self.last_goal_original_xy = None
        self.last_goal_projected_xy = None
        self.last_nodes = 0
        self.last_path_length_m = 0.0
        self.last_start_recovered = False
        self.last_start_lb_m = None
        self.last_bridge_method = 'none'
        self.last_bridge_length_m = 0.0
        self.last_capture_drift_m = 0.0
        try:
            wp = np.asarray(waypoints, dtype=float)
            capture = self._parse_pose(capture_pose)
            actual = capture if current_pose is None else self._parse_pose(current_pose)
        except (TypeError, ValueError, KeyError):
            return None
        if (wp.ndim != 2 or wp.shape[1] != 3 or len(wp) == 0
                or capture.shape != (3,) or actual.shape != (3,)
                or not np.isfinite(wp).all() or not np.isfinite(capture).all()
                or not np.isfinite(actual).all()):
            return None

        # Decode VLM local path in capture-time world frame.
        c, s = math.cos(capture[2]), math.sin(capture[2])
        rot = np.array([[c, -s], [s, c]])
        world = wp[:, :2] @ rot.T + capture[:2]
        # V3: actual robot XY rather than potentially stale capture XY.
        start_xy = np.asarray(actual[:2], dtype=float)
        raw_path = np.vstack((start_xy, world))
        self.last_capture_drift_m = float(np.linalg.norm(start_xy - capture[:2]))

        start_cell = self.grid.world_to_cell(start_xy)
        if start_cell is None:
            self.last_status = 'start_outside_map'
            return None
        start_blocked = not self.grid.is_free(start_cell)
        if start_blocked:
            self.last_start_lb_m = self.grid.clearance_lower_bound(start_xy)
            if self.last_start_lb_m < self.safety_margin_m + 1e-6:
                self.last_status = 'start_unsafe_or_uncertain'
                return None

        # Do not reuse a stale frame-local path if the robot moved substantially.
        if (not start_blocked
                and self.last_capture_drift_m <= self.capture_drift_tolerance_m
                and self.grid.path_free(raw_path)):
            self.last_status = 'original_safe'
            return tuple(tuple(map(float, p)) for p in wp)

        goal_xy = np.asarray(world[-1], dtype=float)
        original_goal_xy = goal_xy.copy()
        goal_cell = self.grid.world_to_cell(goal_xy)
        _outside_projection = False

        if goal_cell is None:
            import os

            _enabled = os.getenv(
                "VLN_BOUNDARY_PROJECTION", "off"
            ).strip().lower() in ("on", "true", "1", "yes")

            _map_file = os.getenv("VLN_GRID_MAP")

            if not _enabled or start_blocked or not _map_file:
                self.last_status = 'goal_outside_map'
                return None

            _margin = float(os.getenv("VLN_BOUNDARY_MARGIN_M", "0.24"))
            _margin = max(0.0, _margin)

            with np.load(_map_file) as _data:
                _xs = _data["xs"]
                _ys = _data["ys"]
                _occupied = _data["occupied"]
                _clearance = _data["clearance"]

            _xx, _yy = np.meshgrid(_xs, _ys)
            _dist = np.hypot(
                _xx - goal_xy[0],
                _yy - goal_xy[1]
            )

            _valid = (
                (~_occupied)
                & np.isfinite(_clearance)
                & (_clearance >= 0.15)
                & (_dist <= self.max_goal_projection_m)
                & (_xx >= _xs.min() + _margin - 1e-6)
                & (_xx <= _xs.max() - _margin + 1e-6)
                & (_yy >= _ys.min() + _margin - 1e-6)
                & (_yy <= _ys.max() - _margin + 1e-6)
            )

            _candidate = None

            _indices = sorted(
                np.argwhere(_valid),
                key=lambda rc: _dist[rc[0], rc[1]]
            )

            for _iy, _ix in _indices:
                _xy = np.array(
                    [_xx[_iy, _ix], _yy[_iy, _ix]],
                    dtype=float
                )
                _cell = self.grid.world_to_cell(_xy)

                if _cell is None or not self.grid.is_free(_cell):
                    continue

                if not self.reachability.connected(start_cell, _cell):
                    continue

                _candidate = _cell
                break

            if _candidate is None:
                self.last_status = 'goal_outside_map'
                return None

            goal_cell = _candidate
            goal_xy = self.grid.cell_to_world(goal_cell)
            self.last_goal_projected = True
            _outside_projection = True
        if not self.grid.is_free(goal_cell):
            # BEGIN NAVIGATION RECOVERY V3.2: reachable-component projection
            if not start_blocked:
                start_component = self.reachability.label(start_cell)
                candidate = self.reachability.nearest_in_component(
                    goal_xy, start_component, self.max_goal_projection_m
                )
                if candidate is None:
                    # Distinguish no free candidate from a disconnected one.
                    nearest = self.grid.nearest_free(
                        goal_xy, self.max_goal_projection_m
                    )
                    self.last_status = (
                        'goal_disconnected' if nearest is not None else 'goal_blocked'
                    )
                    return None
                goal_cell = candidate
            else:
                # For a blocked start, retain the verified V3 bridge search.
                goal_cell = self.grid.nearest_free(
                    goal_xy, self.max_goal_projection_m
                )
                if goal_cell is None:
                    self.last_status = 'goal_blocked'
                    return None
            self.last_goal_projected = True
            goal_xy = self.grid.cell_to_world(goal_cell)
            # END NAVIGATION RECOVERY V3.2
        elif (not start_blocked and
              not self.reachability.connected(start_cell, goal_cell)):
            # BEGIN DISCONNECTED GOAL PROJECTION V1 (opt-in)
            # Only redirect to a nearby cell in the robot's OWN component.
            # A* and all existing geometry/safety checks still run afterward.
            if not self.disconnected_projection_enabled:
                self.last_status = 'goal_disconnected'
                return None
            start_component = self.reachability.label(start_cell)
            candidate = self.reachability.nearest_in_component(
                goal_xy, start_component, self.max_goal_projection_m
            )
            if candidate is None:
                self.last_status = 'goal_disconnected'
                return None
            goal_cell = candidate
            self.last_goal_projected = True
            goal_xy = self.grid.cell_to_world(goal_cell)
            # END DISCONNECTED GOAL PROJECTION V1

        if self.last_goal_projected:
            if _outside_projection:
                self.last_goal_projection_reason = 'outside_map'
            else:
                self.last_goal_projection_reason = (
                    'blocked_goal' if not self.grid.is_free(
                        self.grid.world_to_cell(original_goal_xy)
                    ) else 'disconnected_free_goal'
                )
            self.last_goal_projection_distance_m = float(
                np.linalg.norm(goal_xy - original_goal_xy)
            )
            self.last_goal_original_xy = list(map(float, original_goal_xy))
            self.last_goal_projected_xy = list(map(float, goal_xy))

        bridge_pts = [start_xy]
        if not start_blocked:
            cells = self.grid.astar(start_cell, goal_cell)
            if cells is None:
                self.last_status = 'no_path'
                return None
        else:
            result = self._direct_bridge(start_xy, goal_cell)
            if result is not None:
                bridge_pts, cells = result
                self.last_bridge_method = 'straight'
            else:
                result = self._curved_bridge(start_xy, goal_cell)
                if result is None:
                    self.last_status = 'no_safe_start_bridge'
                    return None
                bridge_pts, cells = result
                self.last_bridge_method = 'curved'
            self.last_start_recovered = True
            self.last_bridge_length_m = sum(
                float(np.linalg.norm(b-a))
                for a, b in zip(bridge_pts[:-1], bridge_pts[1:])
            )

        grid_route = [self.grid.cell_to_world(cell) for cell in cells]
        if start_blocked:
            # bridge_pts ends exactly at the first A* free cell center.
            route = np.vstack((np.asarray(bridge_pts),
                               np.asarray(grid_route[1:], dtype=float).reshape(-1, 2), goal_xy))
            bridge_end = len(bridge_pts) - 1
        else:
            route = np.vstack((start_xy, np.asarray(grid_route), goal_xy))
            bridge_end = 0

        # Remove duplicate points, updating the bridge endpoint index.
        filtered = [route[0]]
        filtered_bridge_end = 0
        for i, p in enumerate(route[1:], start=1):
            if np.linalg.norm(p - filtered[-1]) > 1e-6:
                filtered.append(p)
            if i == bridge_end:
                filtered_bridge_end = len(filtered) - 1
        route = np.asarray(filtered)
        bridge_end = filtered_bridge_end
        self.last_nodes = len(cells)
        self.last_path_length_m = sum(float(np.linalg.norm(b-a))
                                      for a, b in zip(route[:-1], route[1:]))

        if start_blocked:
            route_valid = (
                all(self.grid.segment_clearance_safe(
                    a, b, self.safety_margin_m
                ) for a, b in zip(route[:bridge_end], route[1:bridge_end+1]))
                and self.grid.path_free(route[bridge_end:])
            )
        else:
            route_valid = self.grid.path_free(route)
        if self.last_path_length_m > self.max_path_length_m or not route_valid:
            self.last_status = 'path_invalid'
            return None
        if len(route) < 2:
            self.last_status = 'no_progress'
            return None

        points = [route[0]]
        bridge_last_idx = 0
        for segment_idx, (a, b) in enumerate(zip(route[:-1], route[1:])):
            n = max(1, math.ceil(float(np.linalg.norm(b-a)) / self.step_m))
            for j in range(1, n+1):
                points.append(a + (b-a)*(j/n))
            if start_blocked and segment_idx == bridge_end - 1:
                bridge_last_idx = len(points) - 1
        points = np.asarray(points)

        if start_blocked:
            sampled_valid = (
                all(self.grid.segment_clearance_safe(
                    a, b, self.safety_margin_m
                ) for a, b in zip(points[:bridge_last_idx],
                                  points[1:bridge_last_idx+1]))
                and self.grid.path_free(points[bridge_last_idx:])
            )
        else:
            sampled_valid = self.grid.path_free(points)
        if not sampled_valid:
            self.last_status = 'resampled_path_invalid'
            return None

        # Convert world path back to CAPTURE frame expected by MpcTracker.
        local_xy = (points[1:] - capture[:2]) @ rot
        result = []
        for i, xy in enumerate(local_xy, start=1):
            direction = points[i] - points[i-1]
            heading = math.atan2(direction[1], direction[0])
            yaw_local = math.atan2(math.sin(heading-capture[2]),
                                   math.cos(heading-capture[2]))
            result.append((float(xy[0]), float(xy[1]), yaw_local))
        self.last_status = (
            'astar_curved_start_recovered' if self.last_bridge_method == 'curved'
            else 'astar_start_recovered' if start_blocked
            else 'astar_detour'
        )
        return tuple(result)
