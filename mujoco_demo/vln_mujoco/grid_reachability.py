"""Static free-space connectivity with EXACT A* diagonal corner constraints.

Connectivity only diagnoses / filters endpoints. Never bypasses MPC or safety monitor.
"""
from __future__ import annotations
from collections import deque
import math
import numpy as np

class GridReachability:
    def __init__(self, grid):
        self.grid = grid
        self.labels = np.full(grid.occupied.shape, -1, dtype=np.int32)
        self.sizes = []
        for iy in range(grid.height):
            for ix in range(grid.width):
                if not grid.is_free((iy, ix)) or self.labels[iy, ix] >= 0:
                    continue
                cid = len(self.sizes)
                queue = deque([(iy, ix)])
                self.labels[iy, ix] = cid
                count = 0
                while queue:
                    y, x = queue.popleft()
                    count += 1
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            if not dx and not dy:
                                continue
                            nxt = (y + dy, x + dx)
                            if not grid.is_free(nxt):
                                continue
                            # Match SceneGrid.astar: no diagonal corner cutting.
                            if dy and dx and (not grid.is_free((y, x + dx))
                                              or not grid.is_free((y + dy, x))):
                                continue
                            if self.labels[nxt] < 0:
                                self.labels[nxt] = cid
                                queue.append(nxt)
                self.sizes.append(count)

    def label(self, cell):
        if not self.grid.is_free(cell):
            return -1
        return int(self.labels[cell])

    def connected(self, start, goal):
        a, b = self.label(start), self.label(goal)
        return a >= 0 and a == b

    def nearest_in_component(self, target_xy, cid, limit_m):
        if cid < 0:
            return None
        p = np.asarray(target_xy, dtype=float)
        cells = np.argwhere(self.labels == cid)
        if len(cells) == 0:
            return None
        centers = np.column_stack((self.grid.xs[cells[:, 1]], self.grid.ys[cells[:, 0]]))
        ds = np.linalg.norm(centers - p, axis=1)
        idx = int(np.argmin(ds))
        if not math.isfinite(float(ds[idx])) or float(ds[idx]) > limit_m:
            return None
        return tuple(int(v) for v in cells[idx])
