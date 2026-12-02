"""Distinct-evidence accounting for rejected VLN trajectories.

This module does NOT change navigation/guard decisions or override safety.
All rejected paths remain rejected.  It only counts distinct decisions
from the same capture pose and full raw waypoint sequence and enforces
an independent wall-clock watchdog for repeated rejects.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math


def path_signature(capture_pose, waypoints, *, digits=4) -> str:
    """Deterministic signature of (capture SE2, entire raw waypoint trajectory).

    Frame stamp is intentionally excluded: multiple model replies based on
    the same robot pose/path are not independent evidence in a static scene.
    """
    try:
        if len(capture_pose) != 3 or not waypoints:
            raise ValueError("empty capture/waypoints")
        pose = [float(x) for x in capture_pose]
        points = [[float(x) for x in point] for point in waypoints]
        if not all(len(p) == 3 for p in points):
            raise ValueError("invalid waypoint dimensions")
        if not all(math.isfinite(x) for x in pose + [a for p in points for a in p]):
            raise ValueError("nonfinite data")
        payload = [
            [round(x, digits) for x in pose],
            [[round(x, digits) for x in p] for p in points],
        ]
        encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError, OverflowError):
        # Do not silently drop invalid-path evidence: Path Guard rejects it.
        encoded = b"<invalid-capture-or-waypoints>"
    return hashlib.sha256(encoded).hexdigest()[:16]


@dataclass(frozen=True)
class EvidenceUpdate:
    signature: str
    is_new: bool
    distinct_count: int
    total_rejects: int
    elapsed_s: float
    timed_out: bool


class PathRejectionEvidence:
    def __init__(self, timeout_s=10.0):
        self.timeout_s = float(timeout_s)
        if not math.isfinite(self.timeout_s) or not (1.0 <= self.timeout_s <= 120.0):
            raise ValueError("VLN_PATH_REJECT_TIMEOUT_S must be 1..120")
        self.reset()

    def reset(self):
        self._seen = set()
        self._first_t = None
        self._last_t = None
        self._total = 0

    def record(self, capture_pose, waypoints, now_s) -> EvidenceUpdate:
        now = float(now_s)
        if not math.isfinite(now):
            raise ValueError("invalid monotonic time")
        if self._last_t is not None and now < self._last_t:
            raise ValueError("nonmonotonic time")
        self._last_t = now
        if self._first_t is None:
            self._first_t = now
        signature = path_signature(capture_pose, waypoints)
        is_new = signature not in self._seen
        self._seen.add(signature)
        self._total += 1
        elapsed = max(0.0, now - self._first_t)
        return EvidenceUpdate(signature, is_new, len(self._seen), self._total,
                              elapsed, elapsed >= self.timeout_s)
