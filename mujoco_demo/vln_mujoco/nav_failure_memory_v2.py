"""Bounded online planning-failure memory for MEM-inspired LightNav-0 V2.

This is textual *planner feedback*, not a learned or trained MEM network.
No oracle goal positions, goal distances, or assumed physical obstacles are used.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

# The wording is deliberately calibrated: mapped free space, occupancy, and
# connectivity are properties of the *known* grid, not necessarily the world.
FEEDBACK = {
    "goal_outside_map": (
        "A previously proposed local waypoint was outside the currently known "
        "map; unmapped space is not necessarily physically blocked."
    ),
    "goal_blocked": (
        "A previously proposed local waypoint was blocked in the current "
        "occupancy grid."
    ),
    "goal_disconnected": (
        "A previously proposed local waypoint was not connected to the robot "
        "through the currently known free grid."
    ),
    "no_path": (
        "The local grid planner could not find a safe route for a previous "
        "waypoint proposal."
    ),
}


@dataclass(frozen=True)
class FailureNote:
    status: str
    stamp_ns: int
    count: int


class NavigationFailureMemory:
    """Record planner rejection evidence from one navigation episode.

    Prevents duplicate logging for the same source frame. The bounded history
    is chronological; counts remain useful in logs, while prompt is capped.
    """

    def __init__(self, *, max_events: int = 12, max_kinds: int = 3):
        if not (1 <= max_events <= 50 and 1 <= max_kinds <= 4):
            raise ValueError("invalid failure memory bounds")
        self._events: deque[tuple[str, int]] = deque(maxlen=max_events)
        self._seen_stamps: set[int] = set()
        self._max_kinds = max_kinds
        self._safe_paths = 0
        self._recovery_attempts = 0

    def record(self, status: str, stamp_ns: int) -> FailureNote | None:
        if status not in FEEDBACK:
            return None
        stamp = int(stamp_ns)
        if stamp in self._seen_stamps:
            return None
        # Keep the de-dup set bounded with the history.
        if len(self._events) == self._events.maxlen:
            _, old_stamp = self._events[0]
            self._seen_stamps.discard(old_stamp)
        self._events.append((status, stamp))
        self._seen_stamps.add(stamp)
        return FailureNote(status, stamp, self.counts()[status])

    def counts(self) -> dict[str, int]:
        return dict(Counter(status for status, _ in self._events))

    def record_safe_path(self) -> None:
        self._safe_paths = min(3, self._safe_paths + 1)

    def record_recovery(self) -> None:
        self._recovery_attempts = min(2, self._recovery_attempts + 1)

    @property
    def recovery_attempts(self) -> int:
        return self._recovery_attempts

    def prompt(self, original_instruction: str, *, max_chars: int = 500) -> str:
        if not self._events:
            return original_instruction
        if not original_instruction or len(original_instruction) > max_chars:
            return original_instruction
        recent_kinds = list(dict.fromkeys(
            status for status, _ in reversed(self._events)
        ))[:self._max_kinds]
        header = (
            "\nTask memory from this run (no semantic goal confirmation):\n"
            f"- At least {self._safe_paths} safe local path(s) reached MPC.\n"
            f"- Recovery attempts: {self._recovery_attempts}.\n"
            "Recent planner feedback:\n"
        )
        footer = ("\nFollow the original task using the current camera view and "
                  "visual history; reconsider the local waypoint.")
        notes = ["- " + FEEDBACK[kind] for kind in recent_kinds]
        # Preserve the entire original instruction; reduce memory if necessary.
        while notes:
            output = original_instruction + header + "\n".join(notes) + footer
            if len(output) <= max_chars:
                return output
            notes.pop()
        return original_instruction
