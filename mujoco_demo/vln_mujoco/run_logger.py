import os
"""JSONL experiment logging for VLN baseline evaluation."""

import json
import time
from datetime import datetime, timezone
from pathlib import Path


class RunLogger:
    def __init__(self):
        self.root = Path(__file__).resolve().parents[1] / "experiments" / "logs"
        self.root.mkdir(parents=True, exist_ok=True)
        self.file = None
        self.path = None

    def start(self, instruction: str):
        self.finish("restart")

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        self.path = self.root / f"baseline_{stamp}.jsonl"
        self.file = self.path.open("w", encoding="utf-8", buffering=1)

        self.record("start", {
            "instruction": instruction,
            "method": (
                "safety_stop_v1"
                if os.environ.get("VLN_SAFETY_MODE") == "stop"
                else "original_lightnav_mpc"
            ),
            "test_obstacle": os.environ.get(
                "VLN_TEST_OBSTACLE", ""
            ),
            "mpc_mode": os.environ.get("VLN_MPC_MODE", "original"),
            "safety_mode": os.environ.get("VLN_SAFETY_MODE", "off"),
            "local_planner_mode": os.environ.get(
                "VLN_LOCAL_PLANNER", "off"
            ),
        })
        print(f"[RunLogger] Started: {self.path}")

    def record(self, event: str, data: dict):
        if self.file is None:
            return

        row = {
            "timestamp_ns": time.time_ns(),
            "event": event,
            **data,
        }
        self.file.write(json.dumps(row, ensure_ascii=False) + "\n")

    def finish(self, reason: str):
        if self.file is None:
            return

        self.record("end", {"reason": reason})
        self.file.close()
        self.file = None
