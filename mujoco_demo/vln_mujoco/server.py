from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import os
import time
from pathlib import Path
from urllib.parse import urlparse
from .safety_mpc import make_mpc_tracker
from aiohttp import WSMsgType, web
from .local_planner import make_local_planner
from .model import SCENE_DATASET, SCENE_ID, SCENE_NAME
from .mpc import (
    A_MAX_V,
    A_MAX_W,
    CONTROL_RATE_HZ,
    HORIZON,
    MPC_DT_S,
    OBJNAV_V_MAX,
    ODOM_MATCH_MAX_GAP_S,
    ODOM_TIMEOUT_S,
    Q_WEIGHTS,
    R_WEIGHTS,
    TRACK_V_MAX,
    W_MAX,
    WAYPOINT_DT_S,
    MpcTracker,
)
from .simulation import Simulation
from .vln_client import VlnClient
from .goal_stop_gate import make_goal_stop_gate
from .goal_arrival_monitor import make_goal_arrival_monitor
from .path_consistency import PathConsistencyGuard, make_path_guard
from .path_reject_evidence_v32 import PathRejectionEvidence
from .safety_monitor import make_safety_monitor
from .safety_stagnation_v1 import SafetyStagnationTracker
from .nav_recovery_v33_state import NavRecoveryV33
from .run_logger import RunLogger

WEB_DIR = Path(__file__).resolve().parent / "web"


def empty_vln_result() -> dict[str, object]:
    return {
        "latency_ms": None,
        "visible": None,
        "stop": None,
        "apos_state": None,
        "opos_state": None,
        "apos_px": None,
        "opos_px": None,
    }


class VlnMujocoServer:
    def __init__(self, *, default_vln_server: str = "", simulation: Simulation | None = None) -> None:
        self.simulation = simulation or Simulation()
        self.vln = VlnClient(logging.getLogger("vln_mujoco.vln"), default_vln_server)
        # BEGIN NAVIGATION GUARD V2
        # BEGIN PATH GUARD V3.1
        self.path_guard = make_path_guard()
        if self.path_guard is not None:
            print(
                "[PathGuard CONFIG]",
                "mode=", self.path_guard.mode,
                "initial_deg=", self.path_guard.max_initial_turn_deg,
                "step_deg=", self.path_guard.max_step_turn_deg,
                flush=True,
            )
        self.path_guard_safe = None
        if self.path_guard is not None:
            self.path_guard_safe = PathConsistencyGuard(
                mode="observe",
                lookahead_m=self.path_guard.lookahead_m,
                max_initial_turn_deg=self.path_guard.max_initial_turn_deg,
                max_step_turn_deg=self.path_guard.max_step_turn_deg,
                max_cross_track_m=self.path_guard.max_cross_track_m,
            )
        # END PATH GUARD V3.1
        self._planner_fail_streak = 0
        # BEGIN NAVIGATION RECOVERY V3.2
        self._nav_recovery_mode = os.getenv(
            "VLN_NAV_RECOVERY", "off"
        ).strip().lower()
        if self._nav_recovery_mode not in ("off", "observe", "reobserve"):
            raise ValueError("VLN_NAV_RECOVERY must be off/observe/reobserve")
        self._nav_recovery_limit = max(
            0, int(os.getenv("VLN_NAV_RECOVERY_MAX", "2"))
        )
        self._nav_recovery_timeout_s = float(
            os.getenv("VLN_NAV_RECOVERY_TIMEOUT_S", "8")
        )
        if not (0 < self._nav_recovery_timeout_s <= 60):
            raise ValueError("Invalid VLN_NAV_RECOVERY_TIMEOUT_S")
        self._nav_recovery_attempt = 0
        self._nav_recovery_deadline = None
        # END NAVIGATION RECOVERY V3.2
        self._nav33 = (NavRecoveryV33.from_env() if
            os.getenv("VLN_NAV_RECOVERY_V33", "off").strip().lower()
            in ("1", "true", "on", "yes") else None)
        if self._nav33 is not None and self._nav_recovery_mode != "reobserve":
            raise ValueError("V3.3 requires VLN_NAV_RECOVERY=reobserve")
        self._direction_reject_streak = 0
        self._planner_fail_limit = max(1, int(os.environ.get('VLN_PLANNER_MAX_FAILURES', '5')))
        self._direction_reject_limit = max(1, int(os.environ.get('VLN_DIRECTION_REJECT_LIMIT', '4')))
        # BEGIN PATH GUARD EVIDENCE V3.2
        self._path_evidence_enabled = (
            os.getenv("VLN_PATH_EVIDENCE", "off").strip().lower() in
            ("on", "1", "true", "yes")
        )
        self._path_reject_evidence = PathRejectionEvidence(
            timeout_s=float(os.getenv("VLN_PATH_REJECT_TIMEOUT_S", "10"))
        )
        # END PATH GUARD EVIDENCE V3.2
        # END NAVIGATION GUARD V2
        self.goal_stop_gate = make_goal_stop_gate()
        # BEGIN GOAL ARRIVAL V1
        self.goal_arrival_monitor = make_goal_arrival_monitor()
        # END GOAL ARRIVAL V1
        self._goal_active_instruction = ""
        self._goal_retry_deadline = None
        self.sockets: set[web.WebSocketResponse] = set()
        self.manual_owner: web.WebSocketResponse | None = None
        self.auto_owner: web.WebSocketResponse | None = None
        self.update_task: asyncio.Task | None = None
        self.last_frame_stamp = 0
        self.waypoints: tuple[tuple[float, float, float], ...] = ()
        self.last_result = empty_vln_result()
        self.auto_command = (0.0, 0.0)
        self.mpc = make_mpc_tracker()
        self.safety_monitor = make_safety_monitor()
        self.safety_stagnation = SafetyStagnationTracker.from_env()
        self.run_logger = RunLogger()
        self.capture_poses: dict[int, tuple[float, float, float]] = {}
        self._last_runtime_signature: tuple[object, ...] | None = None
        self.local_planner = make_local_planner()
        self._planner_fail_streak = 0

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/", self.index)
        app.router.add_get("/ws", self.websocket)
        app.router.add_get("/api/health", self.health)
        app.router.add_get("/api/camera.jpg", self.camera)
        app.router.add_get("/api/third-person.jpg", self.third_person_camera)
        app.router.add_static("/static", WEB_DIR)
        app.on_startup.append(self.on_startup)
        app.on_shutdown.append(self.on_shutdown)
        return app

    async def on_startup(self, _app: web.Application) -> None:
        self.simulation.start()
        self.update_task = asyncio.create_task(self.update_loop())

    async def on_shutdown(self, _app: web.Application) -> None:
        if self.update_task is not None:
            self.update_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.update_task
        self.vln.stop()
        self.vln.close()
        self.mpc.close()
        self.simulation.set_velocity(0.0, 0.0)
        self.simulation.stop()
        for socket in tuple(self.sockets):
            await socket.close(code=1001, message=b"server shutdown")

    async def index(self, _request: web.Request) -> web.FileResponse:
        return web.FileResponse(WEB_DIR / "index.html")

    async def health(self, _request: web.Request) -> web.Response:
        return web.json_response({"ok": True, **self.snapshot(None)})

    async def camera(self, _request: web.Request) -> web.Response:
        frame = self.simulation.frame()
        return self.camera_response(frame)

    async def third_person_camera(self, _request: web.Request) -> web.Response:
        frame = self.simulation.third_person_frame()
        return self.camera_response(frame)

    @staticmethod
    def camera_response(frame) -> web.Response:
        if frame is None:
            raise web.HTTPServiceUnavailable(text="camera is warming up")
        return web.Response(
            body=frame.jpeg,
            content_type="image/jpeg",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    async def websocket(self, request: web.Request) -> web.WebSocketResponse:
        origin = request.headers.get("Origin")
        if origin and urlparse(origin).netloc != request.host:
            raise web.HTTPForbidden(text="invalid WebSocket origin")
        socket = web.WebSocketResponse(heartbeat=20.0)
        await socket.prepare(request)
        self.sockets.add(socket)
        await socket.send_json({"type": "snapshot", "data": self.snapshot(socket)})
        try:
            async for message in socket:
                if message.type != WSMsgType.TEXT:
                    continue
                try:
                    payload = message.json()
                except Exception:
                    await self.result(socket, False, "invalid JSON")
                    continue
                if isinstance(payload, dict):
                    await self.handle_message(socket, payload)
        finally:
            self.sockets.discard(socket)
            if self.manual_owner is socket:
                self.manual_owner = None
                self.simulation.set_velocity(0.0, 0.0)
            if self.auto_owner is socket:
                self.stop_vln()
            await self.broadcast()
        return socket

    async def handle_message(self, socket: web.WebSocketResponse, payload: dict) -> None:
        kind = str(payload.get("type", ""))
        if kind == "set_server_url":
            try:
                url = self.vln.set_server_url(str(payload.get("server_url", "")))
            except ValueError as exc:
                await self.result(socket, False, str(exc))
            else:
                message = f"VLN Server: {url}" if url else "VLN Server configuration cleared"
                await self.result(socket, True, message, server_url=url)
            return
        if kind == "set_vln":
            if not bool(payload.get("enabled")):
                self.stop_vln()
                await self.result(socket, True, "VLN stopped")
                return
            if self.manual_owner not in {None, socket} or self.auto_owner not in {None, socket}:
                await self.result(socket, False, "another page owns robot control")
                return
            instruction = str(payload.get("instruction", "")).strip()
            if len(instruction) > 500:
                await self.result(socket, False, "instruction is too long")
                return
            try:
                self.vln.start(instruction)
                self._memv11_stop_expected = None
                self._planner_fail_streak = 0
                self._direction_reject_streak = 0
                if self.path_guard is not None:
                    self.path_guard.reset()
                    self.path_guard_safe.reset()
                self._path_reject_evidence.reset()
                # BEGIN MEM-VLN V2: new task gets a new memory
                from .nav_failure_memory_v2 import NavigationFailureMemory
                self._memv2_memory = NavigationFailureMemory()
                self._memv2_expected_connection = None
                # END MEM-VLN V2
                self._goal_active_instruction = instruction
                self._nav_recovery_attempt = 0
                self._nav_recovery_deadline = None
                self._goal_retry_deadline = None
                if self.goal_arrival_monitor is not None:
                    self.goal_arrival_monitor.reset()
                if self.goal_stop_gate is not None:
                    self.goal_stop_gate.reset()
            except ValueError as exc:
                await self.result(socket, False, str(exc))
                return
            if self.manual_owner is not None:
                self.manual_owner = None
            self.auto_owner = socket
            self.auto_command = (0.0, 0.0)
            self.waypoints = ()
            self.last_result = empty_vln_result()
            self.capture_poses.clear()
            self.mpc.reset()
            self.simulation.set_velocity(0.0, 0.0)
            # BEGIN RUN EPOCH GUARD V1: fresh image boundary for each batch run
            # frame.stamp_ns and time.time_ns() are Unix nanoseconds in this demo.
            self._run_epoch_start_ns = time.time_ns()
            self.last_frame_stamp = None
            # STOP_VERIFY_SHADOW_V1: reset per-run state
            self._sv1_shadow_pending = None
            self.run_logger.start(instruction)
            if os.getenv("VLN_RUN_EPOCH_GUARD", "off").strip().lower() in (
                    "on", "1", "true", "yes"):
                self.run_logger.record("run_epoch_started", {
                    "run_start_ns": self._run_epoch_start_ns,
                })
            # END RUN EPOCH GUARD V1
            await self.result(socket, True, "VLN started")
            return
        if kind == "acquire_control":
            if self.manual_owner not in {None, socket} or self.auto_owner not in {None, socket}:
                await self.result(socket, False, "another page owns robot control")
                return
            self.stop_vln()
            self.manual_owner = socket
            await self.result(socket, True, "manual control acquired")
            return
        if kind == "release_control":
            if self.manual_owner is socket:
                self.manual_owner = None
                self.simulation.set_velocity(0.0, 0.0)
            await self.result(socket, True, "manual control released")
            return
        if kind == "twist":
            if self.manual_owner is not socket:
                await self.result(socket, False, "acquire manual control first")
                return
            try:
                linear = float(payload.get("linear", 0.0))
                angular = float(payload.get("angular", 0.0))
            except (TypeError, ValueError):
                await self.result(socket, False, "velocity must be numeric")
                return
            if not all(math.isfinite(value) for value in (linear, angular)):
                await self.result(socket, False, "velocity must be finite")
                return
            self.simulation.set_velocity(linear, angular)
            return
        if kind == "stop":
            self.manual_owner = None
            self.stop_vln()
            self.simulation.set_velocity(0.0, 0.0)
            await self.result(socket, True, "robot stopped")
            return
        if kind == "reset":
            self.manual_owner = None
            self.stop_vln()
            self.simulation.reset()
            await self.result(socket, True, "simulation reset")
            return
        await self.result(socket, False, "unknown command")

    def _send_safe_auto_command(self) -> bool:
        """Apply the safety gate to an autonomous velocity command."""
        if self.auto_owner is None:
            return False
        if self._nav33 is not None and self._nav33.active:
            # Recovery commands are dispatched in _nav33_step, never by MPC.
            return False

        if self.safety_monitor is not None:
            state = self.simulation.snapshot()
            pose = state["pose"]
            decision = self.safety_monitor.check(
                (pose["x"], pose["y"], pose["yaw"]),
                self.auto_command,
            )

            # if decision.blocked:
            #     self.run_logger.record("safety_stop", {
            #         "sim_time": state["sim_time"],
            #         "pose": pose,
            #         "candidate_command": list(self.auto_command),
            #         "predicted_clearance_m":
            #             decision.min_clearance_m,
            #         "reason": decision.reason,
            #     })
            #     print(
            #         "[SafetyMonitor] STOP:",
            #         decision.reason,
            #         "predicted clearance:",
            #         round(decision.min_clearance_m, 4),
            #         flush=True,
            #     )
            #     self.run_logger.finish("safety_stop")
            #     self.stop_vln()
            #     return False
            if decision.blocked:
                # BEGIN SAFETY SPEED FALLBACK V1
                # This path is opt-in and only rescales predictive clearance
                # rejections; unknown/invalid/uncertain failures fail closed.
                import os
                _fallback_enabled = os.getenv(
                    "VLN_SAFETY_SPEED_FALLBACK", "off"
                ).strip().lower() in ("1", "on", "true", "yes")
                _original_command = tuple(self.auto_command)
                _accepted = None
                if (_fallback_enabled and decision.reason in (
                    "predicted_clearance_risk_braking",
                    "predicted_clearance_risk_command_hold",
                )):
                    for _scale in (0.8, 0.6, 0.4, 0.25, 0.125):
                        # Scale v and w together to preserve the nominal path
                        # curvature, and check EACH candidate with the SAME
                        # full safety monitor used for the original command.
                        _candidate = (
                            float(_original_command[0]) * _scale,
                            float(_original_command[1]) * _scale,
                        )
                        _candidate_decision = self.safety_monitor.check(
                            (pose["x"], pose["y"], pose["yaw"]),
                            _candidate,
                        )
                        if not _candidate_decision.blocked:
                            _accepted = (
                                _scale, _candidate, _candidate_decision
                            )
                            break

                if _accepted is not None:
                    _scale, _candidate, _candidate_decision = _accepted
                    self.auto_command = _candidate
                    self.run_logger.record("safety_speed_fallback", {
                        "sim_time": state["sim_time"],
                        "pose": pose,
                        "original_command": list(_original_command),
                        "applied_command": list(_candidate),
                        "scale": _scale,
                        "original_reject_reason": decision.reason,
                        "original_predicted_clearance_m": decision.min_clearance_m,
                        "applied_predicted_clearance_m": (
                            _candidate_decision.min_clearance_m
                        ),
                    })
                    # Continue to the ORIGINAL set_velocity call below.
                else:
                    self.auto_command = (0.0, 0.0)
                    self.simulation.set_velocity(0.0, 0.0)
                    self.mpc.reset()
                    self.run_logger.record("safety_hold", {
                        "sim_time": state["sim_time"],
                        "pose": pose,
                        "reason": decision.reason,
                        "predicted_clearance_m": decision.min_clearance_m,
                        "candidate_command": list(_original_command),
                    })
                    # BEGIN SAFETY STAGNATION V1: fail-stop only; no unsafe override.
                    if self.safety_stagnation.on_hold(state["sim_time"], pose):
                        self.run_logger.record("safety_stalled", {
                            "sim_time": state["sim_time"],
                            "pose": pose,
                            "duration_s": self.safety_stagnation.duration_s,
                            "hold_count": self.safety_stagnation.hold_count,
                            "travel_m": self.safety_stagnation.travel_m,
                            "reason": decision.reason,
                        })
                        self.run_logger.finish("safety_stalled")
                        self.stop_vln()
                    # END SAFETY STAGNATION V1
                    return False
                # END SAFETY SPEED FALLBACK V1

        self.simulation.set_velocity(*self.auto_command)
        return True

    # BEGIN MEM-VLN V2: bounded online planner-failure memory
    def _memv2_record_failure(self, planner_status, stamp_ns):
        if os.getenv("VLN_MEM_V2", "off").strip().lower() not in (
                "on", "true", "yes", "1"):
            return
        memory = getattr(self, "_memv2_memory", None)
        if memory is None:
            return
        note = memory.record(planner_status, stamp_ns)
        if note is not None:
            self.run_logger.record("memv2_failure", {
                "status": note.status,
                "stamp_ns": note.stamp_ns,
                "recent_counts": memory.counts(),
            })

    def _memv2_context(self, original_instruction, recovery_kind):
        if os.getenv("VLN_MEM_V2", "off").strip().lower() not in (
                "on", "true", "yes", "1"):
            return original_instruction
        memory = getattr(self, "_memv2_memory", None)
        if memory is None:
            return original_instruction
        prompted = memory.prompt(original_instruction)
        if prompted != original_instruction:
            self.run_logger.record("memv2_prompt", {
                "recovery_kind": recovery_kind,
                "counts": memory.counts(),
                "instruction": prompted,
                "prompt_len": len(prompted),
            })
        return prompted

    def _memv2_continue_after_failure(self) -> bool:
        if (os.getenv("VLN_MEM_V2", "off").strip().lower() not in
                ("on", "true", "yes", "1") or
                os.getenv("VLN_MEM_V1", "off").strip().lower() not in
                ("on", "true", "yes", "1")):
            return False
        memory = getattr(self, "_memv2_memory", None)
        if (memory is None or not memory.counts() or
                memory.recovery_attempts >= 2 or
                not self._goal_active_instruction):
            return False
        memory.record_recovery()
        instruction = self._memv2_context(
            self._goal_active_instruction, "planner_reject"
        )
        if instruction == self._goal_active_instruction:
            return False
        try:
            info = self.vln.continue_session(instruction)
        except (ValueError, RuntimeError) as exc:
            self.run_logger.record("memv2_continue_error", {"error": str(exc)})
            return False
        self._memv2_expected_connection = dict(info)
        self.run_logger.record("memv2_session_continued", {
            **info,
            "instruction": instruction,
            "history_preserved": True,
            "recovery_attempt": memory.recovery_attempts,
        })
        self.capture_poses.clear()
        frame = self.simulation.frame()
        if frame is not None:
            self.last_frame_stamp = frame.stamp_ns
        self.waypoints = ()
        self.last_result = empty_vln_result()
        return True
    # END MEM-VLN V2

    def _handle_model_stop(self) -> None:
        """Stop the robot, verify fixed experimental goal, and optionally re-observe."""
        self.safety_stagnation.reset()  # New stop-recovery phase.
        # Always invalidate old MPC results before asking for another VLM path.
        snapshot = self.simulation.snapshot()
        pose = snapshot["pose"]
        self.auto_command = (0.0, 0.0)
        self.simulation.set_velocity(0.0, 0.0)
        self.mpc.reset()
        self.waypoints = ()
        self.capture_poses.clear()
        self._goal_retry_deadline = None
        if self.goal_stop_gate is None:
            self.run_logger.finish("model_stop")
            self.stop_vln()
            return
        try:
            decision = self.goal_stop_gate.on_model_stop(pose)
        except ValueError as exc:
            self.run_logger.record("goal_check_error", {"error": str(exc)})
            self.run_logger.finish("goal_check_error")
            self.stop_vln()
            return
        # STOP_VERIFY_SHADOW_V1: legacy decision, not visual proof
        if getattr(self, "_sv1_shadow_pending", None) is not None:
            pending = self._sv1_shadow_pending
            self.run_logger.record("stop_verify_v1_legacy_decision", {
                "stop_stamp_ns": pending["stamp_ns"],
                "status": decision.status,
                "action": decision.action,
                "distance_m": decision.distance_m,
                "oracle_assisted": True,
            })
            if decision.action == "finish":
                self._sv1_shadow_pending = None
        self.run_logger.record("goal_check", {
            "pose": pose,
            "goal_xy": list(self.goal_stop_gate.goal_xy),
            "tolerance_m": self.goal_stop_gate.tolerance_m,
            "distance_m": decision.distance_m,
            "attempt": decision.attempt,
            "action": decision.action,
            "status": decision.status,
        })
        print(f"[GoalGate] {decision.status}, dist={decision.distance_m:.3f}m, "
              f"retry={decision.attempt}/{self.goal_stop_gate.max_retries}", flush=True)
        if decision.action == "finish":
            self.run_logger.finish(decision.status)
            self.stop_vln()
            return

        # Same-language re-observation, NOT oracle navigation. A separately
        # configured text may be used as an explicit prompt-recovery ablation.
        instruction = (os.environ.get("VLN_RECOVERY_INSTRUCTION", "").strip()
                       or self._goal_active_instruction)
        if not instruction:
            self.run_logger.finish("reobserve_no_instruction")
            self.stop_vln()
            return
        # BEGIN STOP-AWARE RECOVERY V1
        if os.getenv("VLN_STOP_AWARE_V1", "off").strip().lower() in (
            "on", "1", "true", "yes"
        ):
            is_chinese = any("\\u4e00" <= c <= "\\u9fff" for c in instruction)
            if is_chinese:
                reminder = (
                    "\\n\\n[停止复核] 上一次停止尚未被确认为任务完成。"
                    "请依据新的相机图像和观察历史重新判断。"
                    "目标暂时不可见不等于任务已经完成。"
                    "如果没有可靠的视觉完成证据，请继续寻找目标或规划安全的短距离导航动作，"
                    "不要仅因目标不可见而输出停止。"
                )
            else:
                reminder = (
                    "\\n\\n[STOP VERIFICATION] The previous STOP was not "
                    "confirmed as task completion. Reassess the fresh camera "
                    "image and observation history. A temporarily invisible "
                    "target does not mean the task is complete. If there is "
                    "no reliable visual evidence of completion, continue "
                    "searching or plan short, safe navigation waypoints. "
                    "Do not output STOP solely because the target is not visible."
                )
            instruction += reminder
            self.run_logger.record("stop_aware_prompt", {
                "attempt": decision.attempt,
                "reminder": reminder,
                "instruction_length": len(instruction),
            })
        # END STOP-AWARE RECOVERY V1

        instruction = self._memv2_context(instruction, "stop_recovery")
        try:
            # BEGIN MEM-VLN V1.1 STOP RECOVERY: preserve same WebSocket on retry.
            _memv11_enabled = os.getenv("VLN_MEM_STOP_V11", "off").strip().lower() in (
                "on", "1", "true", "yes")
            if _memv11_enabled:
                if os.getenv("VLN_MEM_V1", "off").strip().lower() not in (
                        "on", "1", "true", "yes"):
                    raise RuntimeError("VLN_MEM_STOP_V11 requires VLN_MEM_V1=on")
                _memv11_info = self.vln.continue_session(instruction)
                self._memv11_stop_expected = dict(_memv11_info)
                self.run_logger.record("memv11_stop_preserved_connection", {
                    **_memv11_info,
                    "attempt": decision.attempt,
                    "distance_m": decision.distance_m,
                })
                # Fresh capture after the revision change; do not replay last image.
                self.last_frame_stamp = None
            else:
                self._memv11_stop_expected = None
                self.vln.start(instruction)
            # END MEM-VLN V1.1 STOP RECOVERY
        except (ValueError, RuntimeError) as exc:
            self.run_logger.record("reobserve_error", {"error": str(exc)})
            self.run_logger.finish("reobserve_error")
            self.stop_vln()
            return
        self.last_result = empty_vln_result()
        self.run_logger.record("reobserve_start", {
            "attempt": decision.attempt,
            "instruction": instruction,
            "mode": "vlm_only_no_oracle_coordinates",
        })
        self._planner_fail_streak = 0
        self._direction_reject_streak = 0
        self._path_reject_evidence.reset()

        # Experimental: start a fresh direction-reference stage
        # after premature-stop re-observation.
        if os.getenv("VLN_STOP_RESET_GUARD", "off").strip().lower() in (
            "on", "1", "true", "yes"
        ):
            if self.path_guard is not None:
                self.path_guard.reset()
                if self.path_guard_safe is not None:
                    self.path_guard_safe.reset()
                self.run_logger.record("path_guard_reset", {
                    "reason": "premature_stop_retry",
                    "attempt": decision.attempt,
                })

        self._goal_retry_deadline = time.monotonic() + 8.0

    def stop_vln(self) -> None:
        self.safety_stagnation.reset()
        self._memv2_memory = None
        self._memv2_expected_connection = None
        self._memv11_stop_expected = None
        self._path_reject_evidence.reset()
        if self._nav33 is not None:
            self._nav33.reset()
        self._planner_fail_streak = 0
        self._direction_reject_streak = 0
        if self.path_guard is not None:
            self.path_guard.reset()
            self.path_guard_safe.reset()
        self._goal_retry_deadline = None
        self._goal_active_instruction = ""
        self.run_logger.finish("manual_stop")
        self.auto_owner = None
        self.auto_command = (0.0, 0.0)
        self.waypoints = ()
        self.last_result = empty_vln_result()
        self.capture_poses.clear()
        self.mpc.reset()
        self.vln.stop()
        self.simulation.set_velocity(0.0, 0.0)

    async def result(
        self,
        socket: web.WebSocketResponse,
        ok: bool,
        message: str,
        **details: object,
    ) -> None:
        await socket.send_json(
            {"type": "command_result", "ok": ok, "message": message, **details}
        )
        await self.broadcast()

    def snapshot(self, socket: web.WebSocketResponse | None) -> dict[str, object]:
        vln = self.vln.snapshot()
        mpc_state = "ERROR" if self.mpc.error else (
            "RUNNING" if self.auto_owner is not None else "IDLE"
        )
        return {
            "scene": {"id": SCENE_ID, "name": SCENE_NAME, "dataset": SCENE_DATASET},
            "robot": {"name": self.simulation.robot_name, "connected": True},
            "simulation": self.simulation.snapshot(),
            "vln": {
                "state": vln.state,
                "connected": vln.connected,
                "server_url": vln.server_url,
                "instruction": vln.instruction,
                "sequence": vln.sequence,
                "error": vln.error,
                "waypoints": [list(point) for point in self.waypoints],
                **self.last_result,
            },
            "mpc": {
                "state": mpc_state,
                "error": self.mpc.error,
                "solve_ms": self.mpc.solve_ms,
                "command": {
                    "linear": self.auto_command[0],
                    "angular": self.auto_command[1],
                },
                "parameters": {
                    "control_rate_hz": CONTROL_RATE_HZ,
                    "horizon": HORIZON,
                    "mpc_dt_s": MPC_DT_S,
                    "waypoint_dt_s": WAYPOINT_DT_S,
                    "track_v_max": TRACK_V_MAX,
                    "objnav_v_max": OBJNAV_V_MAX,
                    "w_max": W_MAX,
                    "a_max_v": A_MAX_V,
                    "a_max_w": A_MAX_W,
                    "q_x": Q_WEIGHTS[0],
                    "q_y": Q_WEIGHTS[1],
                    "q_yaw": Q_WEIGHTS[2],
                    "r_v": R_WEIGHTS[0],
                    "r_w": R_WEIGHTS[1],
                    "odom_match_max_gap_s": ODOM_MATCH_MAX_GAP_S,
                    "odom_timeout_s": ODOM_TIMEOUT_S,
                },
            },
            "control": {
                "manual": self.manual_owner is socket and socket is not None,
                "auto": self.auto_owner is socket and socket is not None,
                "locked": self.manual_owner not in {None, socket} or self.auto_owner not in {None, socket},
                "source": "vln" if self.auto_owner is not None else ("manual" if self.manual_owner is not None else "idle"),
            },
        }

    async def broadcast(self) -> None:
        self._last_runtime_signature = self.runtime_signature()
        for socket in tuple(self.sockets):
            if socket.closed:
                self.sockets.discard(socket)
                continue
            with contextlib.suppress(ConnectionError, RuntimeError):
                await socket.send_json({"type": "runtime", "data": self.snapshot(socket)})

    def runtime_signature(self) -> tuple[object, ...]:
        simulation = self.simulation.snapshot()
        pose = simulation["pose"]
        velocity = simulation["velocity"]
        command = simulation["command"]
        camera = simulation["camera"]
        vln = self.vln.snapshot()
        return (
            round(float(simulation["sim_time"]), 1),  # keep the page clock ticking while idle
            *(round(float(pose[key]), 6) for key in ("x", "y", "z", "yaw")),
            *(round(float(velocity[key]), 6) for key in ("linear", "angular")),
            *(round(float(command[key]), 6) for key in ("linear", "angular")),
            bool(camera["ready"]),
            vln.state,
            vln.connected,
            vln.server_url,
            vln.instruction,
            vln.sequence,
            vln.error,
            self.waypoints,
            self.last_result["latency_ms"],
            self.last_result["visible"],
            self.last_result["stop"],
            self.last_result["apos_state"],
            self.last_result["opos_state"],
            self.last_result["apos_px"],
            self.last_result["opos_px"],
            self.mpc.error,
            self.mpc.solve_ms,
            self.auto_command,
            self.manual_owner is not None,
            self.auto_owner is not None,
        )

    # BEGIN NAVIGATION RECOVERY V3.3
    def _nav33_begin(self, status):
        self._path_reject_evidence.reset()
        """Arm non-blocking recovery; no VLM restart until robot settles."""
        self.mpc.reset()
        self.auto_command = (0.0, 0.0)
        self.simulation.set_velocity(0.0, 0.0)
        self.waypoints = ()
        self.capture_poses.clear()
        self._nav_recovery_deadline = None
        if self._nav_recovery_attempt >= self._nav_recovery_limit:
            self.run_logger.record('nav_recovery_exhausted', {
                'status': status, 'attempts': self._nav_recovery_attempt,
            })
            self.run_logger.finish('nav_recovery_exhausted')
            self.stop_vln()
            return
        if not self._goal_active_instruction:
            self.run_logger.finish('nav_recovery_no_instruction')
            self.stop_vln()
            return
        self._nav_recovery_attempt += 1
        self._planner_fail_streak = 0
        self._direction_reject_streak = 0
        self._goal_retry_deadline = None
        self.last_result = empty_vln_result()
        if self.path_guard is not None:
            self.path_guard.reset()
            if self.path_guard_safe is not None:
                self.path_guard_safe.reset()
        state = self.simulation.snapshot()
        self._nav33.arm(
            self._nav_recovery_attempt, state['pose'],
            float(state['sim_time']), time.monotonic(),
            scan=(self._nav_recovery_attempt >= 2),
        )
        self.run_logger.record('nav33_settle_start', {
            'attempt': self._nav_recovery_attempt,
            'status': status,
            'phase': self._nav33.phase,
            'scan_planned': self._nav33.scan_required,
            'sim_time': state['sim_time'],
            'pose': state['pose'],
        })

    def _nav33_fail(self, reason):
        self.auto_command = (0.0, 0.0)
        self.simulation.set_velocity(0.0, 0.0)
        self.mpc.reset()
        self.run_logger.record('nav33_failure', {'reason': reason})
        self.run_logger.finish(reason)
        self.stop_vln()

    def _nav33_step(self):
        """One non-blocking state-machine tick; every scan command is safety-gated."""
        if self._nav33 is None or not self._nav33.active:
            return
        if self.auto_owner is None:
            self._nav33.reset()
            self.simulation.set_velocity(0.0, 0.0)
            return
        snap = self.simulation.snapshot()
        pose = snap['pose']
        try:
            step = self._nav33.advance(
                pose, float(snap['sim_time']), time.monotonic()
            )
        except (ValueError, TypeError, KeyError, RuntimeError) as exc:
            self._nav33_fail('nav33_state_error')
            return
        self.auto_command = (0.0, 0.0)
        for event in step.events:
            self.run_logger.record(event, {
                'attempt': self._nav_recovery_attempt,
                'sim_time': snap['sim_time'],
                'pose': pose,
            })
        if step.failure is not None:
            self._nav33_fail(step.failure)
            return
        if step.start_vlm:
            # Only new frames offered *after* this VLM start may satisfy recovery.
            self.capture_poses.clear()
            self.last_frame_stamp = None
            try:
                recovery_instruction = (
                    os.getenv("VLN_RECOVERY_INSTRUCTION", "").strip()
                    or self._goal_active_instruction
                )
                self.run_logger.record("recovery_instruction", {
                    "instruction": recovery_instruction,
                    "custom": recovery_instruction != self._goal_active_instruction,
                })
                _memv2_instruction = self._memv2_context(
                    recovery_instruction, "navigation_recovery"
                )
                # BEGIN MEM-VLN V1: optional same-WebSocket recovery
                if os.getenv("VLN_MEM_V1", "off").strip().lower() in (
                        "on", "1", "true", "yes"):
                    info = self.vln.continue_session(_memv2_instruction)
                    self._memv1_expected_connection = dict(info)
                    self.run_logger.record("memv1_preserved_connection", {
                        **info, "attempt": self._nav_recovery_attempt,
                    })
                else:
                    self.vln.start(_memv2_instruction)
                # END MEM-VLN V1
            except (ValueError, RuntimeError) as exc:
                self.run_logger.record('nav_recovery_error', {'error': str(exc)})
                self._nav33_fail('nav_recovery_error')
                return
            self._nav_recovery_deadline = (
                time.monotonic() + self._nav_recovery_timeout_s
            )
            self.run_logger.record('nav_recovery_start', {
                'attempt': self._nav_recovery_attempt,
                'mode': 'v33_settled_fresh_vlm_no_oracle_goal',
                'pose': pose,
                'sim_time': snap['sim_time'],
            })
            self.simulation.set_velocity(0.0, 0.0)
            return
        if step.command[1] != 0.0:
            # Fail closed unless the *full* installed monitor certifies rotation.
            if self.safety_monitor is None:
                self._nav33_fail('nav33_scan_no_safety_monitor')
                return
            decision = self.safety_monitor.check(
                (pose['x'], pose['y'], pose['yaw']), step.command
            )
            if decision.blocked:
                self.run_logger.record('nav33_scan_blocked', {
                    'reason': decision.reason,
                    'predicted_clearance_m': decision.min_clearance_m,
                })
                self._nav33_fail('nav33_scan_unsafe')
                return
            self.simulation.set_velocity(*step.command)
        else:
            self.simulation.set_velocity(0.0, 0.0)
    # END NAVIGATION RECOVERY V3.3

    async def update_loop(self) -> None:
        control_period_s = 1.0 / CONTROL_RATE_HZ
        next_control_s = time.monotonic()
        while True:
            frame = self.simulation.frame()
            # BEGIN RUN EPOCH GUARD V1: do not re-register a pre-run cached frame
            if (frame is not None and self.auto_owner is not None and
                    os.getenv("VLN_RUN_EPOCH_GUARD", "off").strip().lower()
                    in ("on", "1", "true", "yes") and
                    frame.stamp_ns <= self._run_epoch_start_ns):
                # Mark as seen, so repeated reads of one cached frame do not flood logs.
                if frame.stamp_ns != self.last_frame_stamp:
                    self.run_logger.record("run_epoch_frame_rejected", {
                        "stamp_ns": frame.stamp_ns,
                        "run_start_ns": self._run_epoch_start_ns,
                        "capture_pose": list(frame.pose),
                        "reason": "before_run_start",
                    })
                self.last_frame_stamp = frame.stamp_ns
                frame = None
            # END RUN EPOCH GUARD V1
            if (frame is not None and frame.stamp_ns != self.last_frame_stamp
                    and (self._nav33 is None or not self._nav33.active
                         or self._nav33.phase == "await")):
                if self.vln.offer_frame(frame.stamp_ns, frame.jpeg):
                    self.last_frame_stamp = frame.stamp_ns
                    self.capture_poses[frame.stamp_ns] = frame.pose
                    while len(self.capture_poses) > 32:
                        self.capture_poses.pop(next(iter(self.capture_poses)))
            for result in self.vln.take_results():
                # BEGIN RUN EPOCH GUARD V1: filter before nav33, logging and STOP
                if os.getenv("VLN_RUN_EPOCH_GUARD", "off").strip().lower() in (
                        "on", "1", "true", "yes"):
                    if self.auto_owner is None:
                        # No active task: silently discard late replies.
                        continue
                    _epoch_reject = (
                        "before_run_start"
                        if result.stamp_ns <= self._run_epoch_start_ns
                        else "missing_capture_in_current_run"
                        if result.stamp_ns not in self.capture_poses
                        else None
                    )
                    if _epoch_reject is not None:
                        self.run_logger.record("run_epoch_result_rejected", {
                            "stamp_ns": result.stamp_ns,
                            "run_start_ns": self._run_epoch_start_ns,
                            "reason": _epoch_reject,
                            "stop": result.stop,
                        })
                        continue
                # END RUN EPOCH GUARD V1
                if self._nav33 is not None and self._nav33.active:
                    if (self._nav33.phase != "await" or
                            result.stamp_ns not in self.capture_poses):
                        self.run_logger.record("nav33_discard_stale", {
                            "stamp_ns": result.stamp_ns,
                            "phase": self._nav33.phase,
                        })
                        continue
                    if os.getenv("VLN_MEM_V1", "off").strip().lower() in (
                            "on", "1", "true", "yes"):
                        info = self.vln.memory_session_info()
                        self.run_logger.record(
                            "memv1_recovery_response", info,
                        )
                        expected = getattr(
                            self, "_memv1_expected_connection", None
                        )
                        if (expected is None or not info["connected"] or
                                any(info[k] != expected[k] for k in (
                                    "session", "ws_generation", "revision"))):
                            self._nav33_fail("memv1_connection_changed")
                            break
                    self._nav33.accept_vlm()
                expected = getattr(self, "_memv2_expected_connection", None)
                if expected is not None:
                    info = self.vln.memory_session_info()
                    if (result.stamp_ns not in self.capture_poses or
                            any(info[k] != expected[k] for k in (
                                "session", "ws_generation", "revision"))):
                        self.run_logger.record("memv2_result_discarded", {
                            "stamp_ns": result.stamp_ns,
                        })
                        continue
                    self.run_logger.record("memv2_fresh_result", {
                        **info, "stamp_ns": result.stamp_ns,
                    })
                    self._memv2_expected_connection = None
                self.run_logger.record("vln_result", {
                    "stamp_ns": result.stamp_ns,
                    "capture_pose": self.capture_poses.get(result.stamp_ns),
                    "waypoints": result.waypoints,
                    "latency_ms": result.latency_ms,
                    "stop": result.stop,
                    "visible": result.visible,
                })
                self.waypoints = result.waypoints
                self.last_result = {
                    "latency_ms": result.latency_ms,
                    "visible": result.visible,
                    "stop": result.stop,
                    "apos_state": result.apos_state,
                    "opos_state": result.opos_state,
                    "apos_px": result.apos_px,
                    "opos_px": result.opos_px,
                }
                # Fresh VLM response ends navigation-recovery timeout.
                if (self._nav_recovery_deadline is not None and
                        result.stamp_ns in self.capture_poses):
                    self._nav_recovery_deadline = None
                    self.run_logger.record("nav_recovery_result", {
                        "stamp_ns": result.stamp_ns,
                    })
                # BEGIN MEM-VLN V1.1 STOP RECOVERY: one-shot verified fresh reply.
                _memv11_expected = getattr(self, "_memv11_stop_expected", None)
                if _memv11_expected is not None:
                    _memv11_info = self.vln.memory_session_info()
                    if (not _memv11_info.get("connected") or
                            any(_memv11_info.get(k) != _memv11_expected.get(k)
                                for k in ("session", "ws_generation", "revision"))):
                        self.run_logger.record("memv11_stop_connection_changed", {
                            "expected": _memv11_expected,
                            "actual": _memv11_info,
                        })
                        self.run_logger.finish("memv11_stop_connection_changed")
                        self.stop_vln()
                        break
                    if result.stamp_ns not in self.capture_poses:
                        self.run_logger.record("memv11_stop_discard_stale", {
                            "stamp_ns": result.stamp_ns,
                        })
                        continue
                    self.run_logger.record("memv11_stop_fresh_response", {
                        **_memv11_info,
                        "stamp_ns": result.stamp_ns,
                        "stop": result.stop,
                    })
                    self._memv11_stop_expected = None
                # END MEM-VLN V1.1 STOP RECOVERY
                # if result.stop is True:
                #     self._handle_model_stop()
                #     break
                # STOP_VERIFY_SHADOW_V1: observe next captured VLM result
                pending = getattr(self, "_sv1_shadow_pending", None)
                if pending is not None and (
                    result.stamp_ns in self.capture_poses
                    and result.stamp_ns > pending["stamp_ns"]
                ):
                    self.run_logger.record("stop_verify_v1_followup", {
                        "stop_stamp_ns": pending["stamp_ns"],
                        "new_stamp_ns": result.stamp_ns,
                        "stop_visible": pending["visible"],
                        "followup_visible": result.visible,
                        "followup_stop": result.stop,
                        "followup_opos_state": result.opos_state,
                        "followup_opos_px": result.opos_px,
                        "newer_capture_stamp": True,
                        "semantic_completion_certified": False,
                    })
                    self._sv1_shadow_pending = None
                if result.stop is True:
                    import math

                    # Stop 必须能够关联到真实采集帧
                    stop_capture = self.capture_poses.get(result.stamp_ns)

                    if stop_capture is None:
                        self.run_logger.record("stop_missing_capture", {
                            "stamp_ns": result.stamp_ns,
                        })
                        self.auto_command = (0.0, 0.0)
                        self.simulation.set_velocity(0.0, 0.0)
                        self.mpc.reset()
                        self.waypoints = ()
                        self.last_result = empty_vln_result()
                        continue

                    current_pose = self.simulation.snapshot()["pose"]

                    dx = current_pose["x"] - stop_capture[0]
                    dy = current_pose["y"] - stop_capture[1]

                    displacement = math.hypot(dx, dy)

                    yaw_diff = math.atan2(
                        math.sin(current_pose["yaw"] - stop_capture[2]),
                        math.cos(current_pose["yaw"] - stop_capture[2]),
                    )
                    yaw_diff_deg = abs(math.degrees(yaw_diff))

                    # Log STOP freshness before deciding whether to accept it.
                    self.run_logger.record("stop_freshness", {
                        "stamp_ns": result.stamp_ns,
                        "displacement_m": displacement,
                        "yaw_diff_deg": yaw_diff_deg,
                        "visible": result.visible,
                        "stale_candidate": (
                            displacement > 0.15 or yaw_diff_deg > 30.0
                        ),
                    })

                    # A STOP from an old camera pose cannot certify the current pose.
                    if displacement > 0.15 or yaw_diff_deg > 30.0:
                        self.run_logger.record("stop_stale_reobserve", {
                            "stamp_ns": result.stamp_ns,
                            "displacement_m": displacement,
                            "yaw_diff_deg": yaw_diff_deg,
                        })
                        self.auto_command = (0.0, 0.0)
                        self.simulation.set_velocity(0.0, 0.0)
                        self.mpc.reset()
                        self.waypoints = ()
                        self.last_result = empty_vln_result()
                        self.capture_poses.pop(result.stamp_ns, None)
                        continue

                    # STOP_VERIFY_SHADOW_V1: record unverified stop candidate
                    if os.getenv(
                        "VLN_STOP_VERIFY_SHADOW_V1", "off"
                    ).strip().lower() in ("on", "1", "true", "yes"):
                        self._sv1_shadow_pending = {
                            "stamp_ns": result.stamp_ns,
                            "visible": result.visible,
                        }
                        self.run_logger.record("stop_verify_v1_candidate", {
                            "stamp_ns": result.stamp_ns,
                            "visible": result.visible,
                            "opos_state": result.opos_state,
                            "opos_px": result.opos_px,
                            "displacement_m": displacement,
                            "yaw_diff_deg": yaw_diff_deg,
                            "stale_candidate": (
                                displacement > 0.15 or yaw_diff_deg > 30.0
                            ),
                            "semantic_completion_certified": False,
                            "mode": "shadow",
                        })
                    self._handle_model_stop()
                    break
                capture_pose = self.capture_poses.pop(result.stamp_ns, None)
                if capture_pose is not None and self._goal_retry_deadline is not None:
                    self._goal_retry_deadline = None
                    self.run_logger.record("reobserve_result", {
                        "stop": result.stop, "stamp_ns": result.stamp_ns
                    })
                if capture_pose is None:
                    self.mpc.reset()
                    self.mpc.error = "missing robot pose for VLN capture timestamp"
                    self.auto_command = (0.0, 0.0)
                    self.simulation.set_velocity(0.0, 0.0)
                    continue
                # self.mpc.set_body_path(result.waypoints, capture_pose)
                # 1. 获取VLM预测路径
                raw_waypoints = result.waypoints

                if self.local_planner is None:
                    safe_waypoints = raw_waypoints
                    planner_status = "disabled"
                else:
                    safe_waypoints = self.local_planner.plan(
                        raw_waypoints, capture_pose,
                        current_pose=self.simulation.snapshot()["pose"]
                    )
                    planner_status = self.local_planner.last_status

                self.run_logger.record("local_plan", {
                    "status": planner_status,
                    "capture_pose": capture_pose,
                    "raw_waypoints": raw_waypoints,
                    "safe_waypoints": safe_waypoints,
                    "goal_projected": getattr(
                        self.local_planner,
                        "last_goal_projected",
                        False,
                    ),
                    "goal_projection_reason": getattr(
                        self.local_planner, "last_goal_projection_reason", "none"
                    ),
                    "goal_projection_distance_m": getattr(
                        self.local_planner, "last_goal_projection_distance_m", 0.0
                    ),
                    "goal_original_xy": getattr(
                        self.local_planner, "last_goal_original_xy", None
                    ),
                    "goal_projected_xy": getattr(
                        self.local_planner, "last_goal_projected_xy", None
                    ),
                    "astar_nodes": getattr(
                        self.local_planner,
                        "last_nodes",
                        0,
                    ),
                    "astar_path_length_m": getattr(
                        self.local_planner,
                        "last_path_length_m",
                        0.0,
                    ),
                })

                if safe_waypoints is None:
                    self._memv2_record_failure(
                        planner_status, result.stamp_ns
                    )
                    self._planner_fail_streak += 1
                    self._direction_reject_streak = 0
                    self._path_reject_evidence.reset()
                    rejection = getattr(self.local_planner, "last_status", "unknown")
                    # BEGIN NAVIGATION RECOVERY V3.2 - opt-in fresh observation
                    if (self._nav_recovery_mode != "off" and rejection in (
                        "no_path", "goal_disconnected", "goal_outside_map",
                        "goal_blocked",
                    )):
                        self.run_logger.record("nav_unreachable_goal", {
                            "status": rejection,
                            "mode": self._nav_recovery_mode,
                            "attempts_used": self._nav_recovery_attempt,
                            "capture_pose": list(capture_pose),
                            "local_goal": list(raw_waypoints[-1]),
                        })
                        if self._nav_recovery_mode == "reobserve":
                            if self._nav33 is not None:
                                self.safety_stagnation.reset()
                                self._nav33_begin(rejection)
                                break
                            # Never reuse stale MPC commands while VLM re-observes.
                            self.mpc.reset()
                            self.auto_command = (0.0, 0.0)
                            self.simulation.set_velocity(0.0, 0.0)
                            self.waypoints = ()
                            self.capture_poses.clear()
                            if self._nav_recovery_attempt >= self._nav_recovery_limit:
                                self.run_logger.record("nav_recovery_exhausted", {
                                    "status": rejection,
                                    "attempts": self._nav_recovery_attempt,
                                })
                                self.run_logger.finish("nav_recovery_exhausted")
                                self.stop_vln()
                                break
                            if not self._goal_active_instruction:
                                self.run_logger.finish("nav_recovery_no_instruction")
                                self.stop_vln()
                                break
                            self._nav_recovery_attempt += 1
                            self._planner_fail_streak = 0
                            self._direction_reject_streak = 0
                            self._goal_retry_deadline = None
                            self.last_result = empty_vln_result()
                            if self.path_guard is not None:
                                self.path_guard.reset()
                                if self.path_guard_safe is not None:
                                    self.path_guard_safe.reset()
                            try:
                                self.vln.start(self._goal_active_instruction)
                            except ValueError as exc:
                                self.run_logger.record("nav_recovery_error", {
                                    "error": str(exc),
                                })
                                self.run_logger.finish("nav_recovery_error")
                                self.stop_vln()
                                break
                            self._nav_recovery_deadline = (
                                time.monotonic() + self._nav_recovery_timeout_s
                            )
                            self.run_logger.record("nav_recovery_start", {
                                "attempt": self._nav_recovery_attempt,
                                "status": rejection,
                                "mode": "fresh_vlm_session_no_oracle_goal",
                            })
                            # Exit current result batch; old predictions are stale.
                            break
                    # END NAVIGATION RECOVERY V3.2
                    # Fail safe: never execute a stale MPC command after planning failure.
                    self.mpc.reset()
                    self.auto_command = (0.0, 0.0)
                    self.simulation.set_velocity(0.0, 0.0)
                    self.run_logger.record("planner_reject", {
                        "status": rejection,
                        "fail_streak": self._planner_fail_streak,
                    })
                    if self._planner_fail_streak >= self._planner_fail_limit:
                        self.run_logger.record("planner_stalled", {
                            "status": rejection,
                            "fail_count": self._planner_fail_streak,
                        })
                        self.run_logger.finish("planner_stalled")
                        self.stop_vln()
                        break
                    if self._memv2_continue_after_failure():
                        break
                    continue

                self._planner_fail_streak = 0
                if self.path_guard is not None:
                    current_pose = self.simulation.snapshot()['pose']
                    # V3.1: use raw VLN intent to decide whether to HOLD.
                    # A* heading changes are diagnostic, not an intent veto.
                    # BEGIN PATH GUARD V3.4: opt-in, no commit until both checks.
                    _v34_enabled = os.environ.get(
                        "VLN_PATH_GUARD_V34", "off"
                    ).strip().lower() in ("on", "1", "true", "yes")
                    if _v34_enabled:
                        if self.path_guard.mode != "hold":
                            raise RuntimeError(
                                "VLN_PATH_GUARD_V34 requires VLN_PATH_CONSISTENCY=hold"
                            )
                        # Both evaluations MUST be dry-run: otherwise the last
                        # accepted heading is mutated before the veto is known.
                        safe_decision = self.path_guard_safe.assess(
                            safe_waypoints, capture_pose, current_pose,
                            commit=False
                        )
                        decision = self.path_guard.assess(
                            raw_waypoints, capture_pose, current_pose,
                            commit=False
                        )
                        # Conservative experiment only: near-limit RAW turn AND
                        # safe A* diagnostic reversal. Safe A* alone cannot veto.
                        _v34_near = decision.accept and (
                            (decision.initial_change_deg is not None and
                             decision.initial_change_deg >= 110.0)
                            or
                            (decision.previous_change_deg is not None and
                             decision.previous_change_deg >= 95.0)
                        )
                        _v34_conflict = (
                            _v34_near and safe_decision.reason in (
                                "initial_direction_reversal",
                                "abrupt_direction_reversal",
                            )
                        )
                        if _v34_conflict:
                            self.run_logger.record("path_guard_v34_hold", {
                                "raw_heading_deg": decision.heading_deg,
                                "raw_initial_change_deg": decision.initial_change_deg,
                                "raw_previous_change_deg": decision.previous_change_deg,
                                "safe_heading_deg": safe_decision.heading_deg,
                                "safe_reason": safe_decision.reason,
                                "safe_previous_change_deg": safe_decision.previous_change_deg,
                                "planner_status": planner_status,
                            })
                            # This feeds the EXISTING rejection/evidence/HOLD
                            # logic, including fail-stop and watchdog, below.
                            from dataclasses import replace as _v34_replace
                            decision = _v34_replace(
                                decision, accept=False,
                                reason="v34_direction_conflict"
                            )
                        if decision.accept:
                            # Only now is it safe to update BOTH references.
                            self.path_guard_safe.commit_decision(safe_decision)
                            self.path_guard.commit_decision(decision)
                    else:
                        # OFF preserves V3.1 assessment order and side effects.
                        safe_decision = self.path_guard_safe.assess(
                            safe_waypoints, capture_pose, current_pose
                        )
                        decision = self.path_guard.assess(
                            raw_waypoints, capture_pose, current_pose
                        )
                    # END PATH GUARD V3.4
                    self.run_logger.record('path_consistency', {
                        'accepted': decision.accept,
                        'reason': decision.reason,
                        'heading_deg': decision.heading_deg,
                        'initial_change_deg': decision.initial_change_deg,
                        'previous_change_deg': decision.previous_change_deg,
                        'cross_track_m': decision.cross_track_m,
                        'source': 'raw_vlm',
                        "v35_shadow_enabled": os.getenv(
                            "VLN_PATH_GUARD_V35_SHADOW", "off"
                        ).strip().lower() in ("on", "1", "true", "yes"),
                        
                        "v35_shadow_candidate": (
                            os.getenv(
                                "VLN_PATH_GUARD_V35_SHADOW", "off"
                            ).strip().lower() in ("on", "1", "true", "yes")
                            and not decision.accept
                            and decision.reason in (
                                "initial_direction_reversal",
                                "abrupt_direction_reversal",
                            )
                            and getattr(self.local_planner, 'last_status', None) == "astar_detour"
                            and self.path_guard_safe._last_direction is not None
                            and safe_decision.heading_deg is not None
                            and safe_decision.reason in (
                                "consistent",
                                "initial_direction_reversal",
                            )
                            and safe_decision.previous_change_deg is not None
                            and safe_decision.previous_change_deg <= 30.0
                            and safe_decision.cross_track_m is not None
                            and safe_decision.cross_track_m
                                <= self.path_guard_safe.max_cross_track_m
                        ),
                        'safe_heading_deg': safe_decision.heading_deg,
                        'safe_reason': safe_decision.reason,
                        'safe_previous_change_deg': safe_decision.previous_change_deg,
                        'planner_status': getattr(self.local_planner, 'last_status', None),
                    })
                    if not decision.accept:
                        evidence = None
                        if self._path_evidence_enabled:
                            evidence = self._path_reject_evidence.record(
                                capture_pose, raw_waypoints, time.monotonic()
                            )
                            self._direction_reject_streak = evidence.distinct_count
                            self.run_logger.record("path_rejection_evidence", {
                                "signature": evidence.signature,
                                "is_new": evidence.is_new,
                                "distinct_count": evidence.distinct_count,
                                "total_rejects": evidence.total_rejects,
                                "elapsed_s": round(evidence.elapsed_s, 3),
                                "reason": decision.reason,
                            })
                        else:
                            self._direction_reject_streak += 1
                        self.mpc.reset()
                        self.auto_command = (0.0, 0.0)
                        self.simulation.set_velocity(0.0, 0.0)
                        if evidence is not None and evidence.timed_out:
                            self.run_logger.record("path_reject_stalled", {
                                "reason": decision.reason,
                                "total_rejects": evidence.total_rejects,
                                "distinct_count": evidence.distinct_count,
                                "elapsed_s": round(evidence.elapsed_s, 3),
                            })
                            self.run_logger.finish("path_reject_stalled")
                            self.stop_vln()
                            break
                        if self._direction_reject_streak >= self._direction_reject_limit:
                            self.run_logger.record('path_inconsistent', {
                                'reason': decision.reason,
                                'reject_count': self._direction_reject_streak,
                            })
                            self.run_logger.finish('path_inconsistent')
                            self.stop_vln()
                            break
                        continue
                self._direction_reject_streak = 0
                self._path_reject_evidence.reset()
                self.mpc.set_body_path(
                    safe_waypoints,
                    capture_pose,
                )
                memory = getattr(self, "_memv2_memory", None)
                if memory is not None:
                    memory.record_safe_path()
                self.auto_command = self.mpc.command

            if (self._goal_retry_deadline is not None
                    and time.monotonic() >= self._goal_retry_deadline):
                self.run_logger.record("reobserve_timeout", {"timeout_s": 8.0})
                self.run_logger.finish("reobserve_timeout")
                self.stop_vln()
            # BEGIN GOAL ARRIVAL V1: fixed-goal assisted experiment ONLY
            if self.auto_owner is not None and self.goal_arrival_monitor is not None:
                arrival_snapshot = self.simulation.snapshot()
                try:
                    arrival_events = self.goal_arrival_monitor.update(
                        arrival_snapshot["pose"], arrival_snapshot["sim_time"]
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    self.run_logger.record("goal_arrival_error", {"error": str(exc)})
                    arrival_events = []  # Fail closed: never stop on invalid input.
                for arrival in arrival_events:
                    self.run_logger.record("goal_arrival_" + arrival.kind, {
                        **arrival.payload(),
                        "goal_xy": list(self.goal_arrival_monitor.goal_xy),
                        "tolerance_m": self.goal_arrival_monitor.tolerance_m,
                        "mode": self.goal_arrival_monitor.mode,
                    })
                    if (arrival.kind == "confirmed"
                            and self.goal_arrival_monitor.mode == "stop"):
                        # This is an oracle-assisted STOP, not a VLM stop.
                        self.auto_command = (0.0, 0.0)
                        self.simulation.set_velocity(0.0, 0.0)
                        self.mpc.reset()
                        self.run_logger.finish("oracle_goal_arrival_candidate")
                        self.stop_vln()
                        break
            # END GOAL ARRIVAL V1
            if (self._nav_recovery_deadline is not None and
                    time.monotonic() >= self._nav_recovery_deadline):
                self._nav_recovery_deadline = None
                self.mpc.reset()
                self.auto_command = (0.0, 0.0)
                self.simulation.set_velocity(0.0, 0.0)
                self.run_logger.record("nav_recovery_timeout", {
                    "timeout_s": self._nav_recovery_timeout_s,
                })
                self.run_logger.finish("nav_recovery_timeout")
                self.stop_vln()
            if self._nav33 is not None and self._nav33.active:
                self._nav33_step()
            solved_command = self.mpc.poll()
            if (solved_command is not None and not (
                    self._nav33 is not None and self._nav33.active)):
                self.auto_command = solved_command
                if self.auto_owner is not None:
                    self._send_safe_auto_command()

            now_s = time.monotonic()
            if self.auto_owner is not None and now_s >= next_control_s:
                simulation = self.simulation.snapshot()
                pose = simulation["pose"]
                self.mpc.submit((pose["x"], pose["y"], pose["yaw"]))
                self._send_safe_auto_command()
                self.run_logger.record("control_step", {
                    "sim_time": simulation["sim_time"],
                    "pose": pose,
                    "velocity": simulation["velocity"],
                    "command": list(self.auto_command),
                    "mpc_reference": self.mpc.reference.tolist(),
                    "mpc_prediction": self.mpc.prediction.tolist(),
                    "mpc_solve_ms": self.mpc.solve_ms,
                    "mpc_error": self.mpc.error,
                })
                while next_control_s <= now_s:
                    next_control_s += control_period_s
            elif self.auto_owner is None:
                next_control_s = now_s
            if self.runtime_signature() != self._last_runtime_signature:
                await self.broadcast()
            await asyncio.sleep(0.01)
