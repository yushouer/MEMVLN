# MEMVLN: Memory-Augmented Vision-Language Navigation

An engineering extension of [LightNav-0](https://github.com/lightorigins/LightNav-0) that connects Qwen3-VL and RVQ action decoding to grid A* path correction, MPC tracking, a grid safety monitor, and lightweight failure memory in MuJoCo. The original model, RVQ decoder and visual Session come from LightNav-0; this repository packages and adapts the navigation loop. The checkpoint is downloaded separately.

```mermaid
flowchart LR
    A[RGB + instruction] --> B[Qwen3-VL + visual Session]
    B --> C[RVQ waypoints / STOP]
    C --> D[Grid A* correction]
    D --> E[Original MPC tracking]
    E --> F[Grid Safety Monitor]
    F --> G[MuJoCo val_2]
    D -- planning failure --> H[Task memory summary]
    H -- revised prompt, same Session --> B
```

## Modules

- **Qwen3-VL + RVQ:** The existing LightNav-0 service uses recent RGB frames and the task instruction to predict action tokens; RVQ decodes local waypoints. STOP and target visibility are separate model signals.
- **Grid A*:** Checks predicted geometry against the `val_2` occupancy/clearance map and supplies a feasible detour when possible. The target remains the language-described wooden table, not a hard-coded geometry goal.
- **MPC + safety:** The original CasADi/Ipopt MPC tracks the corrected path. A separate predictive `grid_stop` monitor checks commands before execution. This is **not** a general grid obstacle constraint inside MPC.
- **MEM:** Short-term visual memory stays in the LightNav-0 WebSocket Session. A bounded rule-based task summary keeps the original goal, confirmed safe paths, planner failures, and recovery attempts (at most two); prompt revisions keep visual history and discard stale inference. The revised language enters the next model input. This is not a trained memory network or cross-task persistent store.

## Setup and run

Linux, Python 3.11, a CUDA-capable GPU, MuJoCo/EGL support and the upstream model license acceptance are required. Dependencies and weights are not included. From the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip install -e ./mujoco_demo
```

Fetch the checkpoint with the [official Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) after reviewing its terms:

```bash
hf auth login                 # only if the model requires your account
bash scripts/download_model.sh
```

In terminal 1 (`source .venv/bin/activate`):

```bash
bash scripts/start_vln.sh
```

In terminal 2 (same environment):

```bash
bash scripts/start_demo.sh
```

The viewer listens on `http://127.0.0.1:8088`. Use its Reset/navigation controls with: **Move to the wooden table and stop in front of it.** Scripts select the validated HF backend, grid A*, original MPC, pure-grid safety monitoring and MEM-V1/V2. They use repository-relative resources and do not download weights at startup.

## Representative single-run evidence

![Final robot view of wooden table](assets/final_robot.jpg)

The frozen four-module T1 run produced 34 model/RVQ outputs, 27 local plans, 19 A* detours, two memory feedback replans and six rejected stale STOPs. Median MPC solve time was 24.1 ms; 545 logged trajectory samples had no detected collision, with minimum clearance 0.3757 m. The wooden-table stop passed qualitative review. These numbers are from **one representative run**; they are not a statistical success rate, generalization result, or proof of an independent MEM performance gain.

- [Third-person final view](assets/final_third_person.jpg) · [memory recovery view](assets/memory_recovery_robot.jpg)
- [Summary](results/summary.json) · [trajectory and clearance CSV](results/trajectory_clearance.csv) · [event JSONL](results/integration_t1.jsonl)

## Code entry points

1. Model/session: `src/lightnav/serving/ws_server.py` → `tracking_service.py` → `src/lightnav/inference/engine.py`.
2. RVQ: `src/lightnav/tracking.py:TrackingAgent.decode_waypoints` → `src/lightnav/traj_vocab.py:RVQBundle.decode_waypoints`; signals in `src/lightnav/serving/protocol.py`.
3. Planning: `mujoco_demo/vln_mujoco/server.py:VlnMujocoServer.update_loop` → `local_planner.py` → `grid_astar_planner.py:GridAStarPlanner.plan`.
4. Control/safety: `mpc.py:MpcTracker` / `MPCController` → `grid_safety_monitor.py:GridSafetyMonitor.check`.
5. Memory: `nav_failure_memory_v2.py:NavigationFailureMemory` → `server.py:_memv2_continue_after_failure` → `vln_client.py:VlnClient.continue_session`.

## Scope, limitations and attribution

The packaged repository has **not** yet received an independent end-to-end run after extraction. The T1 evidence comes from the frozen source workspace. Semantic completion was qualitatively reviewed, without strict quantitative semantic evaluation. `visible=false` at the final model output is a model signal, not the human judgement; map-boundary targets can still be rejected. The model weights, datasets and training pipeline are not published here.

This project derives from LightNav-0 (source commit `8181ee8810266b0080a14403f9fb09ac11ef275c` plus the frozen working tree). Its original Apache-2.0 license is retained. The bundled MolmoSpaces/Ai2 `val_2` scene assets require CC BY 4.0 attribution. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [LICENSE](LICENSE), and the asset [manifest](mujoco_demo/vln_mujoco/assets/manifest.json).
