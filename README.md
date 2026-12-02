# MEMVLN: Memory-Augmented Vision-Language Navigation

![Python](https://img.shields.io/badge/Python-3.11-3776AB) ![Qwen3-VL](https://img.shields.io/badge/VLM-Qwen3--VL-8A2BE2) ![Grid A*](https://img.shields.io/badge/Planner-Grid%20A%2A-2E8B57) ![MPC](https://img.shields.io/badge/Control-MPC-0078D4) ![MEM](https://img.shields.io/badge/Memory-MEM-DA70D6) ![MuJoCo](https://img.shields.io/badge/Simulation-MuJoCo-FF6F00) ![License](https://img.shields.io/badge/Code-Apache--2.0-blue)

**Qwen3-VL + RVQ + Grid A* + MPC + MEM** for a closed-loop wooden-table navigation demo in MuJoCo. MEMVLN is an engineering extension of [LightNav-0](https://github.com/lightorigins/LightNav-0); the upstream model, RVQ decoder, and visual Session are credited below. Model weights are downloaded separately.

## Navigation Demo

| Robot camera: final wooden-table view | Third-person view |
| :---: | :---: |
| <img src="assets/final_robot.jpg" alt="Final robot camera view in front of the wooden table" width="380"> | <img src="assets/final_third_person.jpg" alt="Final third-person view of the robot by the wooden table" width="380"> |

Instruction: **“Move to the wooden table and stop in front of it.”** The final view passed qualitative review. [Memory-recovery frame](assets/memory_recovery_robot.jpg) · [event log](results/integration_t1.jsonl) · [trajectory](results/trajectory_clearance.csv).

## Key Contributions

- **Hierarchical navigation:** language-conditioned local trajectories are checked and corrected by Grid A* before MPC tracks them; an execution-level grid safety monitor checks commands.
- **Two-layer MEM:** short-term RGB history remains in the LightNav-0 Session; a bounded, rule-based task-language summary retains the original goal, confirmed safe-path progress, planner failures, and recovery attempts.
- **Failure-feedback replanning:** a real planner rejection updates the prompt and triggers fresh inference in the **same visual Session**, without inventing unobserved task progress.
- **Asynchronous validity:** prompt revisions discard stale model results; pose-based STOP freshness checks reject outdated STOPs and request a new observation.

## System Architecture

```mermaid
flowchart LR
    RGB["RGB observation + instruction"] --> VLM["Qwen3-VL"]
    VLM --> RVQ["RVQ decode: local path / STOP"]
    RVQ -- "path" --> ASTAR["Grid A* correction"]
    ASTAR -- "safe path" --> MPC["Original MPC tracking"]
    MPC --> SAFETY["Grid Safety Monitor"]
    SAFETY --> SIM["MuJoCo val_2"]
    SIM -- "new camera frame" --> RGB
    RVQ -- "STOP" --> FRESH["STOP freshness check"]
    FRESH -- "fresh: stop command" --> SIM
    FRESH -- "stale: reobserve" --> RGB
    subgraph MEM["MEM: two-layer memory"]
        SHORT["Short-term visual history / same Session"]
        LONG["Bounded task-language summary"]
    end
    RGB --> SHORT
    SHORT --> VLM
    ASTAR -- "planning failure" --> LONG
    LONG -- "revised prompt / same Session" --> VLM
```

## Core Modules

| Module | Actual role |
| --- | --- |
| **Qwen3-VL + RVQ** | Upstream LightNav-0 HF/CUDA inference uses visual history and the instruction to generate action tokens; RVQ decodes waypoints. STOP and target visibility are distinct signals. |
| **Grid A*** | Checks predicted geometry against the `val_2` grid map and supplies a feasible detour when available. The wooden table remains the semantic language target. |
| **MPC + safety** | Original CasADi/Ipopt MPC tracks the corrected path. A separate predictive `grid_stop` monitor checks commands before execution; **grid obstacles are not generic constraints inside this MPC**. |
| **MEM** | Short-term frames stay in the WebSocket Session. `NavigationFailureMemory` forms a rule-based task summary of at most 500 characters and at most two recovery attempts. Prompt updates preserve the Session and reject old revisions; memory is neither trained nor persistent across tasks. |

## Experimental Results

One representative frozen T1 run; counts are event/trajectory measurements, **not** statistical success rates.

| Measure | Observed value |
| --- | ---: |
| Qwen3-VL / RVQ outputs | 34 |
| Local plans | 27 |
| Grid A* path corrections (`astar_detour`) | **19** |
| MEM feedback prompt updates | **2** |
| Stale STOPs rejected | **6** |
| MPC solve time, logged median | **24.1 ms** |
| Collision detections / trajectory samples | **0 / 545** |
| Minimum recorded clearance | **0.3757 m** |
| Wooden-table navigation | Qualitative review passed |

**Failure-feedback example:** `goal_outside_map` → MEM records the failure → revised task prompt enters the same visual Session (revision 1) → the next decoded local endpoint changes from approximately `(1.410, 0.089)` to `(0.670, -0.001)` m → the next plan is `original_safe` and reaches an MPC reference. A second revision also produced a changed path and `original_safe` plan. The camera view changed too, so this trace demonstrates feedback and recovery, **not** the independent causal benefit of MEM. [Summary](results/summary.json) · [JSONL](results/integration_t1.jsonl) · [CSV](results/trajectory_clearance.csv).

## Quick Start

Requires Linux, Python 3.11, a CUDA-capable GPU, MuJoCo/EGL support, and acceptance of the checkpoint's terms. The two editable installs match the root and Demo `pyproject.toml` files; the Hugging Face CLI is a separate download tool. No weights or Python environments are included.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip install -e ./mujoco_demo
python -m pip install huggingface_hub  # provides the `hf` CLI if needed
hf auth login                          # only if the checkpoint requires login
bash scripts/download_model.sh
```

After downloading, start the validated HF backend and MuJoCo Demo in **two terminals**, each with the same environment activated:

```bash
# Terminal 1
source .venv/bin/activate
bash scripts/start_vln.sh
```

```bash
# Terminal 2
source .venv/bin/activate
bash scripts/start_demo.sh
```

The viewer is at `http://127.0.0.1:8088`; use its Reset/navigation controls with the instruction above. The scripts enable Grid A*, original MPC, pure-grid safety monitoring, and MEM-V1/V2. They use repository-relative resources. The source snapshot is frozen; the extracted repository has not had a separate end-to-end run.

## Code Structure

| Read | Main entry points |
| --- | --- |
| Qwen3-VL / Session | [`VlnClient._connection()`](mujoco_demo/vln_mujoco/vln_client.py) → [`make_handler()`](src/lightnav/serving/ws_server.py) → [`BatchedTrackingService._infer_batch()`](src/lightnav/serving/tracking_service.py) → [`VLNInferenceEngine.generate_from_frames()`](src/lightnav/inference/engine.py) |
| RVQ | [`TrackingAgent.decode_waypoints()`](src/lightnav/tracking.py) → [`RVQBundle.decode_waypoints()`](src/lightnav/traj_vocab.py); [`decode_prediction_signals()`](src/lightnav/serving/protocol.py) |
| Grid A* | [`VlnMujocoServer.update_loop()`](mujoco_demo/vln_mujoco/server.py) → [`make_local_planner()`](mujoco_demo/vln_mujoco/local_planner.py) → [`GridAStarPlanner.plan()`](mujoco_demo/vln_mujoco/grid_astar_planner.py) |
| MPC / safety | [`MpcTracker` / `MPCController`](mujoco_demo/vln_mujoco/mpc.py) → [`GridSafetyMonitor.check()`](mujoco_demo/vln_mujoco/grid_safety_monitor.py) → [`make_safety_monitor()`](mujoco_demo/vln_mujoco/safety_monitor.py) |
| MEM | [`NavigationFailureMemory`](mujoco_demo/vln_mujoco/nav_failure_memory_v2.py) → [`VlnMujocoServer._memv2_continue_after_failure()`](mujoco_demo/vln_mujoco/server.py) → [`VlnClient.continue_session()`](mujoco_demo/vln_mujoco/vln_client.py) |

## Limitations

The extracted repository has **not** passed an independent end-to-end run; results are from the frozen source workspace. The wooden-table stop received qualitative, not strict quantitative semantic, acceptance. No multi-scene success rate or generalization claim is made, and one trace cannot isolate MEM's performance effect. The model's final `visible=false` is a visibility signal, not a human semantic verdict; map-boundary targets can still be rejected. Model weights, datasets, and training assets are not redistributed.

## Acknowledgements & License

MEMVLN derives from **[LightNav-0](https://github.com/lightorigins/LightNav-0)** by the Light Origins Team (base commit `8181ee8810266b0080a14403f9fb09ac11ef275c` plus the frozen navigation working tree). Its original [Apache-2.0 code license](LICENSE) and copyright notices are retained. Bundled MolmoSpaces/Ai2 `val_2` scene assets require **CC BY 4.0** attribution; see [third-party notices](THIRD_PARTY_NOTICES.md) and the [asset manifest](mujoco_demo/vln_mujoco/assets/manifest.json). The [LightNav-0 checkpoint](https://huggingface.co/LightOriginsHQ/LightNav-0) is obtained separately under its own terms.
