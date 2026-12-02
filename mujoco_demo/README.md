# LightNav-0 Safety Speed Fallback V1

Scope: only the blocked-command branch of `vln_mujoco/server.py` method `_send_safe_auto_command`. Does **not** modify Grid A*, Path Guard, Goal Arrival, Safety Monitor, MPC solver, collision margin, or manual-control commands.

## Install

Run **inside** `~/xyj/LightNav-0/mujoco_demo` after unzipping package:

```bash
python scripts/install_safety_speed_fallback_v1.py --check > /tmp/safety_fallback_v1.diff
tail -n 3 /tmp/safety_fallback_v1.diff
python scripts/install_safety_speed_fallback_v1.py --apply
uv run python -m py_compile vln_mujoco/server.py
uv run python scripts/test_safety_speed_fallback_v1.py
uv run --extra dev pytest -q
```

If the installer prints `[PATCH ABORTED]`, don't force installation: inspect changes. Installer makes `vln_mujoco/server.py.before_speed_fallback_v1.bak` first. It refuses to overwrite an existing backup.

## Behavior

Feature toggle `VLN_SAFETY_SPEED_FALLBACK=on`; default `off` (unchanged behavior).

- Original auto-command safe: execute it unchanged.
- If the *full combined* Safety Monitor rejects with `predicted_clearance_risk_braking` or `predicted_clearance_risk_command_hold`, try scaling both v and w by 0.8, 0.6, 0.4, 0.25, 0.125, **in order**. Test each proposed command with the same full Safety Monitor. Execute the first accepted candidate and log `safety_speed_fallback`.
- If all fail, or the rejection has another reason, preserve original fail-closed behavior: zero command, reset MPC, log `safety_hold`, do not advance control.
- Manual `twist` messages unchanged; feature is limited to autonomous commands.

**WARNING:** The guard uses predicted clearance and is not a hardware safety certification. Rescaling changes closed-loop robot response; test in MuJoCo and evaluate geometry clearances before deployment elsewhere.

## Batch comparison

First stop old 8088 server, keep model 8050 running. Use the existing batch runner with same scenario and `hold` Path Guard:

```bash
export VLN_GOAL_ARRIVAL_MODE=observe
export VLN_SAFETY_SPEED_FALLBACK=off
uv run python scripts/batch_eval_vln.py --groups hold --runs 1

export VLN_SAFETY_SPEED_FALLBACK=on
uv run python scripts/batch_eval_vln.py --groups hold --runs 1
```

Because model outputs / timing may be stochastic, this is a functional test, not a tightly controlled matched-seed ablation. For evaluation, inspect latest logs:

```bash
LOG=$(ls -t experiments/logs/baseline_*.jsonl | head -1)
uv run python scripts/summarize_safety_fallback_v1.py "$LOG"
VLN_TEST_OBSTACLE='8.423,13.038,0.15' uv run python scripts/evaluate_clearance.py "$LOG"
```

Goal Arrival `observe` logs only; it does not terminate trials. Do not set Goal Arrival `stop` in these isolation tests.

## Restore

Stop running 8088 before restoring:

```bash
cp vln_mujoco/server.py.before_speed_fallback_v1.bak vln_mujoco/server.py
uv run python -m py_compile vln_mujoco/server.py
```

Note this restoration reverts *all* changes made to `server.py` after this backup was created, not just this feature.
