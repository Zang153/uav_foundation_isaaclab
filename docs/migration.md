# Migration design: mjlab → Isaac Lab

This document records the design decisions for porting `uav_foundation_mjlab` to a native Isaac Sim 5.x + Isaac Lab 2.x stack. The goal is to validate whether Isaac Lab's PhysX-GPU backend, combined with high `num_envs`, materially accelerates the three-stage RAPTOR-style pipeline.

## Stage decomposition

| Stage | mjlab | Isaac Lab port |
|---|---|---|
| 1: airframe generation | sample → MJCF (`airframes/xml.py`) | sample → native USD (`airframes/usd.py`) |
| 2: per-airframe SAC teacher | `uav_foundation_mjlab_perf` formal-fast: `envs_per_teacher=128`, `updates_per_step=128`, 1M env steps | Isaac Lab `ManagerBasedRLEnv`, default `num_envs=128`, auto `updates_per_step=num_envs`, PhysX-GPU |
| 3: recurrent student distillation | `num_envs=1` rollout, env recreated every epoch | `num_envs=64+`, env reused across epochs |

## What is reused as-is

- `airframes/sampling.py` — pure numpy parameter sampling, copied verbatim.
- `rl/sac.py`, `rl/replay_buffer.py`, `rl/action_mapping.py` — backend-agnostic torch, copied verbatim.
- `envs/task.py` (reward/termination/Langevin) — copied verbatim.
- `distill/dataset.py`, `distill/student_policy.py`, `distill/checkpoint.py`, `distill/config.py` — copied verbatim.
- `distill/observations.py`, `distill/rollout.py` — same logic; `observations.py` uses `root_pos_w` instead of `root_link_pos_w` (Isaac Lab `RigidObjectData` exposes the former).

## What was rewritten

### Stage 1: native USD generator

`airframes/usd.py` produces a USD stage per airframe with:

- `/World/uav` Xform with `UsdPhysics.RigidBodyAPI`, `UsdPhysics.MassAPI` (mass + diagonal inertia + COM).
- Optional `PhysxSchema.PhysxRigidBodyAPI` (only when running inside Isaac Sim — `usd-core` does not ship `PhysxSchema`).
- Body / arm / prop visual cylinders.
- Four motor `Xform` markers at the rotor positions.
- The full `AirframeSample` record JSON-encoded under customData (`uav_foundation:airframe_sample_json`) so `AirframeSpec.from_usd` can rebuild the spec without re-sampling.

USD customData rejects nested lists, so the JSON-string container is the simplest robust serialization.

### Stage 2: Isaac Lab teacher env

The mjlab `tasks/teacher/env.py` was 441 lines tightly coupled to mjlab APIs. It is replaced by:

- `envs/teacher/actions.py` — `TeacherRotorDynamicsAction` extends `isaaclab.managers.ActionTerm`. Same torch-side first-order motor model + thrust curve as mjlab; outputs body-frame force/torque applied via `permanent_wrench_composer.set_forces_and_torques` (falls back to deprecated `set_external_force_and_torque` if needed).
- `envs/teacher/mdp.py` — `TeacherReferenceCommand` (perf-aligned recovery/tracking mix with second-order Langevin tracking) plus `teacher_observation_vector`, `teacher_reward`, `teacher_terminated`. All torch ops, no Isaac-specific math.
- `envs/teacher/env_cfg.py` — `build_teacher_env_cfg(spec, num_envs, device)` returns a fully resolved `ManagerBasedRLEnvCfg` with `RigidObjectCfg` + `UsdFileCfg` spawning the airframe USD.

Key API mappings:

| mjlab | Isaac Lab |
|---|---|
| `EntityCfg` + mjlab `Articulation` | `RigidObjectCfg` + `RigidObject` |
| `_entity.write_external_wrench_to_sim(force_w, torque_w)` | `asset.permanent_wrench_composer.set_forces_and_torques(forces, torques, is_global=False)` |
| `robot.data.root_link_pos_w` etc. | `robot.data.root_pos_w`, `root_quat_w`, `root_lin_vel_w`, `root_ang_vel_b` |
| `MujocoCfg` / mujoco-warp solver | `SimulationCfg(dt, device)` / PhysX-GPU |

Both `ActionTermCfg.class_type` and `CommandTermCfg.class_type` are dataclass fields in Isaac Lab 2.3 (not properties), so the cfg builders pass them explicitly.

### Stage 3: distill rollout + trainer

- `rollout.py` mirrors the mjlab port but supports any `num_envs` (mjlab hard-coded `num_envs == 1`).
- `trainer.py` — env is **created once per teacher and reused across epochs**. mjlab created/closed env every epoch (8000+ cycles). Isaac Sim's startup cost makes that unaffordable, so reuse is mandatory; happily this is the natural pattern.
- `teacher_bank.py` rebuilt around the Isaac Lab checkpoint format (`actor`, `critic1`, `critic2`, `log_alpha`). Loads `best.pt` per teacher dir by default and falls back to `final.pt` with a warning when no best checkpoint exists; resolves USD via `usd_path.txt` (written by `train_teacher` CLI) or via the manifest produced by `generate_airframes`.

## Known caveats

1. **PhysX vs MuJoCo numerics**. PhysX solver and MuJoCo integrators differ; reward/termination thresholds calibrated for MuJoCo may need re-tuning. The UAV does not contact the ground, so contact-handling differences are minimal, but rotational dynamics under high angular velocities can diverge.
2. **`physics_dt = 1/1000`** is unusually small for PhysX; default is 1/60. Stage 2 default uses `dt=1e-3`, `decimation=10` → control rate 100 Hz to match mjlab. PhysX may want fewer solver iterations to keep this fast.
3. **Single-airframe per scene**. PhysX clones the same articulation N times, so each `train_teacher` run trains *one* airframe. Multi-airframe parallelism would need multi-process or multi-stage; this is identical to the mjlab limit.
4. **Isaac Sim startup cost**. ~25–40 s per process. The Stage-2 `train_teacher` and Stage-3 `train_student` CLIs amortize this over the full run; never restart per teacher.

## Benchmark methodology (Stage-2 acceleration verification)

To answer "does Isaac Lab actually accelerate this," `scripts/benchmark_1m_steps.py` measures wall-time to drive 1M `env_steps` for each of `num_envs ∈ {1, 64, 512, 1024, 4096}`, on the same airframe USD as a frozen reference. SAC updates are skipped to isolate simulator throughput (mjlab's bottleneck). A `--with-updates` run measures the realistic training step rate.

The simulator-only benchmark may still sweep `num_envs=4096`, but teacher training should not confuse simulator throughput with SAC update density. The current training default follows the perf formal-fast density: one SAC update per collected transition (`updates_per_step=num_envs` when not explicitly overridden). With `num_envs=128`, 1M env steps means roughly 1M optimizer updates after warmup, not a few hundred.

Pending: actual benchmark numbers; the user is currently running another training, so we'll run this once the GPU is free.

## Layout

```
src/uav_foundation_isaaclab/
├── airframes/
│   ├── sampling.py        # pure numpy
│   ├── usd.py             # native USD writer (pxr / usd-core)
│   └── spec.py            # AirframeSpec.from_usd
├── envs/
│   ├── task.py            # reward / term / Langevin (backend-agnostic)
│   └── teacher/
│       ├── actions.py     # custom ActionTerm (rotor dynamics + wrench injection)
│       ├── mdp.py         # observation / reward / termination / command
│       └── env_cfg.py     # build_teacher_env_cfg
├── rl/                    # SAC + replay + action_mapping (verbatim)
├── distill/               # dataset / policy / rollout / trainer / checkpoint
├── training/teacher.py    # train loop
└── cli/
    ├── generate_airframes.py
    ├── train_teacher.py
    └── train_student.py
scripts/
└── benchmark_1m_steps.py
tests/
└── test_airframes.py
```
