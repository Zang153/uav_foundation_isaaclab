# UAV Foundation IsaacLab

Isaac Sim 5.x + Isaac Lab 2.x implementation of the UAV Foundation teacher/student training stack.

This repository is the IsaacLab migration target for the MJLab/perf training flow. The current teacher pipeline supports:

1. Generating native USD UAV airframes.
2. Training one SAC teacher per airframe in IsaacLab.
3. Saving `best.pt` from periodic training-task reward evaluation.
4. Running four fixed post-training teacher benchmark visualizations/evaluations: `circle`, `figure8`, `star`, `waypoint_hover`.
5. Loading accepted teachers for student distillation.

Training-time best selection intentionally does **not** use the four benchmark trajectories. It follows the perf project logic: periodic deterministic evaluation on the training task (`recovery`, `tracking`, or `both`) ranks checkpoints by `returns_mean`, then `episode_length_mean`, then lower `share_terminated`, then later `env_steps`.

## Repository Layout

- `src/uav_foundation_isaaclab/airframes/`: airframe parameter sampling, native USD generation, and USD spec parsing.
- `src/uav_foundation_isaaclab/envs/`: task config, reward/termination logic, and IsaacLab teacher MDP terms.
- `src/uav_foundation_isaaclab/rl/`: SAC agent, replay buffer, and action mapping.
- `src/uav_foundation_isaaclab/training/`: teacher training loop, checkpointing, eval metrics, and benchmark evaluation.
- `src/uav_foundation_isaaclab/distill/`: student policy, teacher-bank loading, rollout, and distillation helpers.
- `src/uav_foundation_isaaclab/cli/`: command line entry points.
- `artifacts/airframes/`: small checked-in USD airframe examples for smoke tests.
- `tests/`: unit tests for airframes, visualization config, teacher eval/checkpoint/benchmark logic.

Generated checkpoints, videos, logs, and runtime outputs are ignored by git. They should live under `artifacts/checkpoints/`, `artifacts/benchmarks/`, or another local output directory.

## Prerequisites

The project is meant to run inside an IsaacLab Python environment with Isaac Sim available. The setup used during development was:

- Ubuntu 22.04
- Python 3.11 from IsaacLab/Isaac Sim
- Isaac Sim 5.1
- Isaac Lab source checkout
- CUDA-capable NVIDIA GPU
- PyTorch installed in the IsaacLab environment

Install this package in editable mode from the IsaacLab Python environment:

```bash
cd /path/to/uav_foundation_isaaclab
/path/to/IsaacLab/isaaclab.sh -p -m pip install -e ".[dev]"
```

If you only want to run pure Python unit tests outside IsaacLab, use:

```bash
cd /path/to/uav_foundation_isaaclab
PYTHONPATH=src python -m unittest discover -s tests
```

Isaac-dependent commands must be launched through `isaaclab.sh -p` so `SimulationApp` and Omniverse modules are initialized correctly.

## Generate Airframes

The repo includes small smoke USDs in `artifacts/airframes/smoke/`. To generate a new set:

```bash
/path/to/IsaacLab/isaaclab.sh -p -m uav_foundation_isaaclab.cli.generate_airframes \
  --output-dir artifacts/airframes/generated_100 \
  --count 100 \
  --seed 0
```

## Train One Teacher

Use `train_teacher` for a single airframe. The curriculum-style command below matches the accepted teacher run used to verify this repository:

```bash
/path/to/IsaacLab/isaaclab.sh -p -m uav_foundation_isaaclab.cli.train_teacher \
  --usd-path artifacts/airframes/smoke/teacher_uav_random_0000.usd \
  --output-dir artifacts/checkpoints/teacher_curriculum_dense3_1m \
  --num-envs 8 \
  --total-env-steps 1000000 \
  --learning-starts 10000 \
  --batch-size 256 \
  --updates-per-step 3 \
  --eval-interval 60000 \
  --eval-episodes 20 \
  --eval-envs 20 \
  --log-every 5000 \
  --save-every 100000 \
  --device cuda:0 \
  --task-mix 0.5 \
  --init-guidance-prob 0.8 \
  --init-max-position-factor 3.0 \
  --init-max-angle-rad 0.35 \
  --init-max-linear-velocity 0.3 \
  --init-max-angular-velocity 0.3 \
  --overwrite
```

Expected training outputs are written under:

```text
artifacts/checkpoints/<run_name>/<variant_id>/
```

Important files:

- `best.pt`: checkpoint with the best periodic training-task eval return.
- `best_eval.json`: metrics and provenance for `best.pt`.
- `eval_history.jsonl`: all periodic training-task eval records.
- `final.pt`: checkpoint at the end of training.
- `latest.pt`: most recent checkpoint.
- `step_*.pt`: optional step snapshots; default retention keeps only the latest two.

`best_eval.json` should contain:

```json
{
  "eval_kind": "training_reward",
  "task": "both",
  "metric_name": "returns_mean",
  "accepted": true
}
```

The accepted smoke run on this machine produced `returns_mean=675.8919677734375` at `840000` env steps.

For a quick new-machine integration smoke, use a tiny run that only checks the IsaacLab path, checkpoint writing, and eval plumbing. It is not expected to produce an accepted teacher:

```bash
/path/to/IsaacLab/isaaclab.sh -p -m uav_foundation_isaaclab.cli.train_teacher \
  --usd-path artifacts/airframes/smoke/teacher_uav_random_0000.usd \
  --output-dir artifacts/checkpoints/smoke_local \
  --num-envs 4 \
  --total-env-steps 128 \
  --learning-starts 1000 \
  --batch-size 1000 \
  --eval-interval 64 \
  --eval-episodes 4 \
  --eval-envs 4 \
  --log-every 64 \
  --save-every 64 \
  --keep-step-checkpoints 1 \
  --device cuda:0 \
  --overwrite
```

## Evaluate Teacher Benchmarks

The four benchmark tasks are post-training checks only. They are useful for qualitative and quantitative policy inspection, not for selecting `best.pt` during training.

Quick smoke check:

```bash
/path/to/IsaacLab/isaaclab.sh -p -m uav_foundation_isaaclab.cli.eval_teacher_bench \
  --teacher-dir artifacts/checkpoints/smoke_local/teacher_uav_random_0000 \
  --tasks all \
  --episodes-per-task 1 \
  --num-envs 2 \
  --max-episode-steps 50 \
  --device cuda:0
```

Full benchmark check:

```bash
/path/to/IsaacLab/isaaclab.sh -p -m uav_foundation_isaaclab.cli.eval_teacher_bench \
  --teacher-dir artifacts/checkpoints/teacher_curriculum_dense3_1m/teacher_uav_random_0000 \
  --tasks all \
  --episodes-per-task 4 \
  --num-envs 64 \
  --device cuda:0
```

The full benchmark command assumes you have already trained or copied a teacher checkpoint directory locally. Checkpoints are ignored by git and are not included in this repository.

For GUI visualization with expected/current trajectories:

```bash
/path/to/IsaacLab/isaaclab.sh -p -m uav_foundation_isaaclab.cli.play_teacher_bench \
  --teacher-dir artifacts/checkpoints/smoke_local/teacher_uav_random_0000 \
  --task circle \
  --no-headless \
  --device cuda:0
```

The play command configures ground, lighting, non-black background, camera, target marker, expected trajectory, and actual trajectory trail for inspection.

## Student Training

Student training defaults to loading `best.pt` from each teacher directory. If `best.pt` is missing, the loader falls back to `final.pt` and prints a warning.

```bash
/path/to/IsaacLab/isaaclab.sh -p -m uav_foundation_isaaclab.cli.train_student \
  --teacher-root artifacts/checkpoints/teacher_curriculum_dense3_1m \
  --device cuda:0
```

Check the CLI help for the current distillation options:

```bash
/path/to/IsaacLab/isaaclab.sh -p -m uav_foundation_isaaclab.cli.train_student --help
```

## Test Commands

Pure Python tests:

```bash
PYTHONPATH=src python -m unittest discover -s tests
```

Focused teacher benchmark/checkpoint tests:

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_teacher_benchmarks_and_checkpoints.py'
```

Compile check for the core CLI/training modules:

```bash
PYTHONPATH=src python -m py_compile \
  src/uav_foundation_isaaclab/training/teacher.py \
  src/uav_foundation_isaaclab/training/teacher_eval.py \
  src/uav_foundation_isaaclab/cli/train_teacher.py \
  src/uav_foundation_isaaclab/cli/eval_teacher_bench.py \
  src/uav_foundation_isaaclab/cli/play_teacher_bench.py
```

## Notes for a Fresh Machine

1. Clone this repository.
2. Install Isaac Sim and Isaac Lab first; this repo does not vendor either dependency.
3. Install the package editable with IsaacLab Python.
4. Run the pure Python tests.
5. Run the short teacher training smoke to create `artifacts/checkpoints/smoke_local/...`.
6. Run the benchmark smoke against that local checkpoint.
7. Keep generated `artifacts/checkpoints/` local or upload them to separate artifact storage. Do not commit `.pt` checkpoints to git.
