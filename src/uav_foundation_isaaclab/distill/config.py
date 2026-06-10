from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class StudentDistillConfig:
    teacher_root: Path = Path("artifacts/checkpoints/teachers")
    output_dir: Path = Path("artifacts/checkpoints/student")
    debug_teacher_limit: int | None = None
    episodes_per_teacher: int = 10
    rollout_envs_per_teacher: int = 64
    offset_envs_per_teacher: int | None = None
    eval_episodes_for_offset: int = 100
    steady_state_start_step: int = 250
    steady_state_end_step: int = 500
    teacher_forcing_epochs: int = 10
    total_epochs: int = 1000
    bptt_len: int = 500
    batch_size: int = 64
    hidden_dim: int = 16
    lr: float = 1.0e-4
    grad_clip: float = 1.0
    eval_interval_epochs: int = 1
    eval_episodes_per_teacher: int = 1
    solved_return: float = 300.0
    device: str = "cuda"
    seed: int = 0

    def to_jsonable(self) -> dict[str, object]:
        payload = asdict(self)
        payload["teacher_root"] = str(self.teacher_root)
        payload["output_dir"] = str(self.output_dir)
        return payload


def _require_positive_int(name: str, value: int) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


def _require_positive_float(name: str, value: float) -> None:
    if value <= 0.0:
        raise ValueError(f"{name} must be positive, got {value}")


def validate_student_distill_config(config: StudentDistillConfig) -> None:
    if config.debug_teacher_limit is not None:
        _require_positive_int("debug_teacher_limit", config.debug_teacher_limit)
    _require_positive_int("episodes_per_teacher", config.episodes_per_teacher)
    _require_positive_int("rollout_envs_per_teacher", config.rollout_envs_per_teacher)
    if config.offset_envs_per_teacher is not None:
        _require_positive_int("offset_envs_per_teacher", config.offset_envs_per_teacher)
    _require_positive_int("eval_episodes_for_offset", config.eval_episodes_for_offset)
    _require_positive_int("steady_state_start_step", config.steady_state_start_step)
    _require_positive_int("steady_state_end_step", config.steady_state_end_step)
    if config.steady_state_end_step <= config.steady_state_start_step:
        raise ValueError("steady_state_end_step must be greater than steady_state_start_step")
    _require_positive_int("teacher_forcing_epochs", config.teacher_forcing_epochs)
    _require_positive_int("total_epochs", config.total_epochs)
    _require_positive_int("bptt_len", config.bptt_len)
    _require_positive_int("batch_size", config.batch_size)
    _require_positive_int("hidden_dim", config.hidden_dim)
    _require_positive_float("lr", config.lr)
    _require_positive_float("grad_clip", config.grad_clip)
    _require_positive_int("eval_interval_epochs", config.eval_interval_epochs)
    _require_positive_int("eval_episodes_per_teacher", config.eval_episodes_per_teacher)
    _require_positive_float("solved_return", config.solved_return)
