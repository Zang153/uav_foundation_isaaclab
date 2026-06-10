from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path

import torch

from uav_foundation_isaaclab.envs.task import TeacherTaskConfig
from uav_foundation_isaaclab.envs.teacher.benchmarks import normalize_benchmark_task_names
from uav_foundation_isaaclab.training.teacher_checkpoint import load_teacher_checkpoint_record, restore_teacher_agent


def resolve_checkpoint_path(*, checkpoint_path: Path | None, teacher_dir: Path | None) -> Path:
    if checkpoint_path is not None:
        resolved = Path(checkpoint_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"checkpoint does not exist: {resolved}")
        return resolved
    if teacher_dir is None:
        raise ValueError("pass either --checkpoint-path or --teacher-dir")
    root = Path(teacher_dir)
    best_path = root / "best.pt"
    if best_path.is_file():
        return best_path
    final_path = root / "final.pt"
    if final_path.is_file():
        print(f"[bench] warning: {best_path} missing; falling back to {final_path}")
        return final_path
    raise FileNotFoundError(f"no best.pt or final.pt under {root}")


def resolve_usd_path(checkpoint: dict[str, object], checkpoint_path: Path) -> Path:
    payload_value = checkpoint.get("usd_path")
    if payload_value:
        path = Path(str(payload_value))
        if path.is_file():
            return path.resolve()
    pointer = checkpoint_path.parent / "usd_path.txt"
    if pointer.is_file():
        path = Path(pointer.read_text(encoding="utf-8").strip())
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"cannot resolve USD path for checkpoint {checkpoint_path}")


def task_config_from_checkpoint(checkpoint: dict[str, object]) -> TeacherTaskConfig:
    payload = checkpoint.get("task_config")
    if not isinstance(payload, dict):
        return TeacherTaskConfig()
    allowed = {field.name for field in fields(TeacherTaskConfig)}
    values = {key: value for key, value in payload.items() if key in allowed}
    return TeacherTaskConfig(**values)


def load_teacher_for_bench(*, checkpoint_path: Path, device: str):
    checkpoint = load_teacher_checkpoint_record(checkpoint_path, device=device)
    agent = restore_teacher_agent(checkpoint, device=torch.device(device))
    for module_name in ("actor", "critic1", "critic2", "critic1_target", "critic2_target"):
        module = getattr(agent, module_name, None)
        if module is not None and hasattr(module, "eval"):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)
    usd_path = resolve_usd_path(checkpoint, checkpoint_path)
    task_config = task_config_from_checkpoint(checkpoint)
    variant_id = str(checkpoint.get("variant_id") or checkpoint_path.parent.name)
    return agent, checkpoint, usd_path, task_config, variant_id


def task_config_for_benchmark(task_config: TeacherTaskConfig, task_name: str) -> TeacherTaskConfig:
    return replace(task_config, benchmark_task=task_name)


def parse_task_names(raw_tasks: str | None) -> tuple[str, ...]:
    return normalize_benchmark_task_names(raw_tasks or "all")
