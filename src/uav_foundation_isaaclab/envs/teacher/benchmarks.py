from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import torch

from uav_foundation_isaaclab.envs.task import TeacherTaskConfig


BENCHMARK_TASK_NAMES: tuple[str, ...] = (
    "circle",
    "figure8",
    "star",
    "waypoint_hover",
)


@dataclass(frozen=True)
class BenchmarkReference:
    task_name: str
    task_kind: str
    dt: float
    total_steps: int
    duration_s: float
    p_ref: torch.Tensor
    v_ref: torch.Tensor | None
    score_mask: torch.Tensor
    phase_index: torch.Tensor
    segment_index: torch.Tensor
    metadata: dict[str, Any]


def normalize_benchmark_task_name(task_name: str | None) -> str | None:
    if task_name is None:
        return None
    normalized = task_name.strip().lower()
    if not normalized:
        return None
    if normalized not in BENCHMARK_TASK_NAMES:
        raise ValueError(f"Unsupported benchmark task '{task_name}'. Expected one of {list(BENCHMARK_TASK_NAMES)}.")
    return normalized


def normalize_benchmark_task_names(task_names: str | Sequence[str] | None) -> tuple[str, ...]:
    if task_names is None:
        return BENCHMARK_TASK_NAMES
    if isinstance(task_names, str):
        text = task_names.strip().lower()
        if not text or text == "all":
            return BENCHMARK_TASK_NAMES
        raw_names = [item.strip() for item in text.split(",")]
    else:
        raw_names = [str(item).strip() for item in task_names]
    normalized_names: list[str] = []
    for raw_name in raw_names:
        normalized = normalize_benchmark_task_name(raw_name)
        if normalized is not None and normalized not in normalized_names:
            normalized_names.append(normalized)
    if not normalized_names:
        raise ValueError("At least one benchmark task is required.")
    return tuple(normalized_names)


def resolve_named_benchmark_total_steps(task_name: str, config: TeacherTaskConfig) -> int:
    normalized = normalize_benchmark_task_name(task_name)
    if normalized is None:
        return int(config.max_episode_steps)
    if normalized == "waypoint_hover":
        duration_s = 4.0 * config.benchmark_waypoint_hold_s * config.benchmark_waypoint_total_loops
    elif normalized == "circle":
        duration_s = config.benchmark_circle_period_s * config.benchmark_periodic_total_cycles
    elif normalized == "figure8":
        duration_s = config.benchmark_figure8_period_s * config.benchmark_periodic_total_cycles
    else:
        duration_s = config.benchmark_star_period_s * config.benchmark_periodic_total_cycles
    return _duration_to_steps(duration_s, config.control_dt)


def resolve_benchmark_total_steps(config: TeacherTaskConfig) -> int:
    task_name = normalize_benchmark_task_name(config.benchmark_task)
    if task_name is None:
        return int(config.max_episode_steps)
    return resolve_named_benchmark_total_steps(task_name, config)


def build_benchmark_reference(
    task_name: str,
    *,
    target_pos: tuple[float, float, float],
    control_dt: float,
    device: torch.device,
    config: TeacherTaskConfig,
    dtype: torch.dtype = torch.float32,
) -> BenchmarkReference:
    normalized = normalize_benchmark_task_name(task_name)
    if normalized is None:
        raise ValueError("Benchmark task name is required.")
    if normalized == "circle":
        return _build_circle_reference(target_pos, control_dt, device, config, dtype)
    if normalized == "figure8":
        return _build_figure8_reference(target_pos, control_dt, device, config, dtype)
    if normalized == "star":
        return _build_star_reference(target_pos, control_dt, device, config, dtype)
    if normalized == "waypoint_hover":
        return _build_waypoint_hover_reference(target_pos, control_dt, device, config, dtype)
    raise AssertionError(f"Unreachable benchmark task '{task_name}'.")


def _duration_to_steps(duration_s: float, control_dt: float) -> int:
    if control_dt <= 0.0:
        raise ValueError("control_dt must be positive.")
    steps = int(round(duration_s / control_dt))
    if steps <= 0:
        raise ValueError(f"Duration {duration_s} s is shorter than one control step.")
    return steps


def _target_tensor(target_pos: tuple[float, float, float], *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(target_pos, dtype=dtype, device=device)


def _metadata(*, reference_scale_m: float, reference_speed_scale_ms: float | None = None, **extra: Any) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "reference_scale_m": float(reference_scale_m),
        "reference_speed_scale_ms": None if reference_speed_scale_ms is None else float(reference_speed_scale_ms),
        "benchmark_standard": "fixed_metric_scale_shared_across_airframes",
    }
    metadata.update(extra)
    return metadata


def _build_circle_reference(
    target_pos: tuple[float, float, float],
    control_dt: float,
    device: torch.device,
    config: TeacherTaskConfig,
    dtype: torch.dtype,
) -> BenchmarkReference:
    radius = config.benchmark_circle_radius_m
    period_steps = _duration_to_steps(config.benchmark_circle_period_s, control_dt)
    total_steps = period_steps * config.benchmark_periodic_total_cycles
    time = torch.arange(total_steps, device=device, dtype=dtype) * control_dt
    omega = (2.0 * math.pi) / config.benchmark_circle_period_s
    target = _target_tensor(target_pos, device=device, dtype=dtype)
    x = radius * torch.cos(omega * time)
    y = radius * torch.sin(omega * time)
    z = torch.zeros_like(x)
    p_ref = target.unsqueeze(0) + torch.stack([x, y, z], dim=-1)
    v_ref = torch.stack(
        [
            -radius * omega * torch.sin(omega * time),
            radius * omega * torch.cos(omega * time),
            torch.zeros_like(x),
        ],
        dim=-1,
    )
    steps = torch.arange(total_steps, device=device)
    phase_index = steps // period_steps
    score_mask = phase_index >= config.benchmark_transient_cycles
    return BenchmarkReference(
        task_name="circle",
        task_kind="smooth_tracking",
        dt=control_dt,
        total_steps=total_steps,
        duration_s=total_steps * control_dt,
        p_ref=p_ref,
        v_ref=v_ref,
        score_mask=score_mask,
        phase_index=phase_index,
        segment_index=torch.zeros(total_steps, dtype=torch.long, device=device),
        metadata=_metadata(
            reference_scale_m=radius,
            reference_speed_scale_ms=radius * omega,
            period_s=float(config.benchmark_circle_period_s),
            transient_cycles=int(config.benchmark_transient_cycles),
            total_cycles=int(config.benchmark_periodic_total_cycles),
        ),
    )


def _build_figure8_reference(
    target_pos: tuple[float, float, float],
    control_dt: float,
    device: torch.device,
    config: TeacherTaskConfig,
    dtype: torch.dtype,
) -> BenchmarkReference:
    radius = config.benchmark_figure8_radius_m
    period_steps = _duration_to_steps(config.benchmark_figure8_period_s, control_dt)
    total_steps = period_steps * config.benchmark_periodic_total_cycles
    time = torch.arange(total_steps, device=device, dtype=dtype) * control_dt
    omega = (2.0 * math.pi) / config.benchmark_figure8_period_s
    target = _target_tensor(target_pos, device=device, dtype=dtype)
    x = radius * torch.sin(omega * time)
    y = 0.5 * radius * torch.sin(2.0 * omega * time)
    z = torch.zeros_like(x)
    p_ref = target.unsqueeze(0) + torch.stack([x, y, z], dim=-1)
    v_ref = torch.stack(
        [
            radius * omega * torch.cos(omega * time),
            radius * omega * torch.cos(2.0 * omega * time),
            torch.zeros_like(x),
        ],
        dim=-1,
    )
    steps = torch.arange(total_steps, device=device)
    phase_index = steps // period_steps
    score_mask = phase_index >= config.benchmark_transient_cycles
    return BenchmarkReference(
        task_name="figure8",
        task_kind="smooth_tracking",
        dt=control_dt,
        total_steps=total_steps,
        duration_s=total_steps * control_dt,
        p_ref=p_ref,
        v_ref=v_ref,
        score_mask=score_mask,
        phase_index=phase_index,
        segment_index=torch.zeros(total_steps, dtype=torch.long, device=device),
        metadata=_metadata(
            reference_scale_m=radius,
            reference_speed_scale_ms=radius * omega,
            period_s=float(config.benchmark_figure8_period_s),
            transient_cycles=int(config.benchmark_transient_cycles),
            total_cycles=int(config.benchmark_periodic_total_cycles),
        ),
    )


def _build_star_reference(
    target_pos: tuple[float, float, float],
    control_dt: float,
    device: torch.device,
    config: TeacherTaskConfig,
    dtype: torch.dtype,
) -> BenchmarkReference:
    radius = config.benchmark_star_radius_m
    period_steps = _duration_to_steps(config.benchmark_star_period_s, control_dt)
    total_steps = period_steps * config.benchmark_periodic_total_cycles
    target = _target_tensor(target_pos, device=device, dtype=dtype)
    base_angles = torch.deg2rad(torch.tensor([90.0, 18.0, -54.0, -126.0, 162.0], dtype=dtype, device=device))
    outer = torch.stack([radius * torch.cos(base_angles), radius * torch.sin(base_angles)], dim=-1)
    order = torch.tensor([0, 2, 4, 1, 3, 0], device=device, dtype=torch.long)
    vertices_xy = outer[order]
    vertices = torch.cat([vertices_xy, torch.zeros(vertices_xy.shape[0], 1, dtype=dtype, device=device)], dim=-1)
    vertices = vertices + target.unsqueeze(0)
    edges = vertices.shape[0] - 1
    if period_steps % edges != 0:
        raise ValueError(f"benchmark_star_period_s={config.benchmark_star_period_s} does not align with {edges} star edges.")
    edge_steps = period_steps // edges
    steps = torch.arange(total_steps, device=device)
    step_in_period = steps % period_steps
    edge_index = step_in_period // edge_steps
    alpha = (step_in_period % edge_steps).to(dtype) / float(edge_steps)
    p_ref = vertices[edge_index] + (vertices[edge_index + 1] - vertices[edge_index]) * alpha.unsqueeze(-1)
    phase_index = steps // period_steps
    score_mask = phase_index >= config.benchmark_transient_cycles
    return BenchmarkReference(
        task_name="star",
        task_kind="piecewise_linear_tracking",
        dt=control_dt,
        total_steps=total_steps,
        duration_s=total_steps * control_dt,
        p_ref=p_ref,
        v_ref=None,
        score_mask=score_mask,
        phase_index=phase_index,
        segment_index=edge_index,
        metadata=_metadata(
            reference_scale_m=radius,
            period_s=float(config.benchmark_star_period_s),
            transient_cycles=int(config.benchmark_transient_cycles),
            total_cycles=int(config.benchmark_periodic_total_cycles),
            edges_per_cycle=int(edges),
        ),
    )


def _build_waypoint_hover_reference(
    target_pos: tuple[float, float, float],
    control_dt: float,
    device: torch.device,
    config: TeacherTaskConfig,
    dtype: torch.dtype,
) -> BenchmarkReference:
    half_span = config.benchmark_waypoint_half_span_m
    target = _target_tensor(target_pos, device=device, dtype=dtype)
    offsets = torch.tensor(
        [
            [-half_span, -half_span, 0.0],
            [half_span, -half_span, 0.0],
            [half_span, half_span, 0.0],
            [-half_span, half_span, 0.0],
        ],
        dtype=dtype,
        device=device,
    )
    waypoints = offsets + target.unsqueeze(0)
    hold_steps = _duration_to_steps(config.benchmark_waypoint_hold_s, control_dt)
    waypoints_per_loop = int(waypoints.shape[0])
    loop_steps = hold_steps * waypoints_per_loop
    total_steps = loop_steps * config.benchmark_waypoint_total_loops
    steps = torch.arange(total_steps, device=device)
    loop_index = steps // loop_steps
    waypoint_index = (steps // hold_steps) % waypoints_per_loop
    step_in_hold = steps % hold_steps
    p_ref = waypoints[waypoint_index]
    score_mask = (loop_index >= config.benchmark_transient_cycles) & (step_in_hold >= (hold_steps // 2))
    return BenchmarkReference(
        task_name="waypoint_hover",
        task_kind="multi_waypoint_hover",
        dt=control_dt,
        total_steps=total_steps,
        duration_s=total_steps * control_dt,
        p_ref=p_ref,
        v_ref=None,
        score_mask=score_mask,
        phase_index=loop_index,
        segment_index=waypoint_index,
        metadata=_metadata(
            reference_scale_m=half_span,
            hold_s=float(config.benchmark_waypoint_hold_s),
            hold_steps=int(hold_steps),
            loop_steps=int(loop_steps),
            transient_loops=int(config.benchmark_transient_cycles),
            total_loops=int(config.benchmark_waypoint_total_loops),
        ),
    )
