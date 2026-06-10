from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Mapping, Protocol, runtime_checkable


BEST_CHECKPOINT_NAME = "best.pt"
BEST_EVAL_FILENAME = "best_eval.json"
EVAL_HISTORY_FILENAME = "eval_history.jsonl"


@dataclass(frozen=True)
class TeacherEvalMetrics:
    variant_id: str
    env_steps: int
    task: str
    num_episodes: int
    returns_mean: float
    returns_std: float
    episode_length_mean: float
    episode_length_std: float
    share_terminated: float
    reached_max_length_rate: float
    accepted: bool
    accept_min_return: float
    metric_name: str
    metric_value: float
    checkpoint_name: str | None = None
    checkpoint_path: str | None = None
    eval_kind: str = "training_reward"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class TeacherBenchmarkEvalMetrics:
    variant_id: str
    env_steps: int
    task: str
    num_episodes: int
    score_mean: float
    return_mean: float
    tracking_error_mean: float
    episode_length_mean: float
    share_terminated: float
    accepted: bool
    accept_min_score: float | None
    checkpoint_name: str | None = None
    checkpoint_path: str | None = None
    task_metrics: dict[str, object] | None = None
    eval_kind: str = "benchmark"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@runtime_checkable
class _HasToDict(Protocol):
    def to_dict(self) -> dict[str, object]:
        ...


def _metric_mapping(metrics: TeacherEvalMetrics | Mapping[str, object]) -> Mapping[str, object]:
    if isinstance(metrics, TeacherEvalMetrics):
        return metrics.to_dict()
    return metrics


def _metric_float(metrics: Mapping[str, object], name: str) -> float:
    return float(metrics[name])


def _metric_int(metrics: Mapping[str, object], name: str) -> int:
    return int(metrics[name])


def _metric_key(metrics: TeacherEvalMetrics | Mapping[str, object]) -> tuple[float, float, float, int]:
    payload = _metric_mapping(metrics)
    return (
        _metric_float(payload, "returns_mean"),
        _metric_float(payload, "episode_length_mean"),
        -_metric_float(payload, "share_terminated"),
        _metric_int(payload, "env_steps"),
    )


def is_better_eval(
    candidate: TeacherEvalMetrics | Mapping[str, object],
    incumbent: TeacherEvalMetrics | Mapping[str, object] | None,
) -> bool:
    if incumbent is None:
        return True
    return _metric_key(candidate) > _metric_key(incumbent)


def _jsonify(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonify(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_jsonify(item) for item in value]
    if isinstance(value, list):
        return [_jsonify(item) for item in value]
    return value


def write_best_eval(path: str | Path, metrics: TeacherEvalMetrics | Mapping[str, object]) -> None:
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload = metrics.to_dict() if isinstance(metrics, _HasToDict) else dict(metrics)
    resolved.write_text(json.dumps(_jsonify(payload), indent=2, sort_keys=True), encoding="utf-8")


def append_eval_history(path: str | Path, metrics: TeacherEvalMetrics | Mapping[str, object]) -> None:
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload = metrics.to_dict() if isinstance(metrics, _HasToDict) else dict(metrics)
    with resolved.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(_jsonify(payload), sort_keys=True))
        fp.write("\n")


def load_best_eval(path_or_dir: str | Path) -> dict[str, object] | None:
    resolved = Path(path_or_dir)
    best_eval_path = resolved if resolved.name == BEST_EVAL_FILENAME else resolved / BEST_EVAL_FILENAME
    if not best_eval_path.is_file():
        return None
    try:
        payload = json.loads(best_eval_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None
